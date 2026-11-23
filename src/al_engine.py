"""Pool-based (and stream-based) active learning on patient bundles.

One experiment run = (configuration, fold, seed):
  * fold k of the 5 bundle folds is the held-out TEST set (never labelled, never used for selection),
  * the 60 other bundles form the unlabelled POOL,
  * L0 = 6 bundles (random, or k-means for the cold-start study), identical for all strategies of a seed,
  * every round the strategy picks `batch` bundles, the (simulated) annotator returns their labels,
    the model is retrained from scratch, and it is evaluated on the test fold.

Vocabulary (TF-IDF) is fitted once per fold on the text of the pool, without labels. This is the usual
pool-based setting: the unlabelled text is available, only the labels cost money.

Everything a later analysis needs is stored per step (predictions, confidences, what was picked,
cost in bundles / documents / pages / words), so most hidden-factor analyses are done afterwards
without re-running anything.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC

import hitl_lib as H

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Config:
    name: str                       # unique id used in result tables
    strategy: str                   # see choose()
    model: str = "plain"            # plain | fair | hand
    C: float = 10.0                 # logistic regression strength (probability calibration)
    class_weight: str | None = "balanced"
    acq: str = "margin"             # uncertainty function: margin | lc | entropy | family_margin
    agg: str = "max"                # bundle score = max or mean over its documents
    batch: int = 3                  # bundles per round (documents for unit='doc')
    init: str = "random"            # random | kmeans (cold start)
    unit: str = "bundle"            # bundle | doc (labelling unit)
    representation: str = "tfidf"   # tfidf | layout (space used by diversity / density)
    noise: float = 0.0              # share of labels flipped to another type of the same family
    drop_kindB: bool = False        # remove the documents of Kind B label-conflict pairs
    shift: bool = False             # pool = digital/300 dpi bundles only, test = 200 dpi bundles only
    successor: bool = False         # also train a linear SVM on the same labels (Lowell et al. 2019)
    group: str = "E1"               # experiment group in the blueprint


# ---------------------------------------------------------------------------
# Data shared by all runs
# ---------------------------------------------------------------------------
_DATA = {}


def load_shared():
    if _DATA:
        return _DATA
    D = pd.read_pickle(CACHE / "documents.pkl").reset_index(drop=True)
    P = pd.read_csv(CACHE / "kindB_pairs.csv")
    kb = P[(P.text_sim >= 0.9) & (P.layout_iou >= 0.8) & (~P.same_label)]
    kb_docs = set(zip(kb.bundle_id, kb.doc_a)) | set(zip(kb.bundle_id, kb.doc_b))
    D["kindB"] = [(b, d) in kb_docs for b, d in zip(D.bundle_id, D.document_id)]
    D["bundle_profile"] = D.bundle_id.map(D.groupby("bundle_id").profile.agg(lambda s: s.value_counts().index[0]))
    D["cands"] = [sorted(H._candidate_phrases(t, h)) for t, h in zip(D.text, D.header)]
    D["hand_rule"] = H.find_rule(D.text, {**H.TITLE_RULES, **H.SUBJECT_RULES})
    counts = D.document_type.value_counts()
    _DATA.update(D=D, layout=np.load(CACHE / "layout_vectors.npy"), classes=np.array(sorted(D.document_type.unique())),
                 rare=list(counts[counts <= 8].index))
    return _DATA


# ---------------------------------------------------------------------------
# Per-fold matrices
# ---------------------------------------------------------------------------
class Fold:
    def __init__(self, cfg: Config, k: int):
        S = load_shared()
        D = S["D"]
        keep = ~D.kindB if cfg.drop_kindB else np.ones(len(D), bool)
        tr = (D.fold != k) & keep
        te = (D.fold == k) & keep
        self.target = None
        if cfg.shift:   # hospital A (digital + 300 dpi) labels, hospital B (200 dpi scans) is where the model is used
            scanned = D.bundle_profile == "office_scan_medium_200dpi"
            self.target = np.where(tr & scanned)[0]          # unlabelled sample of the target hospital
            tr = tr & ~scanned
            te = te & scanned
        self.tr, self.te = np.where(tr)[0], np.where(te)[0]
        self.D = D
        vec = TfidfVectorizer(**H.BODY_TFIDF).fit(D.text.iloc[self.tr])
        self.Xb = vec.transform(D.text)                       # rows = all documents (only tr/te are used)
        self.Xh = TfidfVectorizer(**H.HEADER_TFIDF).fit(D.header.iloc[self.tr]).transform(D.header)
        self.Xs = hstack([self.Xb, self.Xh]).tocsr()          # body + header lines (school specialist)
        self.bundles = sorted(D.bundle_id.iloc[self.tr].unique())
        self.docs_of = {b: self.tr[D.bundle_id.iloc[self.tr].values == b] for b in self.bundles}
        rep = normalize(S["layout"]) if cfg.representation == "layout" else self.Xb
        def bvec(idx):
            return np.asarray(rep[idx].mean(0)).ravel()
        self.bv = normalize(np.vstack([bvec(self.docs_of[b]) for b in self.bundles]))
        self.bidx = {b: i for i, b in enumerate(self.bundles)}
        if self.target is not None:
            tb = sorted(D.bundle_id.iloc[self.target].unique())
            self.target_bv = normalize(np.vstack([bvec(self.target[D.bundle_id.iloc[self.target].values == b]) for b in tb]))
        self.pages = D.n_pages.values
        self.words = D.n_words.values


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def mine_rules_fast(cands, labels, min_support=3):
    seen = {}
    for cs, y in zip(cands, labels):
        for p in cs:
            seen.setdefault(p, []).append(y)
    return {p: ys[0] for p, ys in seen.items() if len(ys) >= min_support and len(set(ys)) == 1}


def apply_rules_fast(cands, rules):
    out = []
    for cs in cands:
        t = {rules[p] for p in cs if p in rules}
        out.append(t.pop() if len(t) == 1 else None)
    return np.array(out, dtype=object)


def fit_predict(cfg: Config, F: Fold, lab: np.ndarray, y: np.ndarray, targets: dict[str, np.ndarray]):
    """Train on documents `lab` with labels `y`; return, for each target index array,
    predicted labels, the class-probability matrix (columns = global classes) and a 'rule fired' mask."""
    S = load_shared()
    classes = S["classes"]
    lr = LogisticRegression(C=cfg.C, class_weight=cfg.class_weight, max_iter=5000).fit(F.Xb[lab], y)
    col = np.searchsorted(classes, lr.classes_)
    out = {}
    spec = None
    if cfg.model in ("fair", "hand"):
        sch = np.isin(y, H.SCHOOL)
        if len(set(y[sch])) > 1:
            spec = LogisticRegression(C=cfg.C, class_weight=cfg.class_weight, max_iter=5000).fit(F.Xs[lab[sch]], y[sch])
    rules = mine_rules_fast(F.D.cands.values[lab], y) if cfg.model == "fair" else None
    for name, idx in targets.items():
        pr = np.zeros((len(idx), len(classes)))
        pr[:, col] = lr.predict_proba(F.Xb[idx])
        pred = classes[pr.argmax(1)]
        fired = np.zeros(len(idx), bool)
        if spec is not None:
            m = np.isin(pred, H.SCHOOL)
            if m.any():
                pred[m] = spec.predict(F.Xs[idx[m]])
        if cfg.model == "hand":
            r = F.D.hand_rule.values[idx]
            fired = pd.notna(r)
            pred[fired] = r[fired]
        elif cfg.model == "fair":
            r = apply_rules_fast(F.D.cands.values[idx], rules)
            fired = pd.notna(r)
            pred[fired] = r[fired]
        out[name] = (pred, pr, fired)
    return out


def doc_uncertainty(cfg: Config, pr: np.ndarray, fired: np.ndarray):
    s = np.sort(pr, 1)
    if cfg.acq == "lc":
        u = 1 - s[:, -1]
    elif cfg.acq == "entropy":
        p = np.clip(pr, 1e-12, 1)
        u = -(p * np.log(p)).sum(1) / np.log(pr.shape[1])
    elif cfg.acq == "family_margin":
        # ambiguity-aware: confusion between types of the SAME look-alike family is not counted as uncertainty
        classes = load_shared()["classes"]
        fam = np.array([H.FAMILY.get(c, c) for c in classes])
        fams = sorted(set(fam))
        fp = np.stack([pr[:, fam == f].sum(1) for f in fams], 1)
        fs = np.sort(fp, 1)
        u = 1 - (fs[:, -1] - fs[:, -2])
    else:  # margin
        u = 1 - (s[:, -1] - s[:, -2])
    u = u.copy()
    u[fired] = 0.0          # a rule decided the type: the model is certain
    return u


# ---------------------------------------------------------------------------
# Selection strategies (bundle unit)
# ---------------------------------------------------------------------------
def k_center(F: Fold, cand: list, labelled: list, n: int):
    picked = []
    ref = [F.bv[F.bidx[b]] for b in labelled]
    for _ in range(min(n, len(cand))):
        R = np.array(ref) if ref else None
        best, bd = None, -1.0
        for b in cand:
            if b in picked:
                continue
            d = 1.0 if R is None else 1 - float((R @ F.bv[F.bidx[b]]).max())
            if d > bd:
                best, bd = b, d
        picked.append(best)
        ref.append(F.bv[F.bidx[best]])
    return picked


def choose(cfg: Config, F: Fold, labelled: list, pool: list, unc_doc: dict | None, rng):
    k = cfg.batch
    if len(pool) <= k:
        return list(pool)
    s = cfg.strategy
    if s == "random":
        return list(rng.choice(pool, k, replace=False))
    Pv = F.bv[[F.bidx[b] for b in pool]]
    Lv = F.bv[[F.bidx[b] for b in labelled]]
    density = pd.Series((Pv @ Pv.T).mean(1), index=pool)
    novelty = pd.Series(1 - (Pv @ Lv.T).max(1), index=pool)
    if s == "diversity":
        return k_center(F, pool, labelled, k)
    if s == "representativeness":
        return list(density.sort_values(ascending=False).index[:k])
    if s == "relative_rep":            # VL04: common in the target, rare in what we already labelled
        tgt = F.target_bv if F.target is not None else Pv
        score = pd.Series((Pv @ tgt.T).mean(1) - (Pv @ Lv.T).mean(1), index=pool)
        return list(score.sort_values(ascending=False).index[:k])
    agg = np.max if cfg.agg == "max" else np.mean
    unc = pd.Series({b: agg(unc_doc[b]) for b in pool})
    if s == "uncertainty":
        return list(unc.sort_values(ascending=False).index[:k])
    if s == "cost_uncertainty":        # VL05 cost-aware: uncertainty per page to read
        pages = pd.Series({b: F.pages[F.docs_of[b]].sum() for b in pool})
        return list((unc / pages).sort_values(ascending=False).index[:k])
    if s == "info_density":            # Settles 2008: uncertainty x representativeness
        return list((unc * density).sort_values(ascending=False).index[:k])
    if s == "rank_combo":              # VL05: average of uncertainty rank and novelty rank
        r = unc.rank(ascending=False) + novelty.rank(ascending=False)
        return list(r.sort_values().index[:k])
    if s == "unc_div":                 # VL05 two-stage: uncertainty filter, then diversity
        top = list(unc.sort_values(ascending=False).index[:3 * k])
        return k_center(F, top, labelled, k)
    if s == "cost_unc_div":
        pages = pd.Series({b: F.pages[F.docs_of[b]].sum() for b in pool})
        top = list((unc / pages).sort_values(ascending=False).index[:3 * k])
        return k_center(F, top, labelled, k)
    if s == "cov_unc":                 # VL05 coverage first: cluster the pool, most uncertain per cluster
        km = KMeans(n_clusters=k, n_init=4, random_state=0).fit(Pv)
        out = []
        for c in range(k):
            members = [b for b, l in zip(pool, km.labels_) if l == c]
            out.append(unc[members].idxmax())
        return out
    raise ValueError(s)


def initial_set(cfg: Config, F: Fold, rng, n=6):
    if cfg.init == "kmeans":           # cold start by coverage (VL05): one bundle nearest to each centroid
        km = KMeans(n_clusters=n, n_init=4, random_state=int(rng.integers(1e6))).fit(F.bv)
        d = km.transform(F.bv)
        out = []
        for c in range(n):
            for i in np.argsort(d[:, c]):
                if F.bundles[i] not in out:
                    out.append(F.bundles[i])
                    break
        return out
    return list(rng.choice(F.bundles, n, replace=False))


# ---------------------------------------------------------------------------
# Simulated annotator
# ---------------------------------------------------------------------------
def oracle_labels(cfg: Config, D: pd.DataFrame, seed: int, k: int):
    """True labels, or labels with persistent within-family mistakes (one fixed wrong label per affected document)."""
    y = D.document_type.values.copy()
    if cfg.noise <= 0:
        return y
    rng = np.random.default_rng(10_000 + 100 * seed + k)
    fam_members = {}
    for t, f in H.FAMILY.items():
        fam_members.setdefault(f, []).append(t)
    for i, t in enumerate(y):
        f = H.FAMILY.get(t)
        if f and rng.random() < cfg.noise:
            others = [o for o in fam_members[f] if o != t]
            y[i] = rng.choice(others)
    return y


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------
def run(cfg: Config, k: int, seed: int):
    S = load_shared()
    F = Fold(cfg, k)
    D = F.D
    y_oracle = oracle_labels(cfg, D, seed, k)
    y_true = D.document_type.values
    rng_init = np.random.default_rng(1000 * k + seed)       # same L0 for every strategy of this (fold, seed)
    rng = np.random.default_rng(seed)
    classes = S["classes"]
    code = {c: i for i, c in enumerate(classes)}
    te = F.te
    rows = []

    if cfg.unit == "doc":
        return run_doc_unit(cfg, F, k, seed, y_oracle, rng_init, rng)

    labelled = initial_set(cfg, F, rng_init)
    step = 0
    while True:
        lab = np.concatenate([F.docs_of[b] for b in labelled])
        pool = [b for b in F.bundles if b not in labelled]
        pool_docs = np.concatenate([F.docs_of[b] for b in pool]) if pool else np.array([], int)
        targets = {"test": te, "monitor": F.tr}
        if pool:
            targets["pool"] = pool_docs
        res = fit_predict(cfg, F, lab, y_oracle[lab], targets)
        pred, pr, fired = res["test"]
        conf = pr.max(1)
        row = dict(config=cfg.name, group=cfg.group, fold=k, seed=seed, step=step,
                   n_bundles=len(labelled), n_docs=len(lab), pages=int(F.pages[lab].sum()), words=int(F.words[lab].sum()),
                   accuracy=float((pred == y_true[te]).mean()),
                   macro_f1=float(f1_score(y_true[te], pred, average="macro", zero_division=0)),
                   y=np.array([code[c] for c in y_true[te]], np.int16),
                   pred=np.array([code[c] for c in pred], np.int16),
                   conf=conf.astype(np.float16),
                   monitor=np.array([code[c] for c in res["monitor"][0]], np.int16),
                   labelled_types=pd.Series(y_true[lab]).value_counts().to_dict(),
                   n_types_seen=int(len(set(y_true[lab]))),
                   label_noise_in_lab=float((y_oracle[lab] != y_true[lab]).mean()),
                   kindB_in_lab=int(D.kindB.values[lab].sum()),
                   picked=list(labelled[-cfg.batch:]) if step else list(labelled))
        if cfg.successor:
            svm = LinearSVC(C=1.0, class_weight="balanced").fit(F.Xb[lab], y_oracle[lab]) if len(set(y_oracle[lab])) > 1 else None
            sp = svm.predict(F.Xb[te]) if svm is not None else np.full(len(te), y_oracle[lab][0])
            row["successor_f1"] = float(f1_score(y_true[te], sp, average="macro", zero_division=0))
        if not pool:
            rows.append(row)
            break
        u = doc_uncertainty(cfg, res["pool"][1], res["pool"][2])
        unc_doc, pos = {}, 0
        for b in pool:
            n = len(F.docs_of[b])
            unc_doc[b] = u[pos:pos + n]
            pos += n
        picks = choose(cfg, F, labelled, pool, unc_doc, rng)
        # what did we buy? (near-duplicates of already labelled bundles, ambiguous documents, scans, cost)
        Lv = F.bv[[F.bidx[b] for b in labelled]]
        row["pick_max_sim"] = [float((Lv @ F.bv[F.bidx[b]]).max()) for b in picks]
        pdocs = np.concatenate([F.docs_of[b] for b in picks])
        row["pick_kindB_docs"] = int(D.kindB.values[pdocs].sum())
        row["pick_lookalike_docs"] = int(np.isin(D.family.values[pdocs], ["medication", "school", "letters"]).sum())
        row["pick_profiles"] = pd.Series(D.profile.values[pdocs]).value_counts().to_dict()
        row["pick_pages"] = int(F.pages[pdocs].sum())
        row["pick_mean_unc"] = float(np.mean([unc_doc[b].max() for b in picks]))
        rows.append(row)
        labelled += [p for p in picks if p not in labelled]
        step += 1
    return rows


def run_doc_unit(cfg, F, k, seed, y_oracle, rng_init, rng):
    """Reference: label single documents instead of whole bundles (same start set, batch = documents)."""
    S = load_shared()
    classes = S["classes"]
    code = {c: i for i, c in enumerate(classes)}
    D, te, y_true = F.D, F.te, F.D.document_type.values
    lab = list(np.concatenate([F.docs_of[b] for b in initial_set(cfg, F, rng_init)]))
    rows, step = [], 0
    while True:
        lab_a = np.array(lab)
        pool = np.array([i for i in F.tr if i not in set(lab)])
        targets = {"test": te}
        if len(pool):
            targets["pool"] = pool
        res = fit_predict(cfg, F, lab_a, y_oracle[lab_a], targets)
        pred = res["test"][0]
        rows.append(dict(config=cfg.name, group=cfg.group, fold=k, seed=seed, step=step,
                         n_bundles=len(set(D.bundle_id.values[lab_a])), n_docs=len(lab_a),
                         pages=int(F.pages[lab_a].sum()), words=int(F.words[lab_a].sum()),
                         accuracy=float((pred == y_true[te]).mean()),
                         macro_f1=float(f1_score(y_true[te], pred, average="macro", zero_division=0)),
                         y=np.array([code[c] for c in y_true[te]], np.int16), pred=np.array([code[c] for c in pred], np.int16),
                         n_types_seen=int(len(set(y_true[lab_a])))))
        if not len(pool):
            break
        n = min(cfg.batch, len(pool))
        if cfg.strategy == "random":
            pick = rng.choice(pool, n, replace=False)
        elif cfg.strategy == "uncertainty":
            u = doc_uncertainty(cfg, res["pool"][1], res["pool"][2])
            pick = pool[np.argsort(-u)[:n]]
        else:  # diversity on documents (k-center, TF-IDF)
            Xp, Xl = normalize(F.Xb[pool]), normalize(F.Xb[lab_a])
            mind = 1 - np.asarray((Xp @ Xl.T).max(1).todense()).ravel()
            pick = []
            for _ in range(n):
                j = int(np.argmax(mind))
                pick.append(pool[j])
                mind = np.minimum(mind, 1 - np.asarray((Xp @ normalize(F.Xb[[pool[j]]]).T).todense()).ravel())
                mind[j] = -1
            pick = np.array(pick)
        lab += list(pick)
        step += 1
    return rows


# ---------------------------------------------------------------------------
# Stream-based active learning (E14)
# ---------------------------------------------------------------------------
def run_stream(k: int, seed: int, policy: str, budget: int = 30, window: int = 15, quantile: float = 0.5,
               late_type: str | None = None):
    """Bundles arrive one by one (random order; optionally all bundles containing `late_type` arrive in the
    second half, like a new form introduced mid-year). The model must decide immediately: label or skip.
      policy 'random'      : label with probability budget / stream length
      policy 'uncertainty' : label if the bundle's uncertainty is above the `quantile` of the last `window` seen
    The model is retrained after every 3 newly labelled bundles. Returns one row per retraining."""
    cfg = Config(name=f"stream_{policy}", strategy=policy, group="E14")
    S = load_shared()
    F = Fold(cfg, k)
    D, te, y = F.D, F.te, F.D.document_type.values
    rng_init = np.random.default_rng(1000 * k + seed)
    rng = np.random.default_rng(seed)
    labelled = initial_set(cfg, F, rng_init)
    rest = [b for b in F.bundles if b not in labelled]
    rng.shuffle(rest)
    if late_type:
        has = [b for b in rest if late_type in set(y[F.docs_of[b]])]
        rest = [b for b in rest if b not in has]
        half = len(rest) // 2
        rest = rest[:half] + has + rest[half:]
    p_rand = (budget - len(labelled)) / len(rest)
    seen_unc, rows, new_since = [], [], 0

    def score_rest():
        """Uncertainty of every bundle that may still arrive, under the CURRENT model (it only changes on retraining)."""
        lab = np.concatenate([F.docs_of[x] for x in labelled])
        docs = np.concatenate([F.docs_of[x] for x in rest])
        res = fit_predict(cfg, F, lab, y[lab], {"r": docs})
        u = doc_uncertainty(cfg, res["r"][1], res["r"][2])
        out, pos = {}, 0
        for x in rest:
            n = len(F.docs_of[x]); out[x] = float(u[pos:pos + n].max()); pos += n
        return out

    def evaluate(t):
        lab = np.concatenate([F.docs_of[x] for x in labelled])
        res = fit_predict(cfg, F, lab, y[lab], {"test": te})
        pred = res["test"][0]
        r = dict(config=cfg.name, group="E14", fold=k, seed=seed, policy=policy, late_type=late_type or "", seen=t,
                 n_bundles=len(labelled), pages=int(F.pages[lab].sum()),
                 macro_f1=float(f1_score(y[te], pred, average="macro", zero_division=0)),
                 late_type_labelled=bool(late_type and late_type in set(y[lab])))
        if late_type:
            m = y[te] == late_type
            r["late_type_recall"] = float((pred[m] == late_type).mean()) if m.any() else np.nan
        return r

    rows.append(evaluate(0))
    unc_now = score_rest() if policy != "random" else None
    for t, b in enumerate(rest, start=1):
        if len(labelled) >= budget:
            break
        if policy == "random":
            take = rng.random() < p_rand
        else:
            u = unc_now[b]
            seen_unc.append(u)
            ref = seen_unc[-window:]
            take = len(ref) < 3 or u >= np.quantile(ref, quantile)
        if take:
            labelled.append(b)
            new_since += 1
            if new_since == 3:
                rows.append(evaluate(t))
                new_since = 0
                if policy != "random":
                    unc_now = score_rest()
    rows.append(evaluate(len(rest)))
    return rows


def as_dict(cfg: Config):
    return asdict(cfg)
