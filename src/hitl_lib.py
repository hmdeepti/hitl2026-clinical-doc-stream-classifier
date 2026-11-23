"""Shared code for notebooks/02_improvements_and_active_learning.ipynb.

Everything is rebuilt from the raw project files, so the notebook can be re-run end to end:
  data/prepper_dataset_v1/   annotations + provenance (ground truth)
  data/ocr/bundles/          original OCR (Deepti's run_ocr.py)
  data/ocr_v2/bundles/       new text: PDF text layer + cleaned OCR (run_ocr_v2.py)
  results/folds.json         the 5 cross-validation folds (bundle -> fold, test = -1)

The test split (15 bundles) is never used here.
"""
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASET = PROJECT_DIR / "data" / "prepper_dataset_v1"
sys.path.insert(0, str(PROJECT_DIR / "src"))

# ---------------------------------------------------------------------------
# Document families (look-alike groups found in the error analysis)
# ---------------------------------------------------------------------------
FAMILY = {
    "medication_plan": "medication", "medication_reconciliation": "medication",
    "pharmacist_consult_note": "medication", "rescue_medication_plan": "medication",
    "training_note": "school", "school_letter_or_care_plan": "school",
    "seizure_action_plan_form": "school", "care_plan_summary": "school",
    "follow_up_letter": "letters", "mdt_summary": "letters", "outpatient_follow_up_note": "letters",
}
SCHOOL = ["training_note", "school_letter_or_care_plan", "seizure_action_plan_form", "care_plan_summary"]

# Hand-written rules found by reading the training documents (Steps 9 and 10 of the story).
TITLE_RULES = {
    "training_note": r"training note",
    "school_letter_or_care_plan": r"schul\W+und\W+betreuungsplan",
    "seizure_action_plan_form": r"seizure action plan form",
    "care_plan_summary": r"care plan summary",
}
SUBJECT_RULES = {
    "follow_up_letter": r"betreff\W{0,3}verlaufsb\w{0,2}ericht",
    "discharge_summary": r"betreff\W{0,3}entlassungsbericht",
    "mdt_summary": r"betreff\W{0,3}mdt summary",
    "neurology_consult_note": r"konsilanlass",
    "outpatient_follow_up_note": r"zwischenanamnese",
}

# Feature blocks: body text (whole document) and header lines (top of page 1, with position)
BODY_TFIDF = dict(analyzer="word", ngram_range=(1, 2), min_df=2, max_features=20_000, sublinear_tf=True)
HEADER_TFIDF = dict(analyzer="word", token_pattern=r"\S+", min_df=2, sublinear_tf=True, lowercase=False)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _read_jsonl_dir(path):
    return pd.concat([pd.read_json(f, lines=True) for f in sorted(glob.glob(str(path / "*.jsonl")))], ignore_index=True)


def _clean(text):
    return re.sub(r"\s+", " ", str(text or "")).lower().strip()


def _lines_of(words, boxes, width, height):
    """Group word boxes into text lines; returns (line text, y centre 0..1, x centre 0..1)."""
    if not len(boxes):
        return []
    B = np.array(boxes, dtype=float)
    h = np.maximum(B[:, 3] - B[:, 1], 1)
    yc = (B[:, 1] + B[:, 3]) / 2
    order = np.argsort(yc)
    lines, cur = [], [order[0]]
    for i in order[1:]:
        if abs(yc[i] - np.mean(yc[cur])) < 0.5 * np.median(h[cur]):
            cur.append(i)
        else:
            lines.append(cur)
            cur = [i]
    lines.append(cur)
    out = []
    for L in lines:
        L = sorted(L, key=lambda i: B[i, 0])
        out.append((" ".join(words[i] for i in L), float(np.mean(yc[L])) / height,
                    float(np.mean((B[L, 0] + B[L, 2]) / 2)) / width))
    return out


def header_tokens(words, boxes, width, height, is_ocr, fix, top=0.35):
    """Short lines in the top 35 % of page 1, each as one token with its position (L/C/R)."""
    toks = []
    for txt, y, x in _lines_of(words, boxes, width, height):
        if y > top:
            continue
        if is_ocr:
            txt = fix(txt)
        t = re.sub(r"\s+", " ", re.sub(r"[^a-zäöüß \-/]", "", txt.lower())).strip()
        if not t or re.search(r"\d|@|www|example", txt.lower()) or len(t.split()) > 6:
            continue
        toks.append("LINE_" + t.replace(" ", "_") + ("_L" if x < 0.4 else "_R" if x > 0.6 else "_C"))
    return " ".join(toks) if toks else "NOHEADER"


def load_data(with_test=False):
    """One row per true document with ground truth, split, fold and both text versions.

    Columns: bundle_id, document_id, document_type, family, split, fold, n_pages, position,
             profile (scan quality), text_v1 (original OCR), text (new text v2), header, title_type, rule_type
    """
    from umlaut_repair import fix_text

    folds = json.loads((PROJECT_DIR / "results" / "folds.json").read_text())
    split = pd.read_csv(PROJECT_DIR / "data" / "splits.csv").set_index("bundle_id").split
    v1 = _read_jsonl_dir(PROJECT_DIR / "data" / "ocr" / "bundles").set_index(["bundle_id", "page_id"])
    v2 = _read_jsonl_dir(PROJECT_DIR / "data" / "ocr_v2" / "bundles").set_index(["bundle_id", "page_id"])
    v2_text = {k: (t if s == "text_layer" else fix_text(t)) for k, t, s in zip(v2.index, v2.ocr_text, v2.text_source)}

    rows = []
    for ann_path in sorted((DATASET / "bundles").glob("*/annotation.json")):
        ann = json.loads(ann_path.read_text(encoding="utf-8"))
        b = ann["bundle_id"]
        if split[b] == "test" and not with_test:
            continue
        prov = json.loads((DATASET / "provenance" / f"{b}.json").read_text())
        profile = {p["page_id"]: (p.get("source_document_path") or "x/none/x").split("/")[-2] for p in prov["pages"]}
        for pos, d in enumerate(ann["documents"], start=1):
            first = v2.loc[(b, d["pages"][0])]
            rows.append(dict(
                bundle_id=b, document_id=d["document_id"], document_type=d["document_type"],
                split=split[b], fold=folds.get(b, -1), n_pages=len(d["pages"]), position=pos,
                profile=profile[d["pages"][0]], pages=d["pages"],
                text_v1=_clean(" ".join(str(v1.loc[(b, p)].ocr_text) for p in d["pages"])),
                text=_clean(" ".join(v2_text[(b, p)] for p in d["pages"])),
                header=header_tokens(list(first.words), list(first.boxes), first.image_width, first.image_height,
                                     first.text_source != "text_layer", fix_text),
            ))
    D = pd.DataFrame(rows)
    D["family"] = D.document_type.map(FAMILY).fillna("other")
    D["title_type"] = find_rule(D.text, TITLE_RULES)
    D["rule_type"] = find_rule(D.text, {**TITLE_RULES, **SUBJECT_RULES})
    return D


def find_rule(texts, rules):
    """For each text: the type of the first rule that matches, else None."""
    out = pd.Series([None] * len(texts), index=texts.index, dtype=object)
    for typ, rx in rules.items():
        hit = texts.str.contains(rx, regex=True) & out.isna()
        out[hit] = typ
    return out


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class TfidfLR:
    """TF-IDF of one or more text columns (weighted) + balanced logistic regression."""

    def __init__(self, C=10.0, blocks=(("text", BODY_TFIDF, 1.0),)):
        self.C, self.blocks = C, blocks

    def _X(self, df):
        return hstack([w * self.vec[col].transform(df[col]) for col, _, w in self.blocks]).tocsr()

    def fit(self, df):
        self.vec = {col: TfidfVectorizer(**cfg).fit(df[col]) for col, cfg, _ in self.blocks}
        self.lr = LogisticRegression(class_weight="balanced", max_iter=5000, C=self.C).fit(self._X(df), df.document_type)
        self.classes_ = self.lr.classes_
        return self

    def predict_proba(self, df):
        return self.lr.predict_proba(self._X(df))


def predict_frame(model, df):
    """Prediction, confidence and margin (top-1 minus top-2 probability) for each document."""
    pr = model.predict_proba(df)
    s = np.sort(pr, 1)
    return pd.DataFrame({"pred": model.classes_[pr.argmax(1)], "conf": s[:, -1], "margin": s[:, -1] - s[:, -2]},
                        index=df.index), pr


def fit_predict_system(train, test, C=10.0, text_col="text", specialist=True, rules=None):
    """The full pipeline of the story:
    1. TF-IDF + LR on the whole document text
    2. school specialist (body + header lines, trained on the 4 school types only)
    3. rules (dict type -> regex) override the model when they fire
    Returns a frame with pred / conf / margin / stage columns, and the class probabilities of step 1."""
    base = TfidfLR(C=C, blocks=((text_col, BODY_TFIDF, 1.0),)).fit(train)
    out, proba = predict_frame(base, test)
    out["pred_model"] = out.pred
    if specialist:
        sel = out.pred.isin(SCHOOL)
        tr_s = train[train.document_type.isin(SCHOOL)]
        if sel.any() and tr_s.document_type.nunique() > 1:
            spec = TfidfLR(C=C, blocks=((text_col, BODY_TFIDF, 1.0), ("header", HEADER_TFIDF, 1.0))).fit(tr_s)
            out.loc[sel, "pred"] = predict_frame(spec, test[sel])[0].pred
    out["pred_specialist"] = out.pred
    if rules:
        r = find_rule(test[text_col], rules)
        out.loc[r.notna(), "pred"] = r[r.notna()]
        out["rule_fired"] = r.notna()
    return out, proba, base.classes_


def cross_validate(D, folds=range(5), **kw):
    """Out-of-fold predictions over the 5 bundle folds (each fold predicted by a model that never saw it)."""
    parts = []
    for k in folds:
        tr, te = D[D.fold != k], D[D.fold == k]
        out, _, _ = fit_predict_system(tr, te, **kw)
        parts.append(out)
    P = pd.concat(parts).loc[D.index]
    return D[["bundle_id", "document_id", "document_type", "family", "fold", "title_type", "profile"]].join(P)


def scores(y_true, y_pred, folds=None):
    """Accuracy pooled over all documents; macro-F1 = mean of the 5 per-fold macro-F1 values
    (the numbers used in the project story). Without folds, macro-F1 is computed on all documents at once."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    res = {"accuracy": float((y_true == y_pred).mean()),
           "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0))}
    if folds is not None:
        folds = np.asarray(folds)
        res["acc_per_fold"] = [float((y_true[folds == k] == y_pred[folds == k]).mean()) for k in sorted(set(folds))]
        res["f1_per_fold"] = [float(f1_score(y_true[folds == k], y_pred[folds == k], average="macro", zero_division=0))
                              for k in sorted(set(folds))]
        res["macro_f1"] = float(np.mean(res["f1_per_fold"]))
    return res


# ---------------------------------------------------------------------------
# Rules learned automatically from labelled data only (overfitting check)
# ---------------------------------------------------------------------------
def _candidate_phrases(text, header):
    """Phrases a human would read first: header lines of page 1, and the words after 'betreff'."""
    cands = set()
    for tok in header.split():
        if tok.startswith("LINE_"):
            words = tok[5:-2].split("_")
            if 1 <= len(words) <= 5:
                cands.add(" ".join(words))
    for m in re.finditer(r"betreff\W{0,3}((?:\w+ ?){1,3})", text):
        cands.add("betreff " + m.group(1).strip())
    return cands


def mine_rules(train, min_support=3):
    """Phrase -> type rules that are 100 % pure on the labelled documents and seen at least `min_support` times."""
    rows = [(p, t) for txt, hdr, t in zip(train.text, train.header, train.document_type) for p in _candidate_phrases(txt, hdr)]
    if not rows:
        return {}
    R = pd.DataFrame(rows, columns=["phrase", "type"])
    g = R.groupby("phrase").type.agg(["nunique", "size", "first"])
    g = g[(g["nunique"] == 1) & (g["size"] >= min_support)]
    return dict(zip(g.index, g["first"]))


def apply_mined_rules(df, rules):
    """Type predicted by the mined rules (None if no rule fires or the fired rules disagree)."""
    out = []
    for txt, hdr in zip(df.text, df.header):
        types = {rules[p] for p in _candidate_phrases(txt, hdr) if p in rules}
        out.append(types.pop() if len(types) == 1 else None)
    return pd.Series(out, index=df.index, dtype=object)
