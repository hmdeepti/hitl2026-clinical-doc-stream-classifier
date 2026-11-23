"""Turning raw active-learning runs (cache/runs/*.pkl) into curves, tables and tests.

A *run* = one (configuration, fold, seed). All strategies share the same 25 (fold, seed) pairs and the
same start set within a pair, so comparisons against random are PAIRED.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score, f1_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "cache" / "runs"

# Types whose confusion is a patient-safety risk (medication errors are the leading avoidable harm in
# care, WHO "Medication Without Harm", 2017; seizure action plans govern emergency medication).
CRITICAL = ["medication_plan", "medication_reconciliation", "rescue_medication_plan", "pharmacist_consult_note",
            "specialist_medication_review_letter", "seizure_action_plan_form"]


def load(names, columns=None) -> pd.DataFrame:
    parts = []
    for n in names:
        df = pd.read_pickle(RUNS / f"{n}.pkl")
        parts.append(df if columns is None else df[[c for c in columns if c in df.columns]])
    return pd.concat(parts, ignore_index=True)


def add_metrics(R: pd.DataFrame, classes, rare, critical=CRITICAL) -> pd.DataFrame:
    """Extra per-step metrics computed from the stored predictions."""
    classes = np.asarray(classes)
    rare_c = np.isin(classes, rare)
    crit_c = np.isin(classes, critical)
    rare_rec, crit_rec, ece = [], [], []
    for y, p, conf in zip(R.y, R.pred, R.conf if "conf" in R else [None] * len(R)):
        m = rare_c[y]
        rare_rec.append(float((y[m] == p[m]).mean()) if m.any() else np.nan)
        m = crit_c[y]
        crit_rec.append(float((y[m] == p[m]).mean()) if m.any() else np.nan)
        if isinstance(conf, np.ndarray):
            c = conf.astype(float); ok = (y == p).astype(float)
            bins = np.minimum((c * 10).astype(int), 9)
            ece.append(float(sum(abs(ok[bins == b].mean() - c[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any())))
        else:
            ece.append(np.nan)
    R = R.copy()
    R["rare_recall"], R["critical_recall"], R["ece"] = rare_rec, crit_rec, ece
    return R


def curve(R: pd.DataFrame, metric="macro_f1", x="n_bundles") -> pd.DataFrame:
    """Mean, sd and 95 % t-interval over the runs at every step of every configuration."""
    g = R.groupby(["config", "step"])
    out = g.agg(x=(x, "mean"), mean=(metric, "mean"), sd=(metric, "std"), n=(metric, "size"),
                pages=("pages", "mean"), docs=("n_docs", "mean")).reset_index()
    out["ci"] = stats.t.ppf(0.975, out.n - 1) * out.sd / np.sqrt(out.n)
    return out


def per_run(R: pd.DataFrame, metric="macro_f1") -> pd.DataFrame:
    """One row per run: area under the learning curve (mean metric over all rounds) and final value."""
    return R.groupby(["config", "fold", "seed"]).agg(aulc=(metric, "mean"), final=(metric, "last")).reset_index()


def paired_vs(R: pd.DataFrame, base: str, metric="macro_f1") -> pd.DataFrame:
    """For every configuration vs `base`: mean AULC difference with bootstrap 95 % CI, wins, Wilcoxon p."""
    A = per_run(R, metric).pivot_table(index=["fold", "seed"], columns="config", values="aulc")
    rng = np.random.default_rng(0)
    rows = []
    for c in A.columns:
        d = (A[c] - A[base]).dropna().values
        if c == base or len(d) == 0:
            continue
        boots = [rng.choice(d, len(d)).mean() for _ in range(5000)]
        p = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        rows.append(dict(config=c, aulc=A[c].mean(), diff_vs_base=d.mean(), ci_low=np.percentile(boots, 2.5),
                         ci_high=np.percentile(boots, 97.5), wins=int((d > 0).sum()), runs=len(d), p_wilcoxon=p))
    return pd.DataFrame(rows).sort_values("diff_vs_base", ascending=False)


def same_budget(R: pd.DataFrame, base: str, budgets, metric="macro_f1", x="n_bundles") -> pd.DataFrame:
    """Vertical reading: metric at fixed budgets, paired difference to `base` with 95 % CI."""
    rows = []
    for b in budgets:
        S = R[R[x] == b].pivot_table(index=["fold", "seed"], columns="config", values=metric)
        for c in S.columns:
            d = (S[c] - S[base]).dropna()
            rows.append(dict(budget=b, config=c, value=S[c].mean(), gain=d.mean(),
                             ci=stats.t.ppf(.975, len(d) - 1) * d.std() / np.sqrt(len(d)) if len(d) > 1 else np.nan,
                             wins=int((d > 0).sum()), runs=len(d)))
    return pd.DataFrame(rows)


def cost_to_target(R: pd.DataFrame, target: float, metric="macro_f1") -> pd.DataFrame:
    """Horizontal reading: per run, the first point where the metric reaches `target`, and what it cost.
    Runs that never reach the target get NaN (reported as 'not reached')."""
    rows = []
    for (c, k, s), g in R.sort_values("step").groupby(["config", "fold", "seed"]):
        hit = g[g[metric] >= target]
        r = dict(config=c, fold=k, seed=s, reached=len(hit) > 0)
        for col in ("n_bundles", "n_docs", "pages", "words"):
            r[col] = float(hit[col].iloc[0]) if len(hit) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def savings_table(R: pd.DataFrame, base: str, targets: dict, metric="macro_f1") -> pd.DataFrame:
    """For each target: median cost (bundles / documents / pages / words) per configuration, and saving vs base.
    The median over runs is used because a few runs reach a target late; runs that never reach it count as
    the full pool (a conservative choice, stated in the notebook)."""
    full = R.groupby(["config", "fold", "seed"])[["n_bundles", "n_docs", "pages", "words"]].max()
    rows = []
    for tname, t in targets.items():
        T = cost_to_target(R, t, metric).set_index(["config", "fold", "seed"])
        reached = T.reached.groupby("config").mean()
        T = T[["n_bundles", "n_docs", "pages", "words"]].fillna(full)
        med = T.groupby("config").median()
        for c in med.index:
            r = dict(target=tname, config=c, reached_share=reached[c])
            for col in ("n_bundles", "n_docs", "pages", "words"):
                r[col] = med.loc[c, col]
                r[f"saving_{col}_pct"] = 100 * (1 - med.loc[c, col] / med.loc[base, col])
            rows.append(r)
    return pd.DataFrame(rows)


def stability(R: pd.DataFrame) -> pd.DataFrame:
    """Cohen's kappa between the predictions of consecutive models on the fixed monitoring set
    (all training-fold documents), per run and step (Bloodgood & Vijay-Shanker 2009)."""
    rows = []
    for (c, k, s), g in R.sort_values("step").groupby(["config", "fold", "seed"]):
        mons = list(g.monitor)
        for i in range(1, len(mons)):
            rows.append(dict(config=c, fold=k, seed=s, step=g.step.iloc[i], n_bundles=g.n_bundles.iloc[i],
                             kappa=cohen_kappa_score(mons[i - 1], mons[i]), macro_f1=g.macro_f1.iloc[i]))
    return pd.DataFrame(rows)


def stop_points(K: pd.DataFrame, final_f1: pd.Series, thr=0.99, window=3) -> pd.DataFrame:
    """Stop at the first step where the mean kappa of the last `window` model pairs reaches `thr`."""
    rows = []
    for (c, k, s), g in K.sort_values("step").groupby(["config", "fold", "seed"]):
        roll = g.kappa.rolling(window).mean()
        hit = g[roll >= thr]
        stop = hit.iloc[0] if len(hit) else g.iloc[-1]
        rows.append(dict(config=c, fold=k, seed=s, stopped=len(hit) > 0, stop_bundles=stop.n_bundles, f1_at_stop=stop.macro_f1,
                         f1_full=final_f1[(c, k, s)]))
    return pd.DataFrame(rows)


def variance_decomposition(R: pd.DataFrame, configs, metric="macro_f1") -> pd.DataFrame:
    """Share of the variance of the AULC explained by strategy, test fold, seed (balanced design, main effects)."""
    A = per_run(R[R.config.isin(configs)], metric)
    grand = A.aulc.mean()
    total = ((A.aulc - grand) ** 2).sum()
    out = {}
    for f in ("config", "fold", "seed"):
        m = A.groupby(f).aulc.transform("mean")
        out[f] = ((m - grand) ** 2).sum() / total
    out["interactions + residual"] = 1 - sum(out.values())
    return pd.Series(out, name="share_of_variance").to_frame()
