"""Writes active_learning/experiments.ipynb (the Deliverable 1 notebook) from the cells below.
Interpretation text lives in INSIGHTS (filled from the executed results) so code and prose stay in one place.

    python scripts/build_experiments_notebook.py && jupyter nbconvert --to notebook --execute --inplace active_learning/experiments.ipynb
"""
import json
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
INS = json.loads((ROOT / "scripts" / "insights.json").read_text()) if (ROOT / "scripts" / "insights.json").exists() else {}
ins = lambda key: INS.get(key, f"*(interpretation `{key}` to be written)*")

C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

# =====================================================================================================
md(r"""
# Deliverable 1 — Active Learning for a Clinical Document Stream Classifier

**Team:** Deepti Hegde Mahabaleshwar, Goutam Ravi Dubashi · Human-in-the-Loop ML (Dr.-Ing. M. Baez), HSBI, WS 2026/27

**Question.** In a hospital, *labels* are the bottleneck, not data: a documentation assistant or a doctor has to open a patient's PDF bundle and assign a type to every document in it. With a limited labelling budget, **which bundles should be labelled first?** We compare random, uncertainty, diversity and representative sampling, and then ask the questions a hospital would ask before trusting the answer.

""" + ins("summary"))

md(r"""
### How this notebook is organised

| Part | Question | Experiments |
|---|---|---|
| 1 | Why active learning matters for *this* data | context from the storyboard |
| 2 | Experimental setup (fair comparison) | |
| 3 | **Do uncertainty, diversity and representativeness beat random?** (the required comparison) | E1, E3 |
| 4 | **The budget scoreboard:** how much better at the same budget, how much cheaper for the same quality | E1, E9, E13 |
| 5 | How to ask: acquisition functions and combinations | E2 |
| 6 | What each strategy actually buys | E4 |
| 7 | Are we fooling ourselves? Feature bias, cold start, batch size, representation | E5–E8 |
| 8 | The hospital view: cost, label conflicts, noisy annotators, stopping, streams, a second hospital | E9–E14, E16 |
| 9 | Hidden factors that move the curve | E15 |
| 10 | Discussion: what the results mean, read in several ways | |
| 11 | Recommended labelling policy for a hospital | |
| 12 | Limitations and conclusions | |

**Reproduce:** `python scripts/build_cache.py` then `python scripts/run_experiments.py --jobs 2` (≈ 80 min on 2 CPUs) and run this notebook (≈ 3 min). The full project story (OCR, error analysis, look-alike families, Kind A/B, overfitting check) is in [`notebooks/storyboard.ipynb`](../notebooks/storyboard.ipynb).
""")

code(r"""
import sys, inspect, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
warnings.filterwarnings("ignore")
%config InlineBackend.figure_formats = ['svg']

ROOT = Path.cwd().parent if Path.cwd().name == "active_learning" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import al_engine as A, al_analysis as AA, hitl_lib as H
sys.path.insert(0, str(ROOT / "scripts")); import run_experiments as RE

OUT = ROOT / "active_learning" / "results"; FIG = OUT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
S = A.load_shared(); D = S["D"]; CLASSES, RARE = S["classes"], S["rare"]

GREY, ACCENT = "#9a9a9a", "#2a6fdb"
COL = {"random": "#555555", "uncertainty": "#2a6fdb", "diversity": "#2e9e6b", "representativeness": "#e8833a",
       "unc_div": "#d9534f", "cov_unc": "#8a63d2", "rank_combo": "#b8860b", "info_density": "#17a2b8", "relative_rep": "#c0399b",
       "least_confidence": "#7fa7ea", "entropy": "#0b3d91", "margin_mean": "#9ec5fe", "cost_uncertainty": "#6f42c1", "cost_unc_div": "#e83e8c"}
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": .25, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold"})
def save(fig, name):
    fig.savefig(FIG / f"{name}.svg", bbox_inches="tight"); plt.show()
def short(c):  # 'E1_uncertainty' -> 'uncertainty'
    return c.split("_", 1)[1] if c[:2] in ("E1", "E2") else c
pd.set_option("display.precision", 3)

def load(names):
    R = AA.load(names)
    return AA.add_metrics(R, CLASSES, RARE)

def plot_curves(ax, R, configs, metric="macro_f1", x="n_bundles", labels=None, colors=None, band=True, lw=None):
    cv = AA.curve(R[R.config.isin(configs)], metric, x)
    for c in configs:
        g = cv[cv.config == c]
        if g.empty: continue
        col = (colors or {}).get(c) or COL.get(short(c).replace("E2_", ""), None)
        lab = (labels or {}).get(c, short(c).replace("_", " "))
        ax.plot(g.x, g["mean"], color=col, lw=(lw or {}).get(c, 2), label=lab)
        if band: ax.fill_between(g.x, g["mean"] - g.ci, g["mean"] + g.ci, color=col, alpha=.12)
    ax.set_xlabel({"n_bundles": "labelled bundles", "pages": "labelled pages", "n_docs": "labelled documents"}.get(x, x))
    ax.set_ylabel(metric.replace("_", "-"))
""")

# =====================================================================================================
md(r"""
## 1. Why active learning matters for this data

Our data: 75 synthetic German/English clinical PDF bundles (train + validation; the 15 test bundles stay locked for the final project evaluation). One bundle = one patient = 2–11 documents of 22 types.

Three properties make the *choice* of what to label important — and they come straight from the storyboard:
""")
code(r"""
B = D.groupby("bundle_id").agg(docs=("document_id", "size"), pages=("n_pages", "sum"), words=("n_words", "sum"))
cnt = D.document_type.value_counts().sort_values()
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1.6, 1, 1]})
ax[0].barh(cnt.index, cnt.values, color=[ACCENT if t in RARE else GREY for t in cnt.index]); ax[0].tick_params(axis="y", labelsize=7)
ax[0].set_title(f"1) Unbalanced: {len(RARE)} rare types have ≤ 8 documents (blue)"); ax[0].set_xlabel("documents")
ax[1].hist(B.pages, bins=range(0, 54, 3), color=GREY, edgecolor="white"); ax[1].set_xlabel("pages per bundle"); ax[1].set_ylabel("bundles")
ax[1].set_title(f"2) Cost varies {B.pages.min()}–{B.pages.max()} pages per bundle")
fam = D.family.value_counts().reindex(["school", "medication", "letters", "other"])
ax[2].bar(fam.index, fam.values, color=["#2e9e6b", "#e8833a", "#8a63d2", GREY]); ax[2].set_title("3) 11 of 22 types are look-alikes")
ax[2].set_ylabel("documents")
fig.tight_layout(); save(fig, "01_why_al")
""")
md(r"""
1. **Rare types** (care plan summary, CT report, lab report, metabolic note, …) — random labelling may not meet them for a long time.
2. **Cost is not one unit per label.** A bundle costs 3 to 50 pages of reading, so "number of labels" alone hides the real cost (Settles et al., 2008, measured that annotation time grows with document length; r = 0.29–0.57 across four corpora; Arora et al., 2009: r = 0.42 for document-level labelling).
3. **Look-alike families** (storyboard Part 5): the model knows the family (97 %) but not the exact type (77 %), and 20 pairs are *Kind B* label conflicts (same text and layout, different label). Dr. Baez confirmed these come from the data generator; in practice the same effect appears when **two annotators label the same document differently**. Uncertainty sampling is attracted to exactly these documents, which is a risk we test (Part 8).

Two decisions from the storyboard shape the setup: logistic regression uses **C = 10** (with C = 1 every probability was ≤ 0.48, so "uncertainty" was meaningless — tested again in Part 9), and our **hand-written rules are kept out of the main comparison**, because they encode knowledge we got by reading all the data (Part 7 measures how much they would distort the curves).
""")

# =====================================================================================================
md(r"""
## 2. Experimental setup

| Element | Choice | Why |
|---|---|---|
| Unlabelled pool | the 60 bundles of 4 folds | pool-based setting (VL03) |
| Evaluation data | the 5th fold (15 bundles), never labelled, never used for selection | independent evaluation (VL05) |
| Unit of labelling | **one bundle** = one patient's PDF | an annotator opens one record and labels all its documents; document-level selection is tested as a reference in Part 9 |
| Initial labelled set L0 | 6 random bundles; **identical for all strategies** within a run | equal starting conditions; cold start is tested in Part 7 |
| Budget | 3 bundles per round, 18 rounds, until the pool is empty | full learning curve, every budget readable |
| Oracle | reference labels from `annotation.json` (simulated annotator) | as required; noisy annotators in Part 8 |
| Model | TF-IDF (word 1–2-grams, fitted on pool text without labels) + logistic regression, C = 10, balanced class weights, retrained from scratch each round | fast, transparent, calibrated enough for uncertainty |
| Metric | **macro-F1** on the held-out fold (every type counts equally); also accuracy, rare-type recall, critical-type recall | 22 unbalanced types; rare and critical types matter clinically |
| Repetitions | **5 test folds × 5 seeds = 25 runs** per strategy; mean and 95 % confidence band | ≥ 5 repetitions required; paired comparisons on the same runs |

**The four required strategies** (selection unit: bundle; a bundle's uncertainty is that of its least sure document):

| Strategy | Score | Why it could help here | Why it could fail here |
|---|---|---|---|
| Random | — | baseline (VL03) | — |
| Uncertainty | margin = p(top-1) − p(top-2), lowest first | focuses on the look-alike families, the main error source | Kind B conflicts are uncertain but cannot be learned (aleatoric); redundant batches |
| Diversity | k-center greedy: farthest from everything labelled (cosine, TF-IDF) | covers rare types and unusual bundles | "different" ≠ useful (VL04); attracted to outliers |
| Representativeness | mean similarity to the pool (density), highest first | labels what is common | keeps buying the frequent types (discharge summaries, EEGs) |

The selection code:
""")
code(r"""
print(inspect.getsource(A.doc_uncertainty)); print(inspect.getsource(A.k_center)); print(inspect.getsource(A.choose))
""")
md("Check that the comparison is fair — every strategy starts from the same L0 in every run, and uses the same pool and test fold:")
code(r"""
CORE = ["E1_random", "E1_uncertainty", "E1_diversity", "E1_representativeness"]
R1 = load(CORE)
l0 = R1[R1.step == 0].groupby(["fold", "seed"]).picked.apply(lambda s: len({tuple(sorted(p)) for p in s}))
assert (l0 == 1).all(), "start sets differ"
print(f"{R1.groupby('config').size().div(19).astype(int).to_dict()} runs per strategy; identical L0 in all {len(l0)} (fold, seed) pairs; "
      f"pool = {R1.groupby(['fold']).n_bundles.max().iloc[0]} bundles; test documents per fold: {[len(y) for y in R1[(R1.step==0)&(R1.seed==0)&(R1.config=='E1_random')].y]}")
""")

# =====================================================================================================
md(r"""
## 3. Do uncertainty, diversity and representativeness beat random? (E1, E3)
""")
code(r"""
fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
plot_curves(ax[0], R1, CORE); ax[0].set_title("Macro-F1 (mean of 25 runs, band = 95 % CI)"); ax[0].legend(frameon=False)
plot_curves(ax[1], R1, CORE, metric="accuracy"); ax[1].set_title("Accuracy")
for a in ax: a.set_xlim(6, 60)
fig.suptitle("E1 · Uncertainty is above random for most budgets; representativeness is below", fontweight="bold"); fig.tight_layout()
save(fig, "03_E1_learning_curves")
""")
md("**Is the difference real?** Each strategy is compared with random on the *same* 25 runs (paired): area under the learning curve (AULC = mean macro-F1 over all rounds), bootstrap 95 % CI of the difference, number of runs won, Wilcoxon signed-rank test.")
code(r"""
T1 = AA.paired_vs(R1, "E1_random"); T1["config"] = T1.config.map(short)
display(T1.set_index("config").style.format({"aulc": "{:.3f}", "diff_vs_base": "{:+.3f}", "ci_low": "{:+.3f}", "ci_high": "{:+.3f}", "p_wilcoxon": "{:.3f}"}))
pr = AA.per_run(R1).pivot_table(index=["fold", "seed"], columns="config", values="aulc")
fig, ax = plt.subplots(figsize=(8, 3.6))
for i, c in enumerate(CORE[1:]):
    d = pr[c] - pr["E1_random"]
    ax.scatter(np.full(len(d), i) + np.random.default_rng(0).uniform(-.12, .12, len(d)), d, s=18, color=COL[short(c)], alpha=.7)
    ax.errorbar(i + .25, d.mean(), yerr=1.96 * d.std() / np.sqrt(len(d)), fmt="o", color="k", capsize=4)
ax.axhline(0, color="k", lw=1); ax.set_xticks(range(3), [short(c) for c in CORE[1:]]); ax.set_ylabel("AULC − random (per run)")
ax.set_title("Each dot = one of the 25 paired runs"); save(fig, "03_E1_paired")
""")
md(ins("E1"))

md(r"""
### Variability: how much of the spread is the strategy, and how much is luck?
The 25 runs differ in the test fold and the seed (L0). A two-factor decomposition of the AULC shows how much each factor contributes.
""")
code(r"""
VD = AA.variance_decomposition(R1, CORE); display(VD.style.format("{:.0%}"))
fig, ax = plt.subplots(figsize=(14, 3.6), ncols=2)
for c in ["E1_random", "E1_uncertainty"]:
    for (k, s), g in R1[R1.config == c].groupby(["fold", "seed"]):
        ax[0 if c == "E1_random" else 1].plot(g.n_bundles, g.macro_f1, color=COL[short(c)], alpha=.25, lw=1)
for a, t in zip(ax, ["random: 25 individual runs", "uncertainty: 25 individual runs"]): a.set_title(t); a.set_xlabel("labelled bundles"); a.set_ylim(.2, .9)
save(fig, "03_E1_spaghetti")
""")
md(ins("variance"))

# =====================================================================================================
md(r"""
## 4. The budget scoreboard (E1 + E9 + E13)

Labels are expensive, so the result that matters to a hospital is in two readings of the same curves (VL03, "compare vertically / horizontally"):

* **Same budget → how much better?** macro-F1 gain over random at a fixed number of labelled bundles.
* **Same quality → how much cheaper?** labelling needed to reach a target, counted in **bundles, documents, pages and words**. Pages and words are what an annotator actually reads; we do not convert to hours with an invented rate.
""")
code(r"""
FULL = R1[R1.n_bundles == 60].macro_f1.mean()
TARGETS = {"90 % of full-data F1": .90 * FULL, "95 % of full-data F1": .95 * FULL, "macro-F1 0.60": .60, "macro-F1 0.65": .65}
SB = AA.same_budget(R1, "E1_random", [9, 15, 24, 36, 48])
SB["config"] = SB.config.map(short)
display(Markdown(f"**Same budget** (full-data macro-F1 = {FULL:.3f}): value and paired gain vs random ± 95 % CI"))
display(SB.pivot_table(index="config", columns="budget", values="value").style.format("{:.3f}"))
display(SB[SB.config != "random"].assign(gain=lambda d: d.apply(lambda r: f"{r.gain:+.3f} ± {r.ci:.3f} ({r.wins}/25)", axis=1)).pivot_table(index="config", columns="budget", values="gain", aggfunc="first"))
SV = AA.savings_table(R1, "E1_random", TARGETS); SV["config"] = SV.config.map(short)
SV.to_csv(OUT / "scoreboard_E1.csv", index=False)
display(Markdown("**Same quality**: median labelling needed per run, and saving vs random (negative = more expensive)"))
display(SV.pivot_table(index=["target", "config"], values=["n_bundles", "saving_n_bundles_pct", "pages", "saving_pages_pct", "words", "saving_words_pct"]).round(1)
        [["n_bundles", "saving_n_bundles_pct", "pages", "saving_pages_pct", "words", "saving_words_pct"]])
""")
code(r"""
fig, ax = plt.subplots(1, 2, figsize=(14, 4.4))
plot_curves(ax[0], R1, CORE, x="pages"); ax[0].set_title("Same curves, x = pages actually read"); ax[0].legend(frameon=False)
t = SV[SV.target == "95 % of full-data F1"].set_index("config").reindex(["uncertainty", "diversity", "representativeness"])
x = np.arange(len(t)); w = .38
ax[1].bar(x - w/2, t.saving_n_bundles_pct, w, color=GREY, label="saving in bundles")
ax[1].bar(x + w/2, t.saving_pages_pct, w, color=ACCENT, label="saving in pages")
for i, (a, b) in enumerate(zip(t.saving_n_bundles_pct, t.saving_pages_pct)):
    ax[1].text(i - w/2, a + (1 if a >= 0 else -4), f"{a:.0f} %", ha="center", fontsize=8); ax[1].text(i + w/2, b + (1 if b >= 0 else -4), f"{b:.0f} %", ha="center", fontsize=8)
ax[1].axhline(0, color="k", lw=1); ax[1].set_xticks(x, t.index); ax[1].set_ylabel("% less labelling than random")
ax[1].set_title("To reach 95 % of the full-data score: savings shrink when pages are counted"); ax[1].legend(frameon=False)
fig.tight_layout(); save(fig, "04_scoreboard")
""")
md(ins("scoreboard"))
md(r"""
**Turning pages into hours (for the hospital to fill in).** Hours saved = pages saved × the hospital's *own* measured minutes per page ÷ 60. As a worked example only: Arora et al. (2009) measured 165 ± 69 s per document for document-level labelling (movie reviews, ~650 words); our median document has 224 words. We do not use this to claim hours for our data — reading speed of clinical staff on German clinical letters is different — but the formula makes the saving transferable.

### E13 · Does the best strategy depend on the budget?
Hospitals differ in how much they can label. For every budget point: which strategy is best, and is it significantly better than random?
""")

# (budget regime figure is added after E2 is loaded, so it can include the combined strategies)

# =====================================================================================================
md(r"""
## 5. How to ask: acquisition functions and combinations (E2)

* **Uncertainty functions** (VL03): least confidence, margin, entropy; and bundle score = *max* vs *mean* over its documents.
* **Combinations** (VL05): uncertainty → diversity (two-stage: 9 most uncertain, then k-center picks 3), coverage → uncertainty (cluster the pool, most uncertain per cluster), rank combination (uncertainty rank + novelty rank), information density (uncertainty × representativeness), relative representativeness (common in the pool, rare in the labelled set).
""")
code(r"""
E2 = [c.name for c in RE.GRID if c.group == "E2"]
R2 = pd.concat([R1, load(E2)], ignore_index=True)
fig, ax = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True)
plot_curves(ax[0], R2, ["E1_random", "E1_uncertainty", "E2_least_confidence", "E2_entropy", "E2_margin_mean"],
            colors={"E2_least_confidence": COL["least_confidence"], "E2_entropy": COL["entropy"], "E2_margin_mean": COL["margin_mean"]},
            labels={"E1_uncertainty": "margin (max)", "E2_margin_mean": "margin (mean over bundle)", "E2_least_confidence": "least confidence", "E2_entropy": "entropy"}, band=False)
ax[0].set_title("Uncertainty functions"); ax[0].legend(frameon=False, fontsize=8)
plot_curves(ax[1], R2, ["E1_random", "E1_uncertainty", "E2_unc_div", "E2_cov_unc", "E2_rank_combo", "E2_info_density", "E2_relative_rep"],
            colors={f"E2_{k}": COL[k] for k in ["unc_div", "cov_unc", "rank_combo", "info_density", "relative_rep"]},
            labels={"E1_uncertainty": "uncertainty", "E2_unc_div": "uncertainty → diversity", "E2_cov_unc": "coverage → uncertainty",
                    "E2_rank_combo": "rank combination", "E2_info_density": "information density", "E2_relative_rep": "relative representativeness"}, band=False)
ax[1].set_title("Combined strategies (VL05)"); ax[1].legend(frameon=False, fontsize=8)
for a in ax: a.set_xlim(6, 60)
fig.tight_layout(); save(fig, "05_E2_curves")
T2 = AA.paired_vs(R2, "E1_random"); T2["config"] = T2.config.str.replace(r"^E\d_", "", regex=True)
T2.to_csv(OUT / "paired_E1_E2.csv", index=False)
fig, ax = plt.subplots(figsize=(9, 4.2))
t = T2.sort_values("diff_vs_base")
ax.barh(t.config, t.diff_vs_base, xerr=[t.diff_vs_base - t.ci_low, t.ci_high - t.diff_vs_base], color=[ACCENT if lo > 0 else ("#d9534f" if hi < 0 else GREY) for lo, hi in zip(t.ci_low, t.ci_high)], capsize=3)
ax.axvline(0, color="k", lw=1); ax.set_xlabel("AULC gain over random (95 % bootstrap CI)"); ax.set_title("Blue = significantly better than random, red = significantly worse")
save(fig, "05_E2_gain"); display(T2.set_index("config").round(3))
SV2 = AA.savings_table(R2[R2.config.isin(["E1_random", "E1_uncertainty", "E2_entropy", "E2_least_confidence", "E2_unc_div", "E2_rank_combo"])], "E1_random", TARGETS)
SV2["config"] = SV2.config.map(lambda c: c.split("_", 1)[1]); SV2.to_csv(OUT / "scoreboard_E2.csv", index=False)
display(Markdown("**Budget scoreboard for the uncertainty variants** (median per run; saving vs random):"))
display(SV2[SV2.target.isin(["90 % of full-data F1", "95 % of full-data F1"])].pivot_table(index=["target", "config"], values=["n_bundles", "saving_n_bundles_pct", "pages", "saving_pages_pct"]).round(1)[["n_bundles", "saving_n_bundles_pct", "pages", "saving_pages_pct"]])
T95 = AA.cost_to_target(R2[R2.config.isin(["E1_random", "E2_entropy", "E1_uncertainty"])], .95 * FULL).set_index(["config", "fold", "seed"])
T95 = T95[["pages"]].fillna(R2.groupby(["config", "fold", "seed"])[["pages"]].max()).pages.unstack(0)
rng = np.random.default_rng(0)
for c in ["E2_entropy", "E1_uncertainty"]:
    d = T95["E1_random"] - T95[c]; b = [rng.choice(d, len(d)).mean() for _ in range(5000)]
    print(f"{c.split('_',1)[1]:12s}: pages saved per run to reach 95 % = {d.mean():.0f} (95 % CI {np.percentile(b, 2.5):.0f} to {np.percentile(b, 97.5):.0f}) of {T95['E1_random'].mean():.0f} for random")
""")
md(ins("E2"))
code(r"""
best = ["E1_random", "E1_uncertainty", "E1_diversity", "E2_entropy", "E2_unc_div", "E6_kmeans_unc_div"]
R13 = pd.concat([R2, load(["E6_kmeans_unc_div"])], ignore_index=True)
budgets = sorted(R13.n_bundles.unique())[1:-1]
SBall = AA.same_budget(R13[R13.config.isin(best)], "E1_random", budgets)
REG = {"E1_uncertainty": "uncertainty (margin)", "E1_diversity": "diversity", "E2_entropy": "uncertainty (entropy)", "E2_unc_div": "uncertainty → diversity", "E6_kmeans_unc_div": "k-means start + unc → div"}
REGC = {"E1_uncertainty": COL["uncertainty"], "E1_diversity": COL["diversity"], "E2_entropy": COL["entropy"], "E2_unc_div": COL["unc_div"], "E6_kmeans_unc_div": "#f39c12"}
fig, ax = plt.subplots(figsize=(12, 3.8))
for c in best[1:]:
    g = SBall[SBall.config == c]
    col = REGC[c]
    ax.plot(g.budget, g.gain, "-o", ms=3, color=col, label=REG[c])
    ax.fill_between(g.budget, g.gain - g.ci, g.gain + g.ci, color=col, alpha=.1)
ax.axhline(0, color="k", lw=1)
for x0, x1, lab in [(6, 12, "small clinic"), (12, 30, "medium"), (30, 60, "large hospital")]:
    ax.axvspan(x0, x1, color=GREY, alpha=.06 if lab != "medium" else .12); ax.text((x0 + x1) / 2, 0.03, lab, ha="center", va="bottom", fontsize=9, color="#555", transform=ax.get_xaxis_transform())
ax.set_xlabel("labelling budget (bundles)"); ax.set_ylabel("macro-F1 gain over random"); ax.legend(frameon=False, fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.2))
ax.set_title("E13 · The advantage of active learning depends on the budget"); save(fig, "04_E13_budget_regimes")
win = SBall[SBall.config != "E1_random"].loc[lambda d: d.groupby("budget").gain.idxmax()][["budget", "config", "gain", "ci", "wins"]]
win["config"] = win.config.map(REG); display(win.set_index("budget").T)
""")
md(ins("E13"))

# =====================================================================================================
md(r"""
## 6. What does each strategy actually buy? (E4)

A learning curve shows *how much* a strategy helps, not *why*. Here we look inside the labelled sets: which types they contain, how fast rare and critical types are found, and whether the budget goes to near-duplicates, Kind B label conflicts or bad scans.
""")
code(r"""
SEL = ["E1_random", "E1_uncertainty", "E1_diversity", "E1_representativeness", "E2_unc_div"]
RS = R2[R2.config.isin(SEL)]
fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
plot_curves(ax[0], RS, SEL, metric="n_types_seen", band=False); ax[0].set_title("Types seen in the labelled set (of 22)"); ax[0].set_xlim(6, 36)
plot_curves(ax[1], RS, SEL, metric="rare_recall"); ax[1].set_title(f"Recall on the {len(RARE)} rare types"); ax[1].set_xlim(6, 60)
plot_curves(ax[2], RS, SEL, metric="critical_recall"); ax[2].set_title("Recall on safety-critical types"); ax[2].set_xlim(6, 60)
ax[0].legend(frameon=False, fontsize=8); fig.tight_layout(); save(fig, "06_E4_types_rare_critical")
""")
code(r"""
step3 = RS[RS.step == 3]
mix = pd.DataFrame({short(c).replace("E2_", ""): pd.DataFrame(list(g.labelled_types)).fillna(0).mean() for c, g in step3.groupby("config")}).fillna(0)
mix = mix.loc[D.document_type.value_counts().index]
fig, ax = plt.subplots(figsize=(9, 7))
im = ax.imshow(mix.values, aspect="auto", cmap="Blues"); ax.set_yticks(range(len(mix)), mix.index, fontsize=7); ax.set_xticks(range(mix.shape[1]), mix.columns, rotation=20, fontsize=8)
for i in range(mix.shape[0]):
    for j in range(mix.shape[1]): ax.text(j, i, f"{mix.iat[i, j]:.1f}", ha="center", va="center", fontsize=6, color="white" if mix.iat[i, j] > mix.values.max() * .6 else "black")
ax.set_title("Average labelled documents per type after 15 bundles (types sorted by frequency)"); plt.colorbar(im, fraction=.03)
save(fig, "06_E4_type_mix")
""")
code(r"""
rows = []
for c, g in RS[RS.step.between(0, 9)].groupby("config"):    # the first 10 rounds = the budgets a hospital is likely to use
    g = g.dropna(subset=["pick_pages"])
    sims = np.concatenate(g.pick_max_sim.values)
    prof = pd.DataFrame(list(g.pick_profiles)).fillna(0).sum()
    rows.append(dict(strategy=short(c).replace("E2_", ""), pages_per_bundle=g.pick_pages.sum() / (3 * len(g)),
                     similarity_to_nearest_labelled=sims.mean(), kindB_docs_per_round=g.pick_kindB_docs.mean(),
                     lookalike_doc_share=g.pick_lookalike_docs.sum() / prof.sum(),
                     scan200_share=prof.get("office_scan_medium_200dpi", 0) / prof.sum()))
BUY = pd.DataFrame(rows).set_index("strategy")
pool_ref = dict(pages_per_bundle=D.groupby("bundle_id").n_pages.sum().mean(), lookalike_doc_share=D.family.isin(["medication", "school", "letters"]).mean(),
                scan200_share=(D.profile == "office_scan_medium_200dpi").mean(), kindB_docs_per_round=3 * D.kindB.sum() / D.bundle_id.nunique())
BUY.loc["(pool average)"] = pd.Series(pool_ref)
display(BUY.style.format({"pages_per_bundle": "{:.1f}", "similarity_to_nearest_labelled": "{:.2f}", "kindB_docs_per_round": "{:.2f}", "lookalike_doc_share": "{:.0%}", "scan200_share": "{:.0%}"}))
""")
md(ins("E4"))

# =====================================================================================================
md(r"""
## 7. Are we fooling ourselves? (E5–E8)

### E5 · Does our feature engineering bias the curves? (the professor's question)
Same strategies with three models: **plain** (TF-IDF + LR), **fair** (+ school specialist + rules *mined automatically from the bundles labelled so far*), **hand** (+ specialist + our hand-written rules, found by reading *all* training data).
""")
code(r"""
R5 = pd.concat([R1, load([c.name for c in RE.GRID if c.group == "E5"]), R2[R2.config == "E2_unc_div"]], ignore_index=True)
MODEL_COL = {"plain": GREY, "fair": ACCENT, "hand": "#d9534f"}
fig, ax = plt.subplots(1, 3, figsize=(16, 4.4), sharey=True)
for a, s in zip(ax, ["random", "uncertainty", "unc_div"]):
    names = {"plain": f"E1_{s}" if s != "unc_div" else "E2_unc_div", "fair": f"E5_fair_{s}", "hand": f"E5_hand_{s}"}
    plot_curves(a, R5, list(names.values()), labels={v: k for k, v in names.items()}, colors={v: MODEL_COL[k] for k, v in names.items()})
    a.set_title(f"{s.replace('unc_div', 'uncertainty → diversity')} selection"); a.set_xlim(6, 60)
ax[0].legend(frameon=False); fig.suptitle("E5 · Hand rules lift the start of every curve: knowledge the labels did not pay for", fontweight="bold"); fig.tight_layout()
save(fig, "07_E5_feature_bias")
rows = []
for m in ["plain", "fair", "hand"]:
    for s in ["random", "uncertainty", "unc_div"]:
        n = {"plain": f"E1_{s}" if s != "unc_div" else "E2_unc_div", "fair": f"E5_fair_{s}", "hand": f"E5_hand_{s}"}[m]
        g = R5[R5.config == n]
        rows.append(dict(model=m, strategy=s, f1_at_6=g[g.n_bundles == 6].macro_f1.mean(), f1_at_15=g[g.n_bundles == 15].macro_f1.mean(), f1_at_60=g[g.n_bundles == 60].macro_f1.mean(), aulc=AA.per_run(g).aulc.mean()))
E5T = pd.DataFrame(rows).pivot_table(index="model", columns="strategy", values=["f1_at_6", "f1_at_15", "f1_at_60", "aulc"])
E5gain = pd.DataFrame({m: {s: E5T.loc[m, ("aulc", s)] - E5T.loc[m, ("aulc", "random")] for s in ["uncertainty", "unc_div"]} for m in ["plain", "fair", "hand"]}).T
display(E5T.round(3)); display(Markdown("**AULC gain of active learning over random, per model:**")); display(E5gain.round(3))
""")
md(ins("E5"))

md("### E6 · Cold start, E7 · batch size, E8 · representation")
code(r"""
R678 = pd.concat([R2, load([c.name for c in RE.GRID if c.group in ("E6", "E7", "E8")])], ignore_index=True)
fig, ax = plt.subplots(1, 3, figsize=(17, 4.4))
plot_curves(ax[0], R678, ["E1_random", "E6_kmeans_random", "E1_uncertainty", "E6_kmeans_uncertainty", "E2_unc_div", "E6_kmeans_unc_div"],
            colors={"E6_kmeans_random": "#aaaaaa", "E6_kmeans_uncertainty": "#9ec5fe", "E2_unc_div": COL["unc_div"], "E6_kmeans_unc_div": "#f1a9a7"},
            labels={"E1_random": "random L0 → random", "E6_kmeans_random": "k-means L0 → random", "E1_uncertainty": "random L0 → uncertainty",
                    "E6_kmeans_uncertainty": "k-means L0 → uncertainty", "E2_unc_div": "random L0 → unc → div", "E6_kmeans_unc_div": "k-means L0 → unc → div"}, band=False)
ax[0].set_title("E6 cold start: how the first 6 bundles are chosen"); ax[0].set_xlim(6, 36); ax[0].legend(frameon=False, fontsize=7)
plot_curves(ax[1], R678, ["E7_b1_random", "E7_b1_unc_div", "E2_unc_div", "E1_random", "E7_b6_random", "E7_b6_unc_div"],
            colors={"E7_b1_random": "#cccccc", "E7_b1_unc_div": "#f5b7b1", "E7_b6_random": "#333333", "E7_b6_unc_div": "#922b21", "E2_unc_div": COL["unc_div"]},
            labels={"E7_b1_random": "random, 1/round", "E7_b1_unc_div": "unc → div, 1/round", "E1_random": "random, 3/round", "E2_unc_div": "unc → div, 3/round",
                    "E7_b6_random": "random, 6/round", "E7_b6_unc_div": "unc → div, 6/round"}, band=False)
ax[1].set_title("E7 batch size (bundles per round)"); ax[1].set_xlim(6, 60); ax[1].legend(frameon=False, fontsize=7)
plot_curves(ax[2], R678, ["E1_random", "E1_diversity", "E8_layout_diversity", "E1_representativeness", "E8_layout_representativeness", "E2_unc_div", "E8_layout_unc_div"],
            colors={"E8_layout_diversity": "#8fd19e", "E8_layout_representativeness": "#f5c28e", "E2_unc_div": COL["unc_div"], "E8_layout_unc_div": "#f1a9a7"},
            labels={"E1_diversity": "diversity (words)", "E8_layout_diversity": "diversity (layout)", "E1_representativeness": "representativeness (words)",
                    "E8_layout_representativeness": "representativeness (layout)", "E2_unc_div": "unc → div (words)", "E8_layout_unc_div": "unc → div (layout)"}, band=False)
ax[2].set_title("E8 representation used for distances"); ax[2].set_xlim(6, 60); ax[2].legend(frameon=False, fontsize=7)
fig.tight_layout(); save(fig, "07_E6_E7_E8")
T678 = AA.paired_vs(R678[R678.config.isin(["E1_random", "E6_kmeans_random", "E6_kmeans_uncertainty", "E6_kmeans_diversity", "E6_kmeans_unc_div", "E8_layout_diversity", "E8_layout_representativeness", "E8_layout_unc_div"])], "E1_random")
display(T678.set_index("config").round(3))
types0 = R678[(R678.step == 0)].groupby("config").n_types_seen.mean()
display(Markdown(f"Types covered by the 6 start bundles: random L0 = {types0['E1_random']:.1f}, k-means L0 = {types0['E6_kmeans_random']:.1f} (of 22)."))
b1 = R678[R678.config.isin(["E7_b1_random", "E7_b1_unc_div", "E7_b6_random", "E7_b6_unc_div", "E1_random", "E2_unc_div"])]
display(b1[b1.n_bundles.isin([12, 18, 24, 36])].pivot_table(index="config", columns="n_bundles", values="macro_f1").round(3))
""")
md(ins("E678"))

# =====================================================================================================
md(r"""
## 8. The hospital view (E9–E14, E16)

### E9 · Cost-aware selection: uncertainty per page
""")
code(r"""
R9 = pd.concat([R2, load(["E9_cost_uncertainty", "E9_cost_unc_div"])], ignore_index=True)
fig, ax = plt.subplots(1, 2, figsize=(14, 4.4))
sel9 = ["E1_random", "E1_uncertainty", "E2_unc_div", "E9_cost_uncertainty", "E9_cost_unc_div"]
lab9 = {"E1_uncertainty": "uncertainty", "E2_unc_div": "unc → div", "E9_cost_uncertainty": "uncertainty per page", "E9_cost_unc_div": "unc → div per page"}
plot_curves(ax[0], R9, sel9, labels=lab9, band=False); ax[0].set_title("x = bundles"); ax[0].set_xlim(6, 60)
plot_curves(ax[1], R9, sel9, labels=lab9, x="pages", band=False); ax[1].set_title("x = pages read (the real cost)"); ax[1].legend(frameon=False, fontsize=8)
fig.suptitle("E9 · Counting what the annotator really reads changes the ranking", fontweight="bold"); fig.tight_layout(); save(fig, "08_E9_cost")
SV9 = AA.savings_table(R9[R9.config.isin(sel9)], "E1_random", {"95 % of full-data F1": .95 * FULL, "macro-F1 0.60": .60})
SV9["config"] = SV9.config.map(lambda c: lab9.get(c, "random")); SV9.to_csv(OUT / "scoreboard_cost.csv", index=False)
display(SV9.pivot_table(index=["target", "config"], values=["n_bundles", "saving_n_bundles_pct", "pages", "saving_pages_pct"]).round(1)[["n_bundles", "saving_n_bundles_pct", "pages", "saving_pages_pct"]])
""")
md(ins("E9"))

md(r"""
### E10 · The ambiguity trap: Kind B label conflicts and look-alike families
Uncertainty sampling prefers documents the model cannot decide. If they *cannot be decided at all* (identical pages with different labels — or, in a real hospital, two annotators disagreeing), those labels teach nothing (aleatoric uncertainty, VL03). Two checks: (a) how much of each strategy's budget goes into Kind B documents; (b) does the curve change when those conflicts are removed, and does **family-level uncertainty** (confusion *inside* a look-alike family is not counted as uncertainty) help?
""")
code(r"""
R10 = pd.concat([R2, load([c.name for c in RE.GRID if c.group == "E10"])], ignore_index=True)
fig, ax = plt.subplots(1, 3, figsize=(17, 4.4))
kb = R10[R10.config.isin(["E1_random", "E1_uncertainty", "E1_diversity", "E2_unc_div", "E10_family_uncertainty", "E10_family_unc_div"])].groupby(["config", "n_bundles"]).kindB_in_lab.mean().unstack(0)
for c in kb.columns:
    ax[0].plot(kb.index, kb[c], color=COL.get(short(c).replace("E2_", "").replace("E10_family_", ""), GREY), ls="--" if "family" in c else "-", label=c.replace("E1_", "").replace("E2_", "").replace("E10_family_", "family-level "))
ax[0].set_title("Kind B conflict documents in the labelled set"); ax[0].set_xlabel("labelled bundles"); ax[0].legend(frameon=False, fontsize=7); ax[0].set_xlim(6, 36)
plot_curves(ax[1], R10, ["E1_random", "E1_uncertainty", "E10_family_uncertainty", "E2_unc_div", "E10_family_unc_div"],
            colors={"E10_family_uncertainty": "#9ec5fe", "E10_family_unc_div": "#f1a9a7"}, labels={"E10_family_uncertainty": "family-level uncertainty", "E10_family_unc_div": "family-level unc → div", "E2_unc_div": "unc → div"}, band=False)
ax[1].set_title("Ambiguity-aware uncertainty"); ax[1].set_xlim(6, 60); ax[1].legend(frameon=False, fontsize=7)
plot_curves(ax[2], R10, ["E10_noKindB_random", "E10_noKindB_uncertainty", "E10_noKindB_diversity", "E10_noKindB_unc_div"],
            colors={"E10_noKindB_random": COL["random"], "E10_noKindB_uncertainty": COL["uncertainty"], "E10_noKindB_diversity": COL["diversity"], "E10_noKindB_unc_div": COL["unc_div"]},
            labels={"E10_noKindB_random": "random", "E10_noKindB_uncertainty": "uncertainty", "E10_noKindB_diversity": "diversity", "E10_noKindB_unc_div": "unc → div"})
ax[2].set_title("Data with the 20 Kind B conflicts removed"); ax[2].set_xlim(6, 60); ax[2].legend(frameon=False, fontsize=7)
fig.tight_layout(); save(fig, "08_E10_ambiguity")
gainB = pd.DataFrame({"with conflicts": AA.paired_vs(R10[R10.config.isin(["E1_random", "E1_uncertainty", "E1_diversity", "E2_unc_div"])], "E1_random").set_index("config").diff_vs_base.rename(lambda c: c.split("_", 1)[1]),
                      "conflicts removed": AA.paired_vs(R10[R10.config.str.startswith("E10_noKindB")], "E10_noKindB_random").set_index("config").diff_vs_base.rename(lambda c: c.replace("E10_noKindB_", ""))})
display(Markdown("**AULC gain over random, with and without the label conflicts:**")); display(gainB.round(3))
display(AA.paired_vs(R10[R10.config.isin(["E1_uncertainty", "E10_family_uncertainty"])], "E1_uncertainty").round(3))
display(AA.paired_vs(R10[R10.config.isin(["E2_unc_div", "E10_family_unc_div"])], "E2_unc_div").round(3))
""")
md(ins("E10"))

md(r"""
### E11 · Annotators who make mistakes
Real labels are not perfect, and the mistakes are not random: an annotator confuses a *medication plan* with a *medication reconciliation*, not with an EEG report. We simulate a persistent annotator error: 5 % or 10 % of look-alike-family documents receive a wrong type from the same family (evaluation still uses the reference labels).
""")
code(r"""
R11 = pd.concat([R2, load([c.name for c in RE.GRID if c.group == "E11"])], ignore_index=True)
rows = []
for lvl, pre in [(0, None), (5, "E11_noise05_"), (10, "E11_noise10_")]:
    for s in ["random", "uncertainty", "diversity", "unc_div"]:
        n = (f"E1_{s}" if s != "unc_div" else "E2_unc_div") if pre is None else pre + s
        g = R11[R11.config == n]
        rows.append(dict(noise=lvl, strategy=s, aulc=AA.per_run(g).aulc.mean(), f1_at_60=g[g.n_bundles == 60].macro_f1.mean(), wrong_labels_in_set=g.label_noise_in_lab.mean()))
N = pd.DataFrame(rows)
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for s in ["random", "uncertainty", "diversity", "unc_div"]:
    g = N[N.strategy == s]; ax[0].plot(g.noise, g.aulc, "-o", color=COL[s], label=s.replace("unc_div", "unc → div"))
    ax[1].plot(g.noise, g.wrong_labels_in_set, "-o", color=COL[s])
ax[0].set_xlabel("annotator error rate in look-alike families (%)"); ax[0].set_ylabel("AULC (macro-F1)"); ax[0].legend(frameon=False); ax[0].set_title("Does active learning survive label noise?")
ax[1].set_xlabel("annotator error rate (%)"); ax[1].set_ylabel("share of wrong labels in the labelled set"); ax[1].set_title("Who collects more of the wrong labels?")
fig.tight_layout(); save(fig, "08_E11_noise")
display(N.pivot_table(index="strategy", columns="noise", values=["aulc", "wrong_labels_in_set"]).round(3))
gainN = N.pivot_table(index="noise", columns="strategy", values="aulc"); display(Markdown("**AULC gain over random at each noise level:**")); display(gainN.sub(gainN.random, axis=0).drop(columns="random").round(3))
""")
md(ins("E11"))

md(r"""
### E12 · When should the hospital stop paying for labels?
Stabilizing predictions (Bloodgood & Vijay-Shanker, 2009; VL05): after every round, compare the new model's predictions with the previous model's on a fixed unlabelled monitoring set (all pool documents) using Cohen's κ; stop when the mean κ over the last 3 rounds reaches 0.99 (also 0.97 and 0.95).
""")
code(r"""
K = AA.stability(R2[R2.config.isin(["E1_random", "E1_uncertainty", "E1_diversity", "E2_unc_div"])])
final = R2.groupby(["config", "fold", "seed"]).macro_f1.last()
rows = []
for thr in (0.95, 0.97, 0.99):
    st = AA.stop_points(K, final, thr=thr)
    for c, g in st.groupby("config"):
        rows.append(dict(threshold=thr, strategy=c.split("_", 1)[1], stopped_share=g.stopped.mean(), median_stop_bundles=g.stop_bundles.median(),
                         f1_at_stop=g.f1_at_stop.mean(), f1_full=g.f1_full.mean(), f1_left_on_table=(g.f1_full - g.f1_at_stop).mean()))
STOP = pd.DataFrame(rows); STOP.to_csv(OUT / "stopping.csv", index=False)
fig, ax = plt.subplots(figsize=(9, 3.8))
kc = K.groupby(["config", "n_bundles"]).kappa.mean().unstack(0)
for c in kc.columns: ax.plot(kc.index, kc[c], color=COL[c.split("_", 1)[1]], label=c.split("_", 1)[1].replace("unc_div", "unc → div"))
for t in (0.95, 0.97, 0.99): ax.axhline(t, color="k", ls=":", lw=.8)
ax.set_xlabel("labelled bundles"); ax.set_ylabel("κ (previous vs new model)"); ax.set_title("Predictions stabilise as labels accumulate"); ax.legend(frameon=False, fontsize=8)
save(fig, "08_E12_stopping"); display(STOP.round(3))
""")
md(ins("E12"))

md(r"""
### E14 · Pool-based vs stream-based labelling
In a hospital, records often arrive day by day: there is no complete pool to choose from, and the decision *label or skip* must be made when a bundle arrives. Stream simulation on the same folds and seeds: bundles arrive in random order; **random stream** labels each bundle with probability budget/stream length; **uncertainty stream** labels a bundle if its uncertainty is above the median of the last 15 seen; budget = 30 bundles; retraining after every 3 new labels. Second scenario: a document type (video-EEG monitoring report) only appears in the second half of the stream, like a new form introduced mid-year.
""")
code(r"""
ST = pd.read_pickle(ROOT / "cache" / "runs" / "E14_stream.pkl")
fig, ax = plt.subplots(1, 2, figsize=(14, 4.4))
for (pol, late), g in ST.groupby(["policy", "late_type"]):
    m = g.groupby("n_bundles").macro_f1.agg(["mean", "count"]); m = m[m["count"] >= 10]
    ax[0 if not late else 1].plot(m.index, m["mean"], "-o", ms=3, color=COL["uncertainty" if pol == "uncertainty" else "random"], label=f"stream: {pol}")
pool = AA.curve(R2[R2.config.isin(["E1_random", "E1_uncertainty"])])
for c in ["E1_random", "E1_uncertainty"]:
    g = pool[(pool.config == c) & (pool.x <= 30)]; ax[0].plot(g.x, g["mean"], "--", color=COL[short(c)], label=f"pool: {short(c)}")
ax[0].set_title("Stream vs pool (same budget, same folds and seeds)"); ax[1].set_title("A new document type arrives mid-stream")
for a in ax: a.set_xlabel("labelled bundles"); a.set_ylabel("macro-F1"); a.legend(frameon=False, fontsize=8)
fig.tight_layout(); save(fig, "08_E14_stream")
last = ST.sort_values("seen").groupby(["policy", "late_type", "fold", "seed"]).last().reset_index()
tab = last.groupby(["late_type", "policy"]).agg(final_f1=("macro_f1", "mean"), bundles_used=("n_bundles", "mean"), new_type_labelled=("late_type_labelled", "mean"), new_type_recall=("late_type_recall", "mean"))
pool30 = R2[(R2.n_bundles == 30) & R2.config.isin(["E1_random", "E1_uncertainty"])].groupby("config").macro_f1.mean()
display(tab.round(3)); display(Markdown(f"Pool-based at 30 bundles: random {pool30['E1_random']:.3f}, uncertainty {pool30['E1_uncertainty']:.3f}."))
""")
md(ins("E14"))

md(r"""
### E16 · A second hospital (scanner shift), error cost, and who has to label
* **Scanner shift:** labels come only from digital and 300 dpi bundles (hospital A); the model is used on 200 dpi scans (hospital B). *Relative representativeness* (VL04) chooses bundles that are common among hospital B's (unlabelled) scans but rare in what is already labelled.
* **Error cost:** recall on the safety-critical types (medication documents and seizure action plans; WHO 2017, *Medication Without Harm*) is shown separately (Part 6).
* **Who labels:** documents of the look-alike families need an expert (or a second annotator); the rest can be labelled by a documentation assistant. Pages per role for each strategy.
""")
code(r"""
R16 = load([c.name for c in RE.GRID if c.group == "E16"])
fig, ax = plt.subplots(1, 2, figsize=(14, 4.4))
plot_curves(ax[0], R16, [f"E16_shift_{s}" for s in ["random", "uncertainty", "diversity", "representativeness", "relative_rep"]],
            colors={f"E16_shift_{s}": COL[s] for s in ["random", "uncertainty", "diversity", "representativeness", "relative_rep"]},
            labels={f"E16_shift_{s}": s.replace("_", " ") for s in ["random", "uncertainty", "diversity", "representativeness", "relative_rep"]}, band=False)
ax[0].set_title("Hospital A labels, hospital B scans (macro-F1 on B)"); ax[0].legend(frameon=False, fontsize=8)
T16 = AA.paired_vs(R16, "E16_shift_random"); T16["config"] = T16.config.str.replace("E16_shift_", "")
roles = []
for c, g in R2[R2.config.isin(SEL) & (R2.n_bundles == 24)].groupby("config"):
    exp = np.mean([sum(v for t, v in lt.items() if H.FAMILY.get(t)) / sum(lt.values()) for lt in g.labelled_types])
    roles.append(dict(strategy=short(c).replace("E2_", ""), expert_share_of_docs=exp))
RO = pd.DataFrame(roles).set_index("strategy")
ax[1].barh(RO.index, RO.expert_share_of_docs, color=[COL.get(s, GREY) for s in RO.index]); ax[1].axvline(D.family.isin(["medication", "school", "letters"]).mean(), color="k", ls=":")
ax[1].set_xlabel("share of labelled documents that need an expert (look-alike families)"); ax[1].set_title("Who has to label? (after 24 bundles; dotted = pool share)")
fig.tight_layout(); save(fig, "08_E16_shift_roles"); display(T16.set_index("config").round(3))
""")
md(ins("E16"))

# =====================================================================================================
md(r"""
## 9. Hidden factors that move the curve (E15)

Settings that are rarely reported but can change which strategy "wins". Each is varied while everything else stays fixed.
""")
code(r"""
R15 = pd.concat([R2, load([c.name for c in RE.GRID if c.group == "E15"])], ignore_index=True)
rows = []
for setting, pre in [("C = 1", "E15_C1_"), ("C = 10 (main)", None), ("C = 30", "E15_C30_"), ("no class weights", "E15_noweight_")]:
    names = {s: (f"E1_{s}" if s != "unc_div" else "E2_unc_div") if pre is None else pre + s for s in ["random", "uncertainty", "unc_div"]}
    g = R15[R15.config.isin(names.values())]
    pv = AA.per_run(g).pivot_table(index=["fold", "seed"], columns="config", values="aulc")
    ece = g.groupby("config").ece.mean()
    rows.append(dict(setting=setting, random_aulc=pv[names["random"]].mean(), uncertainty_gain=(pv[names["uncertainty"]] - pv[names["random"]]).mean(),
                     unc_div_gain=(pv[names["unc_div"]] - pv[names["random"]]).mean(), calibration_error=ece[names["random"]],
                     max_confidence=np.mean([c.max() for c in g[g.config == names["random"]].conf])))
CAL = pd.DataFrame(rows).set_index("setting"); display(Markdown("**Calibration and class weighting:**")); display(CAL.round(3))
""")
code(r"""
metrics = {"macro_f1": "macro-F1", "accuracy": "accuracy", "rare_recall": "rare-type recall", "critical_recall": "critical-type recall"}
rk = pd.DataFrame({lab: AA.per_run(R2[R2.config.isin(SEL)], m).groupby("config").aulc.mean() for m, lab in metrics.items()})
rk.index = rk.index.map(lambda c: short(c).replace("E2_", ""))
display(Markdown("**Does the metric change the winner?** (AULC per metric, rank in brackets)"))
display(rk.round(3).astype(str) + " (" + rk.rank(ascending=False).astype(int).astype(str) + ")")
succ = R1.groupby("config")[["macro_f1", "successor_f1"]].mean(); succ.index = succ.index.map(short)
ps = AA.per_run(R1, "successor_f1").pivot_table(index=["fold", "seed"], columns="config", values="aulc")
succ["successor_gain_vs_random"] = [(ps[c] - ps["E1_random"]).mean() for c in ["E1_" + s for s in succ.index]]
display(Markdown("**Successor model** (Lowell et al., 2019): a linear SVM trained on the bundles each strategy chose for logistic regression:")); display(succ.round(3))
R15d = R15[R15.config.str.startswith("E15_docunit")]
fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
plot_curves(ax[0], pd.concat([R1, R15d]), ["E1_random", "E1_uncertainty", "E1_diversity", "E15_docunit_random", "E15_docunit_uncertainty", "E15_docunit_diversity"], x="n_docs",
            colors={"E15_docunit_random": "#bbbbbb", "E15_docunit_uncertainty": "#9ec5fe", "E15_docunit_diversity": "#8fd19e"},
            labels={"E1_random": "bundle: random", "E1_uncertainty": "bundle: uncertainty", "E1_diversity": "bundle: diversity", "E15_docunit_random": "document: random",
                    "E15_docunit_uncertainty": "document: uncertainty", "E15_docunit_diversity": "document: diversity"}, band=False)
ax[0].set_title("Labelling unit: whole bundles vs single documents"); ax[0].legend(frameon=False, fontsize=7); ax[0].set_xlim(0, 300)
bias = []
pool_mix = D.document_type.value_counts(normalize=True)
for c, g in R2[R2.config.isin(SEL) & (R2.n_bundles == 24)].groupby("config"):
    m = pd.DataFrame(list(g.labelled_types)).fillna(0).sum(); m = m / m.sum()
    bias.append(dict(strategy=short(c).replace("E2_", ""), total_variation=0.5 * (m.reindex(pool_mix.index).fillna(0) - pool_mix).abs().sum()))
BI = pd.DataFrame(bias).set_index("strategy")
ax[1].barh(BI.index, BI.total_variation, color=[COL.get(s, GREY) for s in BI.index]); ax[1].set_xlabel("distance between labelled-set type mix and the pool (total variation)")
ax[1].set_title("Sampling bias of the labelled set (24 bundles)"); fig.tight_layout(); save(fig, "09_E15_unit_bias")
VD2 = AA.variance_decomposition(R2, SEL); display(Markdown("**Variance decomposition over 5 strategies:**")); display(VD2.style.format("{:.0%}"))
""")
md(ins("E15"))

# =====================================================================================================
md("## 10. Discussion: what the results mean\n\n" + ins("discussion"))
md("## 11. Recommended labelling policy for a hospital\n\n" + ins("policy"))
md("## 12. Limitations and conclusions\n\n" + ins("limitations"))
md(r"""
## References
* Arora, S., Nyberg, E., & Rosé, C. P. (2009). Estimating annotation cost for active learning in a multi-annotator environment. *NAACL HLT Workshop on Active Learning for NLP*, 18–26.
* Bloodgood, M., & Vijay-Shanker, K. (2009). A method for stopping active learning based on stabilizing predictions and the need for user-adjustable stopping. *CoNLL*, 39–47.
* Ghose, A., & Nguyen, T. (2024). On the fragility of active learners for text classification.
* Kholghi, M., Sitbon, L., Zuccon, G., & Nguyen, A. (2017). Active learning reduces annotation time for clinical concept extraction. *International Journal of Medical Informatics*, 106, 25–31.
* Lowell, D., Lipton, Z. C., & Wallace, B. C. (2019). Practical obstacles to deploying active learning. *EMNLP-IJCNLP*.
* Margatina, K., & Aletras, N. (2023). On the limitations of simulating active learning. *Findings of ACL*.
* Munro, R. (2021). *Human-in-the-Loop Machine Learning*. Manning.
* Northcutt, C., Jiang, L., & Chuang, I. (2021). Confident learning: estimating uncertainty in dataset labels. *JAIR*, 70.
* Sener, O., & Savarese, S. (2018). Active learning for convolutional neural networks: a core-set approach. *ICLR*.
* Settles, B. (2009). Active learning literature survey. University of Wisconsin–Madison, TR 1648.
* Settles, B., Craven, M., & Friedland, L. (2008). Active learning with real annotation costs. *NIPS Workshop on Cost-Sensitive Learning*.
* World Health Organization (2017). *Medication Without Harm: WHO Global Patient Safety Challenge*.
* Course material: Baez, M. (2026). VL03–VL05 Active Learning I–III, HSBI.
""")

nb = nbf.v4.new_notebook(); nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, ROOT / "active_learning" / "experiments.ipynb")
print("cells:", len(C))
