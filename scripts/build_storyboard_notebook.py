import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

# =============================================================================
md(r"""
# Clinical Document Stream Classifier — Storyboard: from the baseline to the human-in-the-loop system

**Deepti Hegde Mahabaleshwar, Goutam Ravi Dubashi** · HITL ML, WS 2026/27 · notebook 2 of the project

This notebook continues `notebooks/baseline.ipynb` (Deepti's baseline, unchanged). It tells the whole project story with code and figures, step by step, in the order we took the steps: what we thought, what we measured, what we decided and why we moved on.
**try something → measure it → find the root cause → decide whether it is solvable → fix it or route it to a human.**

| Part | Question | Answer in one line |
|---|---|---|
| 1 | What does the data look like? | 368 train+validation documents, 22 types, very unbalanced |
| 2 | How do we measure fairly? | 5-fold cross-validation by bundle; test set locked |
| 3 | Why was the baseline unsure of everything? | Logistic regression setting `C=1`; `C=10` fixes it (72.0 % → 76.9 %) |
| 4 | Is bad OCR the cause of the errors? | No: OCR 79 % → 99 % words correct, accuracy unchanged |
| 5 | Where do the errors come from? | Three look-alike families (medication, school, letters) |
| 6 | Who should the human check? | Uncertain documents (small margin), not blurry scans |
| 7 | Can we fix the school and letter families? | Yes, partly: specialist + title + "Betreff:" rules → 84.0 % |
| 8 | **Is this feature engineering overfitting?** | Per-fold check, rules learned only from training folds, learning curves |
| 9 | Active learning | Deliverable 1, in `active_learning/experiments.ipynb` |
| 10 | **Kind B: can we find identical documents without reading them?** | Text + image + layout comparison, plus confident learning (label errors) |
| 11 | The human-in-the-loop system | How much is checked by a human, and how correct the whole system is |

**How to run:** see the README (data and OCR first), then run all cells from top to bottom (about 3 minutes). All figures are also saved as SVG in `results/figures/storyboard/`.
""")

md("## 0. Setup")
code(r"""
import sys, inspect, json, re, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown, SVG
%config InlineBackend.figure_formats = ['svg']

PROJECT_DIR = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(PROJECT_DIR / "src"))
import hitl_lib as H                      # shared code: data loading, models, rules
FIG = PROJECT_DIR / "results" / "figures" / "storyboard"; FIG.mkdir(parents=True, exist_ok=True)

# one consistent look for all figures
GREY, ACCENT, LIGHT = "#9a9a9a", "#2a6fdb", "#a9c6f5"
FAM_COL = {"medication": "#e8833a", "school": "#2e9e6b", "letters": "#8a63d2", "other": "#9a9a9a"}
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold"})
def save(fig, name):
    fig.savefig(FIG / f"{name}.svg", bbox_inches="tight"); plt.show()
pd.set_option("display.precision", 3)
""")

# =============================================================================
md(r"""
## 1. The data

One row per **true document** (from `annotation.json`), with both text versions:
`text_v1` = the original OCR of notebook 1, `text` = the new text (PDF text layer for digital pages, cleaned OCR + umlaut repair for scans, Part 4).
The **15 test bundles are not loaded** in this notebook.
""")
code(r"""
t0 = time.time()
D = H.load_data()
print(f"{len(D)} documents in {D.bundle_id.nunique()} bundles, {D.document_type.nunique()} types  ({time.time()-t0:.0f}s)")
D[["bundle_id", "document_id", "document_type", "family", "fold", "n_pages", "profile"]].head()
""")
code(r"""
cnt = D.document_type.value_counts().sort_values()
fig, ax = plt.subplots(1, 3, figsize=(15, 5.2), gridspec_kw={"width_ratios": [2.2, 1, 1]})
ax[0].barh(cnt.index, cnt.values, color=[FAM_COL[H.FAMILY.get(t, "other")] for t in cnt.index])
for i, v in enumerate(cnt.values): ax[0].text(v + .5, i, str(v), va="center", fontsize=8)
ax[0].set_title("Documents per type (colour = look-alike family)"); ax[0].set_xlabel("documents")
for f, c in FAM_COL.items(): ax[0].bar(0, 0, color=c, label=f)
ax[0].legend(loc="lower right", frameon=False)
ax[1].hist(D.n_pages, bins=range(1, D.n_pages.max() + 2), color=GREY, edgecolor="white", align="left")
ax[1].set_title("Pages per document"); ax[1].set_xlabel("pages"); ax[1].set_ylabel("documents")
prof = D.profile.value_counts()
ax[2].bar(range(len(prof)), prof.values, color=GREY); ax[2].set_xticks(range(len(prof)), [p.replace("office_scan_", "scan ").replace("_", " ") for p in prof.index], rotation=15)
ax[2].set_title("Scan quality of page 1"); ax[2].set_ylabel("documents")
fig.tight_layout(); save(fig, "01_data_overview")
print("rare types (≤ 8 documents):", list(cnt[cnt <= 8].index))
""")
md(r"""
**What we see:** the types are very unbalanced (45 EEG reports vs. 2 CT head reports; 7 types have 8 documents or fewer), so we always report **macro-F1** (every type counts equally) next to accuracy. 11 of the 22 types belong to one of the three look-alike families that Part 5 identifies.
""")

# =============================================================================
md(r"""
## 2. How we measure: 5-fold cross-validation by bundle

**Problem in notebook 1:** the validation split has only 78 documents. Several types have 1–2 validation documents, so one document flips a class between 0 % and 100 %.

**What we do instead:** the 75 train + validation bundles are cut into 5 folds (`results/folds.json`). In each round a **new** model is trained on 4 folds and tested on the fifth, which it has never seen. After 5 rounds every document has exactly one honest prediction. Folds are made **by bundle** (patient), so no patient is in training and test at the same time. The 15 test bundles stay locked until the very end.

- **Accuracy** = correct predictions / all 368 documents (pooled over folds)
- **Macro-F1** = F1 per type, averaged over types; reported as the mean of the 5 per-fold values (± their spread)
""")
code(r"""
fig, ax = plt.subplots(figsize=(10, 3.2))
tab = pd.crosstab(D.fold, D.family)[list(FAM_COL)]
left = np.zeros(5)
for f in tab.columns:
    ax.barh([f"fold {k}" for k in tab.index], tab[f], left=left, color=FAM_COL[f], label=f, edgecolor="white"); left += tab[f].values
for k in range(5): ax.text(left[k] + 1, k, f"{int(left[k])} docs, {D[D.fold==k].bundle_id.nunique()} bundles", va="center", fontsize=8)
ax.invert_yaxis(); ax.set_xlabel("documents"); ax.set_xlim(0, 105)
ax.set_title("The 5 folds: each one is the test set once, the other four are training"); ax.legend(ncol=4, frameon=False, loc="lower right")
save(fig, "02_folds")
""")

# =============================================================================
md(r"""
## 3. Why was the baseline unsure of everything? (Steps 1–2 of the story)

Notebook 1 uses TF-IDF (text → numbers) + logistic regression (numbers → type + probability). `C` is the logistic-regression setting that controls how strongly it may trust what it learned: small `C` keeps all probabilities low.

**Observation:** with `C=1` the most confident prediction on any validation document was 0.40, so every review threshold ≥ 0.4 sent all documents to a human.
""")
code(r"""
runs = {}
for C_ in [1, 10]:
    runs[C_] = H.cross_validate(D, C=C_, text_col="text_v1", specialist=False)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
for a, C_ in zip(ax, [1, 10]):
    R = runs[C_]; ok = R.pred == R.document_type
    a.hist([R.conf[ok], R.conf[~ok]], bins=np.linspace(0, 1, 26), stacked=True, color=[ACCENT, "#d9534f"], label=["correct", "wrong"], edgecolor="white")
    a.axvline(.5, color="k", ls="--", lw=1); a.text(.51, a.get_ylim()[1]*.9 if C_==10 else 5, "review threshold 0.5", fontsize=8)
    s = H.scores(R.document_type, R.pred, R.fold)
    a.set_title(f"C = {C_}: accuracy {s['accuracy']:.1%}, highest confidence {R.conf.max():.2f}"); a.set_xlabel("model confidence (top probability)")
ax[0].set_ylabel("documents"); ax[1].legend(frameon=False)
fig.tight_layout(); save(fig, "03_confidence_C1_vs_C10")
""")
md("We did not just pick 10: we tried a range. Too small = too shy; too large = memorises the training documents.")
code(r"""
sweep = []
for C_ in [0.3, 1, 3, 10, 30, 100]:
    R = H.cross_validate(D, C=C_, text_col="text_v1", specialist=False); s = H.scores(R.document_type, R.pred, R.fold)
    sweep.append(dict(C=C_, accuracy=s["accuracy"], macro_f1=s["macro_f1"], f1_sd=np.std(s["f1_per_fold"])))
sweep = pd.DataFrame(sweep)
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.plot(sweep.C, sweep.accuracy, "o-", color=GREY, label="accuracy")
ax.errorbar(sweep.C, sweep.macro_f1, yerr=sweep.f1_sd, fmt="o-", color=ACCENT, capsize=3, label="macro-F1 (± spread over folds)")
ax.set_xscale("log"); ax.set_xlabel("C (log scale)"); ax.set_title("Choosing C: best at C = 10, worse again at 30–100"); ax.legend(frameon=False)
save(fig, "03_C_sweep"); sweep
""")

# =============================================================================
md(r"""
## 4. Is bad OCR the cause of the errors? (Step 3)

**Hypothesis:** on 200 dpi scans 22 % of words were unknown, so the model reads rubbish.

**Experiment:** real scans have no ground-truth text, so we made **fake scans with known text**: clean digital pages degraded to the measured noise, tilt, grey level and JPEG quality of the real 200 dpi scans (code in `src/ocr_experiment/`, results in `results/ocr_experiment_fake200.csv`), then tested each clean-up step against the known text.
""")
code(r"""
ocr = pd.read_csv(PROJECT_DIR / "results" / "ocr_experiment_fake200.csv").sort_values("word_recall")
fig, ax = plt.subplots(figsize=(10, 5))
y = np.arange(len(ocr))
ax.barh(y - .2, ocr.word_recall, .4, color=[ACCENT if v.startswith("C2 + umlaut") else GREY for v in ocr.variant], label="words read correctly")
ax.barh(y + .2, ocr.umlaut_recall, .4, color=LIGHT, label="words with ä/ö/ü/ß read correctly")
ax.set_yticks(y, ocr.variant); ax.set_xlim(0, 1.05); ax.legend(frameon=False, loc="lower right")
for i, v in enumerate(ocr.word_recall): ax.text(v + .005, i - .2, f"{v:.0%}", va="center", fontsize=7)
ax.set_title("OCR on 40 fake 200 dpi pages: noise-dot removal and the 'best' models each add ~15 points;\numlaut repair fixes the ä/ö/ü/ß words")
save(fig, "04_ocr_variants")
""")
md("What the noise dots look like, and what `despeckle` (from `src/run_ocr_v2.py`) removes — small dark blobs that are far from text; i-dots and umlaut dots near letters are kept:")
code(r"""
import pymupdf as fitz, cv2
from run_ocr_v2 import despeckle, render_page
print(inspect.getsource(despeckle))
r = D[D.profile == "office_scan_medium_200dpi"].iloc[0]
ann = json.loads((H.DATASET / "bundles" / r.bundle_id / "annotation.json").read_text())
idx = {p["page_id"]: p["index"] for p in ann["pages"]}
page = fitz.open(H.DATASET / "bundles" / r.bundle_id / ann["source"]["file"])[idx[r.pages[0]]]
img = render_page(page, 300); clean = cv2.medianBlur(despeckle(img), 3)
y0, x0 = int(img.shape[0] * .33), int(img.shape[1] * .08); crop = (slice(y0, y0 + 420), slice(x0, x0 + 1100))
fig, ax = plt.subplots(2, 1, figsize=(11, 6.5))
for a, im, t in zip(ax, [img, clean], ["scanned page as rendered (zoomed)", "after despeckle + 3x3 median filter"]):
    a.imshow(im[crop], cmap="gray", vmin=0, vmax=255); a.set_title(t); a.axis("off")
fig.tight_layout(); save(fig, "04_despeckle_before_after")
""")
md("**The decisive check:** does the classifier get better with the clean text?")
code(r"""
rows = []
for name, col in [("original OCR (v1)", "text_v1"), ("new text (v2)", "text")]:
    R = H.cross_validate(D, C=10, text_col=col, specialist=False); s = H.scores(R.document_type, R.pred, R.fold)
    by = R.assign(ok=R.pred == R.document_type).groupby("profile").ok.mean()
    rows.append({"text": name, "accuracy": s["accuracy"], "macro_f1": s["macro_f1"], **{f"acc {k}": v for k, v in by.items()}})
pd.DataFrame(rows).set_index("text")
""")
md(r"""
**Result: hypothesis rejected.** Words read correctly went from 79 % to 99 %, but accuracy stays at 76.9 %, and accuracy is about the same on clean, 300 dpi and 200 dpi documents. TF-IDF only needs a few strong, repeated keywords; a junk word appears once and is ignored. We keep the new text anyway (cleaner text for the reviewer and for any later model) and **look for the real cause.**
""")

# =============================================================================
md(r"""
## 5. Where do the errors come from? (Step 4: error analysis)

Instead of reading 368 documents, we let the numbers point to where the errors are.
""")
code(r"""
base = H.cross_validate(D, C=10, specialist=False)
types = list(pd.Series(H.FAMILY).index) + sorted(set(D.document_type) - set(H.FAMILY))
cm = pd.crosstab(base.document_type, base.pred).reindex(index=types, columns=types, fill_value=0)
cmn = cm.div(cm.sum(axis=1), axis=0)
fig, ax = plt.subplots(figsize=(10, 8.5))
im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(types)), types, rotation=90, fontsize=7); ax.set_yticks(range(len(types)), types, fontsize=7)
for i in range(len(types)):
    for j in range(len(types)):
        if cm.iat[i, j]: ax.text(j, i, cm.iat[i, j], ha="center", va="center", fontsize=6, color="white" if cmn.iat[i, j] > .5 else "black")
for a, b in [(0, 4), (4, 8), (8, 11)]:
    ax.add_patch(plt.Rectangle((a - .5, a - .5), b - a, b - a, fill=False, ec="#d9534f", lw=1.5))
ax.set_xlabel("predicted type"); ax.set_ylabel("true type"); plt.colorbar(im, fraction=.03, label="share of the true type")
ax.set_title("Confusion matrix (C=10, new text): almost all errors are inside the 3 red boxes\n(medication · school · letters)")
save(fig, "05_confusion_matrix")
""")
code(r"""
fam = lambda t: t.map(lambda x: H.FAMILY.get(x, x))          # types outside the 3 families are their own family
b = base.assign(ok=base.pred == base.document_type, fam_ok=fam(base.pred) == fam(base.document_type))
err = b[~b.ok].family.value_counts().reindex(list(FAM_COL)).fillna(0)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
ax[0].bar(["exact type", "family"], [b.ok.mean(), b.fam_ok.mean()], color=[GREY, ACCENT])
for i, v in enumerate([b.ok.mean(), b.fam_ok.mean()]): ax[0].text(i, v + .01, f"{v:.0%}", ha="center")
ax[0].set_ylim(0, 1.1); ax[0].set_title("The model knows the family, not the exact type")
ax[1].bar(err.index, err.values, color=[FAM_COL[f] for f in err.index])
share = err / err.sum()
for i, (v, s) in enumerate(zip(err.values, share.values)): ax[1].text(i, v + .5, f"{int(v)} ({s:.0%})", ha="center")
ax[1].set_title(f"Where the {int(err.sum())} errors are (by true family)"); ax[1].set_ylabel("wrong documents")
fig.tight_layout(); save(fig, "05_errors_by_family")
""")
md(r"""
**Root cause:** the errors are not spread over the data; they sit in three **look-alike families**. Reading those documents showed two kinds:

- **Kind A** — same body text, but something on the page *can* separate the types (a title, the "Betreff:" subject line). → solvable, Part 7.
- **Kind B** — the pages are identical, only the date or the doctor's name differ, yet the labels differ. → not solvable from the page, goes to a human (Part 10 shows how to find them automatically).
""")

# =============================================================================
md(r"""
## 6. Who should the human check? (Step 5)

Idea from notebook 1: send unreadable scans (low OCR confidence) to a human. Alternative: send documents where the model is **uncertain** — small **margin** between its top-two answers. For every share of documents handled automatically, how many errors remain in that automatic part?
""")
code(r"""
v1 = H._read_jsonl_dir(PROJECT_DIR / "data" / "ocr" / "bundles").set_index(["bundle_id", "page_id"]).ocr_confidence
b["ocr_conf"] = [np.mean([v1[(bb, p)] for p in ps]) for bb, ps in zip(D.bundle_id, D.pages)]
def automation_curve(score):            # higher score = safer to automate
    o = b.assign(s=score).sort_values("s", ascending=False); n = np.arange(1, len(o) + 1)
    return n / len(o), 1 - o.ok.cumsum().values / n
fig, ax = plt.subplots(figsize=(8, 4))
for name, sc, c in [("readability (OCR confidence)", b.ocr_conf, GREY), ("model confidence", b.conf, LIGHT), ("model margin (top-1 − top-2)", b.margin, ACCENT)]:
    x, y = automation_curve(sc); ax.plot(x, y, color=c, lw=2, label=name)
ax.axhline(1 - b.ok.mean(), color="k", ls=":", lw=1); ax.text(.02, 1 - b.ok.mean() + .005, "error if everything is automatic", fontsize=8)
ax.set_xlabel("share of documents processed automatically"); ax.set_ylabel("error rate in the automatic part")
ax.set_title("Readable documents are wrong just as often; the margin finds the risky ones"); ax.legend(frameon=False)
save(fig, "06_review_trigger")
""")

# =============================================================================
md(r"""
## 7. Solving Kind A step by step (Steps 6, 9, 10)

1. **School specialist** — a second model only for the 4 school types, which also reads the short lines at the top of page 1 with their position (`header` column, e.g. `LINE_training_note_C`).
2. **Title rule** — if page 1 says "Training note", "Schul- und Betreuungsplan", ... that decides.
3. **Subject-line rules** — the letters state their type in "Betreff: …" (e.g. "Betreff: Verlaufsbericht").

The rules (all in `src/hitl_lib.py`):
""")
code(r"""
pd.DataFrame([{"rule": "title", "type": t, "regex": rx} for t, rx in H.TITLE_RULES.items()] +
             [{"rule": "subject line", "type": t, "regex": rx} for t, rx in H.SUBJECT_RULES.items()])
""")
code(r"""
R_ALL = {**H.TITLE_RULES, **H.SUBJECT_RULES}
STAGES = [("baseline (C=1, OCR v1)", dict(C=1, text_col="text_v1", specialist=False)),
          ("C = 10", dict(C=10, text_col="text_v1", specialist=False)),
          ("+ new OCR text", dict(C=10, specialist=False)),
          ("+ school specialist", dict(C=10)),
          ("+ title rules", dict(C=10, rules=H.TITLE_RULES)),
          ("+ subject-line rules", dict(C=10, rules=R_ALL))]
stage_runs, stage_tab = {}, []
for name, kw in STAGES:
    R = H.cross_validate(D, **kw); s = H.scores(R.document_type, R.pred, R.fold); stage_runs[name] = R
    stage_tab.append(dict(stage=name, accuracy=s["accuracy"], macro_f1=s["macro_f1"], f1_sd=np.std(s["f1_per_fold"]), acc_per_fold=s["acc_per_fold"]))
stage_tab = pd.DataFrame(stage_tab)
stage_tab[["stage", "accuracy", "macro_f1", "f1_sd"]]
""")
code(r"""
fig, ax = plt.subplots(figsize=(11, 4.2))
x = np.arange(len(stage_tab))
ax.bar(x, stage_tab.accuracy, color=[GREY] * (len(x) - 1) + [ACCENT], width=.6)
for i, r in stage_tab.iterrows():
    ax.scatter([i] * 5 + np.linspace(-.18, .18, 5), r.acc_per_fold, color="k", s=10, zorder=3)
    ax.text(i, .565, f"{r.accuracy:.1%}\nF1 {r.macro_f1:.3f}", ha="center", fontsize=8, color="white", fontweight="bold")
ax.set_xticks(x, stage_tab.stage, rotation=12); ax.set_ylim(.55, 1.0); ax.set_ylabel("accuracy")
ax.set_title("From 72 % to 84 % (bars = all 368 documents, dots = the 5 folds)")
save(fig, "07_accuracy_by_stage")
""")
code(r"""
spec = stage_runs["+ school specialist"]; sch = spec[spec.document_type.isin(H.SCHOOL)].assign(ok=lambda d: d.pred == d.document_type, titled=lambda d: d.title_type.notna())
g = sch.groupby("titled").ok.agg(["mean", "size"])
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.bar(["no title", "has a title"], g["mean"].values, color=[GREY, ACCENT])
for i, (m, n) in enumerate(g.values): ax.text(i, m + .02, f"{m:.0%}  (n={int(n)})", ha="center")
ax.set_ylim(0, 1.15); ax.set_title("School documents with the specialist (before the title rule)"); ax.set_ylabel("correct")
tr_ = stage_runs["+ title rules"]; t_ok = tr_[tr_.document_type.isin(H.SCHOOL) & tr_.title_type.notna()].eval("pred == document_type")
print(f"with the title rule: {t_ok.sum()} of {len(t_ok)} titled school documents correct; untitled ones stay at {g.loc[False, 'mean']:.0%}")
save(fig, "07_school_title")
""")
md(r"""
**Result:** 84.0 % accuracy, macro-F1 0.771. Every modelling step (specialist, title rules, subject-line rules) improved or kept the accuracy in **all 5 folds**; only the switch to the new OCR text moved folds up and down (net zero), as Part 4 showed. Untitled school documents stay at about a coin flip: there is nothing on the page that separates a training note from a school letter, so they go to a human (Part 11).
""")

# =============================================================================
md(r"""
## 8. Is the feature engineering overfitting? (professor's question)

The concern: the data is synthetic, and we added features **one by one after looking at errors**. Each addition could fit the generator's templates (or our particular data) rather than something that generalises. Three checks:

**8.1 Did every fold improve, or only the average?** (dots in the figure above, and the tables below.) An overfitted change typically helps the folds it was tuned on and hurts others.
""")
code(r"""
pf = pd.DataFrame(np.vstack(stage_tab.acc_per_fold), index=stage_tab.stage, columns=[f"fold {k}" for k in range(5)])
display(pf.style.format("{:.1%}").background_gradient(cmap="Blues", axis=None))
steps = pd.DataFrame(np.diff(pf.values, axis=0), index=pf.index[1:], columns=pf.columns)
print("change per fold at each step (percentage points):"); display((100 * steps).round(1))
print("folds that got worse at a MODELLING step (specialist / rules):", int((steps.iloc[2:] < -1e-9).values.sum()), "of", 5 * 3)
""")
md("**8.2 Are the hand-written rules precise in every fold?** A rule that is right on the documents we read but wrong elsewhere would show up here.")
code(r"""
rule_rows = []
for typ, rx in R_ALL.items():
    hit = D.text.str.contains(rx, regex=True)
    for k in range(5):
        h = hit & (D.fold == k)
        rule_rows.append(dict(rule=typ, fold=k, fired=int(h.sum()), correct=int((D.document_type[h] == typ).sum())))
rr = pd.DataFrame(rule_rows)
piv = rr.pivot_table(index="rule", columns="fold", values="fired", aggfunc="sum")
piv["precision (all folds)"] = rr.groupby("rule").correct.sum() / rr.groupby("rule").fired.sum()
piv
""")
md(r"""
Every rule is 100 % correct in every fold — but this is still optimistic: **we chose these rules after reading the training and validation documents**, so they are not a fair held-out test.

**8.3 The strongest check: let the computer find the rules using only the training folds.**
In each round, rules are *mined automatically* from the 4 training folds — every header line of page 1 and every "Betreff: …" phrase that appears in ≥ 3 training documents and always belongs to the same type — and applied to the held-out fold that was not used to find them. If our hand rules were overfitted to our reading, the mined rules would do much worse.
""")
code(r"""
print(inspect.getsource(H.mine_rules))
mined_parts, mined_rules = [], {}
for k in range(5):
    tr, te = D[D.fold != k], D[D.fold == k]
    out, _, _ = H.fit_predict_system(tr, te)
    rules = H.mine_rules(tr, min_support=3); mined_rules[k] = rules
    m = H.apply_mined_rules(te, rules)
    out["pred"] = np.where(m.notna(), m, out.pred); out["fired"] = m.notna(); mined_parts.append(out)
mined = D[["document_type", "fold", "title_type"]].join(pd.concat(mined_parts))
cmp = pd.DataFrame([
    {"system": "specialist, no rules", **{k: v for k, v in H.scores(stage_runs['+ school specialist'].document_type, stage_runs['+ school specialist'].pred, D.fold).items() if k in ('accuracy', 'macro_f1')}},
    {"system": "+ rules MINED from training folds only (honest)", **{k: v for k, v in H.scores(mined.document_type, mined.pred, mined.fold).items() if k in ('accuracy', 'macro_f1')}},
    {"system": "+ hand-written rules (found by reading all data)", **{k: v for k, v in H.scores(stage_runs['+ subject-line rules'].document_type, stage_runs['+ subject-line rules'].pred, D.fold).items() if k in ('accuracy', 'macro_f1')}}]).set_index("system")
f = mined[mined.fired]
print(f"mined rules per fold: {[len(r) for r in mined_rules.values()]}, fired on {len(f)} held-out documents, precision {(f.pred == f.document_type).mean():.1%}")
cmp
""")
code(r"""
allr = H.mine_rules(D, 3)
tab = pd.DataFrame(sorted(allr.items(), key=lambda kv: kv[1]), columns=["phrase found by the computer", "→ type"])
tab["looks like"] = ["generator artefact (name / ambiguous word)" if re.fullmatch(r"dr \w+ \w+|lang|diagnosen|gruppe .*|kinderneurologisches .*|empfänger .*", p) else "real clue (title / subject / heading)" for p in tab.iloc[:, 0]]
tab
""")
md(r"""
**What the overfitting check tells us**

- Rules learned **only from training folds** reach about **82.3 %** (vs 80.2 % without rules and 84.0 % with our hand rules). So roughly **two thirds of the rule gain is real and learnable from labels**; the last ~1.5 points come from our reading of the data and are probably **optimistic**. Our honest estimate for new data is therefore ~82–83 %, and the locked test set will give the final number.
- The computer re-discovers our clues on its own ("betreff verlaufsbericht", "mdt summary", "konsilanlass", "training note", "schul- und betreuungsplan").
- It also finds **spurious rules** such as "dr jan schmitt → eeg report" or "lang → school letter": in synthetic data the same invented doctor or word repeats with one type. This is exactly the overfitting risk the professor described. Our hand rules avoid it because a human only kept clues that *mean* something (titles, subject lines), but on real data such shortcuts must be checked the same way.

**8.4 Learning curves: does the gap between training and test close with more data?**
""")
code(r"""
lc = []
bundles = {k: sorted(D[D.fold != k].bundle_id.unique()) for k in range(5)}
for frac in [.15, .3, .5, .75, 1.0]:
    for seed in range(3):
        for k in range(5):
            rng = np.random.default_rng(seed + 10 * k)
            sub = rng.choice(bundles[k], max(3, int(frac * len(bundles[k]))), replace=False)
            tr, te = D[D.bundle_id.isin(sub)], D[D.fold == k]
            for name, kw in [("plain TF-IDF + LR", dict(specialist=False)), ("engineered (specialist + rules)", dict(rules=R_ALL))]:
                o_te, _, _ = H.fit_predict_system(tr, te, **kw); o_tr, _, _ = H.fit_predict_system(tr, tr, **kw)
                lc.append(dict(model=name, n_bundles=len(sub), frac=frac, test=(o_te.pred == te.document_type).mean(), train=(o_tr.pred == tr.document_type).mean()))
lc = pd.DataFrame(lc).groupby(["model", "frac"]).agg(n=("n_bundles", "mean"), test=("test", "mean"), test_sd=("test", "std"), train=("train", "mean")).reset_index()
fig, ax = plt.subplots(figsize=(8, 4))
for name, c in [("plain TF-IDF + LR", GREY), ("engineered (specialist + rules)", ACCENT)]:
    g = lc[lc.model == name]
    ax.plot(g.n, g.train, "--", color=c, lw=1.2, label=f"{name}: training accuracy")
    ax.plot(g.n, g.test, "o-", color=c, lw=2, label=f"{name}: held-out accuracy"); ax.fill_between(g.n, g.test - g.test_sd, g.test + g.test_sd, color=c, alpha=.15)
ax.set_xlabel("labelled training bundles"); ax.set_ylabel("accuracy"); ax.set_ylim(.3, 1.02); ax.legend(frameon=False, fontsize=8, loc="lower right")
ax.set_title("Learning curves: engineered model is better at every size and has the smaller train–test gap")
save(fig, "08_learning_curves"); lc.round(3)
""")
md(r"""
Both models fit their training documents to 95–98 % (normal for TF-IDF + LR with 20 000 features and a few hundred documents), so the train–test gap is large for both — about 19 points for the plain model and 14 for the engineered one at 60 bundles. The engineered model has the **smaller** gap and is better at **every** data size, including 9 bundles, so its advantage does not only appear with the data we read. The plain curve is still rising at 60 bundles; the engineered curve is flattening (83.3 % → 83.8 % from 45 to 60 bundles), i.e. the remaining errors are no longer a data-size problem — they are the Kind B look-alikes.
""")

# =============================================================================
md(r"""
## 9. Active learning

Active learning is Deliverable 1 and has its own notebook: **`active_learning/experiments.ipynb`**. It uses three findings from this storyboard: the `C = 10` fix (Part 3, uncertainty only works with honest probabilities), the look-alike families and Kind B label conflicts (Parts 5 and 10, where uncertainty can waste budget), and the difference between hand rules and fair rules (Part 8, the feature-engineering bias check).
""")
md(r"""
## 10. Kind B: finding identical documents without reading them

**Update (Nov 2026):** Dr. Baez confirmed that the Kind B pairs are a mistake of the synthetic data generator. They stay in the data on purpose: in a real hospital the same situation appears when two annotators label the same document differently. Detecting them automatically is therefore a label-quality tool, not only a fix for this dataset.

**Professor's point:** cosine similarity of the text tells us two documents use the same words, but not whether they *look* the same (a small change in layout is invisible to it), and it does not say which group the problem comes from — we still had to open the documents.

**What we add:** every pair of documents of the same patient (862 pairs) is compared in three independent ways, so text and look are separated:

| Signal | How | Catches |
|---|---|---|
| text | share of words in common (order-free, so OCR reading order does not matter) | same content |
| image | page 1 as a picture: perceptual hash (pHash, 256 bit) and SSIM | same appearance |
| layout | word boxes of page 1 drawn into a 24 × 34 grid, compared with IoU | same arrangement, independent of the words |
""")
code(r"""
import kindB_detection as KB
print(inspect.getsource(KB.layout_grid))
feats = KB.page_features(D); pairs = KB.pair_table(D, feats)
same_text, same_look = pairs.text_sim >= .9, pairs.layout_iou >= .8
pairs["kind"] = np.select([same_text & same_look, same_text & ~same_look, ~same_text & same_look], ["same text + same look", "same text, different look", "different text, same look"], "different")
pairs["family"] = np.where(pairs.family_a == pairs.family_b, pairs.family_a, "mixed")
pd.crosstab(pairs.kind, pairs.same_label.map({True: "same label", False: "DIFFERENT label"}))
""")
code(r"""
fig, ax = plt.subplots(1, 2, figsize=(14, 5.4))
d = pairs[~pairs.same_label]; s = pairs[pairs.same_label]
for fam, c in list(FAM_COL.items()) + [("mixed", "#cccccc")]:
    g = d[d.family == fam]
    ax[0].scatter(g.text_sim, g.layout_iou, s=14 if fam in ("mixed", "other") else 26, color=c, alpha=.8, label=f"different label, {fam}")
ax[0].scatter(s.text_sim, s.layout_iou, s=40, facecolor="none", edgecolor="k", lw=.8, label="same label (true duplicates)")
ax[0].axvline(.9, color="k", ls=":", lw=1); ax[0].axhline(.8, color="k", ls=":", lw=1)
ax[0].annotate("Kind B:\nsame text + same look,\ndifferent label", xy=(.93, .93), xytext=(.55, .93), fontsize=8, va="center", color="#b23c17", arrowprops=dict(arrowstyle="->", color="#b23c17"))
ax[0].annotate("Kind A-like:\nsame text,\ndifferent look", xy=(.93, .2), xytext=(.62, .05), fontsize=8, color="#5b3fa0", arrowprops=dict(arrowstyle="->", color="#5b3fa0"))
ax[0].set_xlabel("text similarity (share of words in common)"); ax[0].set_ylabel("layout similarity (IoU of word-box grid)")
ax[0].set_title("All 862 same-patient pairs: text and look separate the two kinds"); ax[0].legend(fontsize=7, frameon=False, loc="center left")
ax[1].scatter(pairs.layout_iou, pairs.image_sim, s=8, color=GREY, alpha=.5, label="all pairs")
kb = pairs[(pairs.kind == "same text + same look") & ~pairs.same_label]
ax[1].scatter(kb.layout_iou, kb.image_sim, s=40, color="#d9534f", label="Kind B pairs")
ax[1].set_xlabel("layout similarity (word boxes)"); ax[1].set_ylabel("image similarity (pHash)"); ax[1].legend(frameon=False)
ax[1].set_title("Image and layout signals agree; pHash is robust to scan noise")
fig.tight_layout(); save(fig, "10_kindB_text_vs_layout")
""")
code(r"""
kb_tab = (pairs[~pairs.same_label].groupby(["kind", "family"]).size().unstack(fill_value=0))
display(kb_tab)
show = kb.sort_values("text_sim", ascending=False)[["bundle_id", "type_a", "type_b", "text_sim", "layout_iou", "image_sim", "ssim"]]
show
""")
md(r"""
Reading the plot:

- **Top right (Kind B)** — same words *and* same layout, different label: **17 of the 20 pairs are medication documents** (2 letter pairs, 1 school pair). Nothing on the page can separate them.
- **Bottom right (same text, different look)** — the **letters** (follow-up letter vs outpatient note vs MDT summary): same words, but the page is arranged differently (letter head, "Empfänger", "Betreff:" block). That is why layout/subject-line clues could fix them (Kind A).
- The three signals answer the professor's two questions *without opening a document*: **which group** the problem comes from (colour), and **whether a small layout change exists** (y-axis), which text cosine cannot see.

### 10.1 Confident learning: which labels look wrong?

The professor noted that in real projects the same symptom comes from **annotators making mistakes**. The standard tool for that is *confident learning* (Northcutt, Jiang & Chuang 2021, the method behind `cleanlab`): using honest out-of-fold probabilities, a document is flagged when the model is more confident about another type than it usually is about documents that really have that type. It needs no pairs at all — every document is checked on its own.
""")
code(r"""
print(inspect.getsource(KB.confident_learning))
classes = np.array(sorted(D.document_type.unique())); PR = np.zeros((len(D), len(classes)))
for k in range(5):
    tr, te = D[D.fold != k], D[D.fold == k]; m = H.TfidfLR(C=10).fit(tr); pr = m.predict_proba(te)
    rows_k = np.where(D.fold == k)[0]
    for j, c in enumerate(m.classes_): PR[rows_k, np.where(classes == c)[0][0]] = pr[:, j]
D["cl_suggested"], D["self_conf"] = KB.confident_learning(D.document_type.values, PR, classes)
flag = D[D.cl_suggested.notna()]
in_kb = set(zip(kb.bundle_id, kb.doc_a)) | set(zip(kb.bundle_id, kb.doc_b))
flag = flag.assign(in_kindB_pair=[(b_, d_) in in_kb for b_, d_ in zip(flag.bundle_id, flag.document_id)])
print(f"{len(flag)} of {len(D)} documents flagged as suspicious labels; {flag.in_kindB_pair.sum()} of them belong to a Kind B pair")
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
fc = flag.family.value_counts().reindex(list(FAM_COL)).fillna(0); base_share = D.family.value_counts(normalize=True).reindex(list(FAM_COL))
ax[0].bar(fc.index, fc.values, color=[FAM_COL[f] for f in fc.index])
for i, (v, bs) in enumerate(zip(fc.values, base_share.values)): ax[0].text(i, v + .5, f"{int(v)}\n({bs:.0%} of data)", ha="center", fontsize=8)
ax[0].set_ylim(0, fc.max() * 1.25); ax[0].set_title("Flagged documents by family"); ax[0].set_ylabel("documents")
top = flag.groupby(["document_type", "cl_suggested"]).size().sort_values(ascending=True).tail(10)
ax[1].barh([f"{a}  →  {b_}" for a, b_ in top.index], top.values, color=[FAM_COL[H.FAMILY.get(a, 'other')] for a, _ in top.index])
ax[1].set_title("Most frequent 'label → suggested label' pairs"); ax[1].tick_params(axis="y", labelsize=7)
fig.tight_layout(); save(fig, "10_confident_learning")
""")
md(r"""
**What this gives us for Kind B (and for annotator errors in general):**

1. Two automatic detectors that need no reading: **pair-based** (text + image + layout) and **label-based** (confident learning). Both point to the same groups: medication (Kind B) and school (Kind A without a title).
2. A **practical way to cope**, used in label-noise work:
   - *review queue*: send flagged documents and Kind B pairs to an expert to confirm or merge the label (the human-in-the-loop step);
   - *merge or soften the label*: if experts confirm that plan and reconciliation cannot be told apart, train on the family label ("medication document") and let the human choose the exact type;
   - *down-weight or exclude* confirmed label conflicts during training so the model does not learn contradictions.
3. What we **cannot** do: decide from the page which of two identical documents is the "right" type — that information is not in the data, only in the generator (or, in real life, in the annotator's head).
""")

# =============================================================================
md(r"""
## 11. The human-in-the-loop system

Routing: a document goes to the human if the system predicts a **medication-family** type, or a **school-family** type **without a title**. Everything else is processed automatically. (Human accuracy is still assumed to be 100 % — to be measured with our own blind annotation, notebook 1 section 15.)
""")
code(r"""
def system_table(pred_frame, label):
    o = pred_frame.assign(ok=pred_frame.pred == pred_frame.document_type, pfam=pred_frame.pred.map(H.FAMILY).fillna("other"))
    school_untitled = (o.pfam == "school") & o.title_type.isna()
    med = o.pfam == "medication"
    rows = []
    for name, to_human in [("model + rules only", np.zeros(len(o), bool)), ("untitled school → human", school_untitled.values), ("+ medication family → human", (school_untitled | med).values)]:
        rows.append({"rules": label, "setup": name, "reviewed": to_human.mean(), "automatic part correct": o.ok[~to_human].mean(), "whole system correct*": (o.ok | to_human).mean()})
    return rows
sys_tab = pd.DataFrame(system_table(stage_runs["+ subject-line rules"], "hand-written") + system_table(mined, "mined from training folds (honest)"))
display(sys_tab.style.format({c: "{:.1%}" for c in ["reviewed", "automatic part correct", "whole system correct*"]}))
fig, ax = plt.subplots(figsize=(8, 3.8))
for lab_, c in [("hand-written", ACCENT), ("mined from training folds (honest)", GREY)]:
    g = sys_tab[sys_tab.rules == lab_]; ax.plot(g.reviewed, g["whole system correct*"], "o-", color=c, lw=2, label=lab_)
    for _, r in g.iterrows(): ax.annotate(f"{r['whole system correct*']:.1%}", (r.reviewed, r["whole system correct*"]), textcoords="offset points", xytext=(5, -12), fontsize=8)
ax.set_xlabel("share of documents checked by a human"); ax.set_ylabel("whole system correct*"); ax.legend(frameon=False)
ax.set_title("More human checks on the look-alike families → higher system accuracy"); save(fig, "11_hitl_system")
""")

# =============================================================================
md(r"""
## 12. Summary and next steps

| Question | Finding | Evidence |
|---|---|---|
| Why was the baseline unsure? | `C=1` squashed probabilities; `C=10` is best | Part 3: 72.0 % → 76.9 % |
| Was OCR the cause? | No — OCR fixed (79 → 99 % words), accuracy unchanged | Part 4 |
| Where are the errors? | 3 look-alike families; family right 97 %, exact type 77 % | Part 5 |
| Who should review? | uncertain (small margin) documents, not blurry scans | Part 6 |
| Can Kind A be fixed? | yes, partly: specialist + title + subject-line rules → 84.0 % | Part 7 |
| Is it overfitting? | every fold improves; rules learned only from training folds give ~82.3 %, so ~2/3 of the rule gain is real, ~1.5 points optimistic; spurious rules ("dr jan schmitt") show the risk | Part 8 |
| Active learning | see Deliverable 1, `active_learning/experiments.ipynb` | Part 9 |
| Can Kind B be found automatically? | yes: text + layout + image separate Kind B (medication: same text and look) from Kind A (letters: same text, different look); confident learning flags the same families | Part 10 |
| Whole system | 84.0 % automatic; 91.8 % (17 % reviewed) / 98.6 % (33 % reviewed) with a human; honest-rules version slightly lower | Part 11 |

**Next steps**
1. Blind double annotation of the flagged Kind B / untitled school documents → Cohen's kappa (is the human really better than the model there?).
2. Ask Dr. Baez whether plan vs reconciliation is decidable at all; if not, train on the family label and let the human pick the type.
3. Active learning: Deliverable 1 (`active_learning/experiments.ipynb`).
4. One final run on the 15 locked test bundles (with both hand rules and mined rules) — the honest final number.
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
from pathlib import Path
nbf.write(nb, str(Path(__file__).resolve().parents[1] / "notebooks" / "storyboard.ipynb"))
print("cells:", len(C))
