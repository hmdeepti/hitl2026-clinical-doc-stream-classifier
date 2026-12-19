# Clinical Document Stream Classifier — HITL ML 2026

**Human-in-the-Loop Machine Learning, Hochschule Bielefeld, WS 2026/27**

**Team:** Deepti Hegde Mahabaleshwar · Goutam Ravi Dubashi

A hospital receives scanned and digital PDF bundles: one bundle per patient, many clinical documents back to back, in German and English. The system (1) splits a bundle into its documents, (2) assigns each document one of 22 types, and (3) sends to a human what the model cannot decide reliably. The project studies where human effort is worth most: in labelling (active learning), in reviewing (triage), and in resolving label conflicts.

## Deliverable 2: Human annotation and quality evaluation

| What | Where |
|---|---|
| **Annotation specification** (goal, unit, labels, decision rules, exceptions, examples) | [`annotation/annotation_specification.md`](annotation/annotation_specification.md), with the [Annotation Design Canvas](annotation/annotation_design_canvas.pdf) |
| **Annotation guide** given to the annotators | [`annotation/annotation_guidelines.pdf`](annotation/annotation_guidelines.pdf) |
| **Quality evaluation notebook** (committed with outputs) | [`annotation/quality_evaluation.ipynb`](annotation/quality_evaluation.ipynb) |
| **Label Studio projects** | Pilot: https://labelstudio.marcosbaez.com/projects/32/ and main round: https://labelstudio.marcosbaez.com/projects/34/ |
| Label Studio interface and instructions | [`annotation/label_studio/`](annotation/label_studio/) (`labeling_config_assisted.xml` is the main round, `instructions.html` the instructions) |
| **Collected annotations** (exported from Label Studio) | [`annotation/results/main_answers.csv`](annotation/results/main_answers.csv) (25 documents x 3 annotators) and [`annotation/results/pilot_v2_answers.csv`](annotation/results/pilot_v2_answers.csv) (5 documents x 5 annotators) |
| Annotation sample and reference labels | [`annotation/sample/`](annotation/sample/) |
| Pilot and what we changed for the main round | [`annotation/pilot_to_main_changes.md`](annotation/pilot_to_main_changes.md), [`annotation/analysis_plan.md`](annotation/analysis_plan.md) |
| Optional part: model-assisted annotation | [`annotation/model_assisted_annotation.md`](annotation/model_assisted_annotation.md) and section 8 of the notebook |

Key results of the main round: family right in 75 of 75 answers; titled documents 48 of 51 right; Fleiss kappa 0.87 on the type (pilot 0.29); all 47 "Sure" answers right; majority vote labels 16 of 25 documents, all correctly, and sends the 9 untitled or unclear ones to an expert. The notebook is rebuilt with `python scripts/build_quality_notebook.py` and run with `jupyter nbconvert --to notebook --execute --inplace annotation/quality_evaluation.ipynb`.

## For the reviewer: where to look (Deliverable 1)

There are **two notebooks to read**. Both are committed **with all outputs**, so nothing has to be run.

```text
hitl2026-clinical-doc-stream-classifier/
├── README.md                          ← this file
├── active_learning/
│   ├── experiments.ipynb              ← (1) MAIN NOTEBOOK — Deliverable 1: Active Learning
│   └── results/                       result tables (*.csv) and all figures (figures/*.svg)
└── notebooks/
    ├── storyboard.ipynb               ← (2) PROJECT STORYBOARD — how we got here and why
    └── baseline.ipynb                 the original baseline notebook (for reference only)
```

### (1) Main notebook — Deliverable 1: [`active_learning/experiments.ipynb`](active_learning/experiments.ipynb)

All Active Learning experiments, results and conclusions are in this one notebook. What to look at:

| Section | What you will see |
|---|---|
| **Top of the notebook** | The question, the answer in one paragraph, and a summary table of all results |
| **1. Why active learning matters for this data** | Why the *choice* of what to label matters here: rare types, unequal cost per bundle, look-alike families |
| **2. Experimental setup** | Dataset, model, the four strategies, start set, budget, oracle, metric, 25 paired runs — and a check that all strategies ran under identical conditions |
| **3. Do uncertainty, diversity and representativeness beat random? (E1)** | **The required comparison:** learning curves with mean and 95 % band over 25 runs, the paired per-run differences with Wilcoxon tests, and the variance decomposition (fold vs strategy vs seed) |
| **4. The budget scoreboard** | Same budget → how much better; same quality → how much cheaper, counted in bundles **and in pages**; best strategy for small / medium / large labelling budgets |
| **5. Acquisition functions and combinations (E2)** | Margin vs least confidence vs entropy, and combined strategies (VL05) |
| **6. What does each strategy actually buy? (E4)** | Types discovered, rare-type and safety-critical recall, type mix of the labelled sets |
| **7. Are we fooling ourselves? (E5–E8)** | **Does our feature engineering bias the learning curves?** (plain vs fair vs hand-written rules), cold start, batch size, word vs layout representation |
| **8. The hospital view (E9–E14, E16)** | Cost-aware selection, label conflicts between annotators, noisy annotators, when to stop labelling, pool vs stream, a second scanner / hospital |
| **9. Hidden factors (E15)** | Calibration, class weights, choice of metric, reuse of labels by another model, labelling unit, sampling bias |
| **10.–12. Discussion, policy, limitations and conclusions** | What the results mean, a labelling policy for a hospital, and the limits of the study |

### (2) Project storyboard: [`notebooks/storyboard.ipynb`](notebooks/storyboard.ipynb)

Please also look at the storyboard. It explains the decisions that the Active Learning setup is built on (try → measure → find the root cause → fix it or route it to a human):

| Section | What you will see | Why it matters for Deliverable 1 |
|---|---|---|
| **1.–2. Data and measurement** | 22 unbalanced types, 5-fold cross-validation by patient bundle | The same 5 folds are used in every AL run |
| **3. Why was the baseline unsure of everything?** | With C = 1 every probability was ≤ 0.48; C = 10 fixes it (72.0 % → 76.9 %) | Uncertainty sampling only works with meaningful probabilities |
| **4. Is bad OCR the cause?** | OCR improved from 79 % to 99 % correct words, accuracy did not change | Scan quality is not the error source |
| **5. Where do the errors come from?** | Errors sit in 3 look-alike families (family correct 97 %, exact type 77 %) | This is where uncertainty sampling should look |
| **6. Who should the human check?** | Model uncertainty finds the risky documents, readability does not | Same signal as uncertainty sampling |
| **7.–8. Fixing Kind A and the overfitting check** | Specialist + rules → 84.0 %; every fold improves; rules mined only from training folds give 82.3 % | Why the hand-written rules are kept **out** of the AL comparison |
| **10. Kind B** | Identical documents with different labels found by text + layout + image similarity and confident learning | Label conflicts = annotator disagreement; tested again in AL experiment E10 |
| **11. The human-in-the-loop system** | 84.0 % automatic, 98.6 % with one third of documents checked by a human | The overall system the AL work feeds into |

## Deliverable 1 — key results

Setup: pool of 60 training bundles (one bundle = one patient), 5 bundle folds × 5 seeds = **25 paired runs per strategy**, the same 6 start bundles for every strategy within a run, 3 bundles per round, simulated annotator, TF-IDF + logistic regression, macro-F1 over 22 types on the held-out fold. Full-data reference: macro-F1 0.705.

| Strategy (VL03/VL04) | Area under the curve | Gain vs random (95 % CI) | Wins / 25 | Wilcoxon p |
|---|---|---|---|---|
| uncertainty (entropy) | 0.638 | **+0.031** (0.015 – 0.046) | 17 | 0.003 |
| uncertainty (margin) | 0.630 | +0.023 (0.009 – 0.038) | 18 | 0.007 |
| uncertainty → diversity (VL05) | 0.630 | +0.022 (0.008 – 0.036) | 18 | 0.011 |
| diversity (k-center) | 0.619 | +0.012 (−0.003 – 0.028) | 16 | 0.13 |
| random | 0.607 | – | – | – |
| representativeness (density) | 0.589 | −0.018 (−0.034 – −0.003) | 8 | 0.042 |

**What labelling costs (median over 25 runs, to reach 95 % of the full-data score)**

| | bundles | pages read | saving vs random (pages) |
|---|---|---|---|
| random | 39 | 564 | – |
| uncertainty (entropy) | 24 | 392 | **−30 %** |
| uncertainty (margin) | 30 | 509 | −10 % |
| representativeness | 54 | 788 | +40 % (costs more) |

Main findings, in one line each:

* **Uncertainty sampling wins, diversity is neutral, representativeness loses** on this data.
* **Counting pages instead of bundles shrinks the saving:** uncertainty prefers long, hard bundles (17.3 vs 14.7 pages), so entropy's −38 % bundles becomes −30 % pages, and margin's −23 % becomes −10 %.
* **The best strategy depends on the budget (E13):** with ≤ 15 bundles a k-means start + uncertainty → diversity is best (+0.06 to +0.08); between 15 and 30 bundles uncertainty is best; above about 36 bundles every strategy is within +0.03 of random.
* **Which test fold you draw matters about twice as much as the strategy** (≈ 1/3 vs ≈ 1/6 of the variance) — single-run comparisons are misleading.
* **Hidden factors checked:** hand-written rules lift the curve start (0.53 vs 0.38) but the AL gain stays; annotator noise lowers every curve but not the AL gain; Kind B label conflicts (annotator disagreement) are bought 35–45 % more often by uncertainty; per-page cost-aware selection is worse; stream-based selection with a running threshold almost matches pool-based (0.652 vs 0.656 at 30 bundles).
* **When to stop:** a κ-stability rule (κ ≥ 0.97 between consecutive models) stops after about 39 bundles with ≈ 0.03 macro-F1 left on the table.

All figures: `active_learning/results/figures/*.svg`; all tables: `active_learning/results/*.csv`.


## Repository layout

```text
active_learning/
  experiments.ipynb        Deliverable 1 (committed with outputs)
  results/                 small result tables (*.csv) and all figures (figures/*.svg)
notebooks/
  baseline.ipynb           notebook 1: baseline pipeline
  storyboard.ipynb         full project story with code and figures
src/
  hitl_lib.py              data loading, TF-IDF + logistic regression, school specialist, rules, rule mining
  al_engine.py             active-learning engine: strategies, models, simulated annotator, stream mode
  al_analysis.py           learning curves, paired tests, budget scoreboard, stopping, variance decomposition
  kindB_detection.py       text / layout / image similarity of document pairs, confident learning
  run_ocr.py, run_ocr_v2.py, umlaut_repair.py, prepare_layout_inputs.py   text extraction
  ocr_experiment/          OCR study on fake scans with known text (storyboard Part 4)
scripts/
  build_cache.py           builds cache/ (document table, Kind B pairs, layout vectors)
  run_experiments.py       runs every active-learning configuration (25 runs each)
  build_experiments_notebook.py   writes active_learning/experiments.ipynb (text in insights.json)
  build_storyboard_notebook.py    writes notebooks/storyboard.ipynb
data/README.md             how to obtain the dataset and run OCR (data is not in the repository)
results/folds.json         the 5 bundle folds used everywhere
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate     # Python 3.11+
pip install -r requirements.txt
# only for re-running OCR: tesseract-ocr 5 with the eng and deu models (see data/README.md)
```

## Data

The dataset (`prepper_dataset_v1`, provided in the course) and everything derived from it are **not** in the repository. It is synthetic, but we treat it like clinical data. See [`data/README.md`](data/README.md) for where to put it and how to run OCR.

## Running Deliverable 1

```bash
python scripts/build_cache.py                       # ~1 min
python scripts/run_experiments.py --jobs 2          # ~80 min on 2 CPUs (resumable; --only E1 for the core comparison only)
jupyter nbconvert --to notebook --execute --inplace active_learning/experiments.ipynb   # ~3 min
```

The notebook is committed **with all outputs**, so the results can be read without re-running anything.

## Reproducibility

* Fixed bundle folds (`results/folds.json`) and fixed seeds; every strategy uses the same start set within a run.
* The 15 test bundles of the 60/15/15 split are never used in this deliverable.
* Software versions are pinned in `requirements.txt`.
