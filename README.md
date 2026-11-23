# Clinical Document Stream Classifier — HITL ML 2026

**Human-in-the-Loop Machine Learning (Dr.-Ing. Marcos Baez), Hochschule Bielefeld, WS 2026/27**

**Team:** Deepti Hegde Mahabaleshwar · Goutam Ravi Dubashi

A hospital receives scanned and digital PDF bundles: one bundle per patient, many clinical documents back to back, in German and English. The system (1) splits a bundle into its documents, (2) assigns each document one of 22 types, and (3) sends to a human what the model cannot decide reliably. The project studies where human effort is worth most: in labelling (active learning), in reviewing (triage), and in resolving label conflicts.

## Deliverables

| # | Deliverable | Main notebook |
|---|---|---|
| 1 | **Active learning:** random vs uncertainty vs diversity vs representative sampling, plus budget, cost, label-noise, stream and hidden-factor analyses | [`active_learning/experiments.ipynb`](active_learning/experiments.ipynb) |
| – | Project storyboard: baseline → OCR study → error analysis → look-alike families → Kind A/B → overfitting check → human-in-the-loop system | [`notebooks/storyboard.ipynb`](notebooks/storyboard.ipynb) |
| – | Baseline pipeline (OCR, segmentation, classification, review rules) | [`notebooks/baseline.ipynb`](notebooks/baseline.ipynb) |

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
