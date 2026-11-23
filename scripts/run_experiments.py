"""Run every active-learning configuration of Deliverable 1 (5 folds x 5 seeds = 25 runs each).

    python scripts/run_experiments.py --jobs 2            # everything (about 70 min on 2 CPUs)
    python scripts/run_experiments.py --only E1 --jobs 2  # one experiment group

Raw per-step results go to cache/runs/<config>.pkl (large, not committed); the notebook turns them
into the small tables in active_learning/results/. Finished configurations are skipped, so the run
can be stopped and resumed.
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import al_engine as A  # noqa: E402

FOLDS, SEEDS = range(5), range(5)
C = A.Config
CORE = ["random", "uncertainty", "diversity", "representativeness"]

GRID = (
    # E1 required core comparison (plain model). The successor SVM is trained on the same labels (E15).
    [C(f"E1_{s}", s, successor=True, group="E1") for s in CORE]
    # E2 how to ask: acquisition functions, bundle aggregation, combinations from VL05
    + [C("E2_least_confidence", "uncertainty", acq="lc", group="E2"),
       C("E2_entropy", "uncertainty", acq="entropy", group="E2"),
       C("E2_margin_mean", "uncertainty", agg="mean", group="E2"),
       C("E2_unc_div", "unc_div", group="E2"),
       C("E2_cov_unc", "cov_unc", group="E2"),
       C("E2_rank_combo", "rank_combo", group="E2"),
       C("E2_info_density", "info_density", group="E2"),
       C("E2_relative_rep", "relative_rep", group="E2")]
    # E5 feature-engineering bias: fair rules (mined from labelled bundles) vs hand rules (from reading all data)
    + [C(f"E5_fair_{s}", s, model="fair", group="E5") for s in CORE + ["unc_div"]]
    + [C(f"E5_hand_{s}", s, model="hand", group="E5") for s in ["random", "uncertainty", "unc_div"]]
    # E6 cold start: start set chosen by k-means coverage instead of at random
    + [C(f"E6_kmeans_{s}", s, init="kmeans", group="E6") for s in ["random", "uncertainty", "diversity", "unc_div"]]
    # E7 batch size
    + [C(f"E7_b{b}_{s}", s, batch=b, group="E7") for b in (1, 6) for s in ["random", "unc_div"]]
    # E8 representation used for diversity / density: page-1 layout instead of words
    + [C(f"E8_layout_{s}", s, representation="layout", group="E8") for s in ["diversity", "representativeness", "unc_div"]]
    # E9 cost-aware selection (uncertainty per page)
    + [C("E9_cost_uncertainty", "cost_uncertainty", group="E9"), C("E9_cost_unc_div", "cost_unc_div", group="E9")]
    # E10 ambiguity trap: family-level uncertainty, and data without the Kind B label conflicts
    + [C(f"E10_family_{s}", s, acq="family_margin", group="E10") for s in ["uncertainty", "unc_div"]]
    + [C(f"E10_noKindB_{s}", s, drop_kindB=True, group="E10") for s in ["random", "uncertainty", "diversity", "unc_div"]]
    # E11 annotators who confuse look-alike types
    + [C(f"E11_noise{int(n * 100):02d}_{s}", s, noise=n, group="E11") for n in (0.05, 0.10)
       for s in ["random", "uncertainty", "diversity", "unc_div"]]
    # E15 hidden factors: calibration (C), class weighting, labelling unit
    + [C(f"E15_C{c:g}_{s}", s, C=c, group="E15") for c in (1, 30) for s in ["random", "uncertainty", "unc_div"]]
    + [C(f"E15_noweight_{s}", s, class_weight=None, group="E15") for s in ["random", "uncertainty", "unc_div"]]
    + [C(f"E15_docunit_{s}", s, unit="doc", batch=15, group="E15") for s in ["random", "uncertainty", "diversity"]]
    # E16 a second hospital: label digital / 300 dpi bundles, use the model on 200 dpi scans
    + [C(f"E16_shift_{s}", s, shift=True, group="E16") for s in CORE + ["relative_rep"]]
)


def _task(args):
    cfg, k, seed = args
    return A.run(cfg, k, seed)


def _stream_task(args):
    k, seed, policy, late = args
    return A.run_stream(k, seed, policy, late_type=late)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--only", nargs="*", help="experiment groups, e.g. E1 E2")
    args = ap.parse_args()
    out = ROOT / "cache" / "runs"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    todo = [c for c in GRID if (not args.only or c.group in args.only) and not (out / f"{c.name}.pkl").exists()]
    print(f"{len(todo)} configurations to run", flush=True)
    with ProcessPoolExecutor(args.jobs) as ex:
        for cfg in todo:
            rows = [r for rs in ex.map(_task, [(cfg, k, s) for k in FOLDS for s in SEEDS]) for r in rs]
            pd.DataFrame(rows).to_pickle(out / f"{cfg.name}.pkl")
            print(f"{cfg.name:28s} done  ({time.time() - t0:5.0f}s)", flush=True)
        if (not args.only or "E14" in args.only) and not (out / "E14_stream.pkl").exists():
            tasks = [(k, s, p, late) for p in ("random", "uncertainty") for late in (None, "video_eeg_monitoring_report")
                     for k in FOLDS for s in SEEDS]
            rows = [r for rs in ex.map(_stream_task, tasks) for r in rs]
            pd.DataFrame(rows).to_pickle(out / "E14_stream.pkl")
            print(f"E14_stream done ({time.time() - t0:5.0f}s)", flush=True)
    pd.DataFrame([A.as_dict(c) for c in GRID]).to_csv(ROOT / "active_learning" / "results" / "configs.csv", index=False)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
