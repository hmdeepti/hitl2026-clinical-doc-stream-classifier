"""Save the out-of-fold predictions of our best system (84.0 %) for every train/validation document.

Run on the cluster from the project folder:
    python scripts/export_oof_predictions.py

Each document is predicted by a model that never saw its bundle (5-fold cross-validation by bundle),
the same setup as the storyboard notebook stage "+ subject-line rules". The 15 test bundles are not used.

Output: results/oof_predictions_best.csv with, per document,
    pred    predicted type
    conf    probability of the predicted type
    margin  top-1 minus top-2 probability (small = the model is unsure; this is our review signal)
    title_type, rule_fired, pred_model, pred_specialist  (how the prediction was made)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import hitl_lib as H  # noqa: E402

D = H.load_data()
R = H.cross_validate(D, C=10, rules={**H.TITLE_RULES, **H.SUBJECT_RULES})
s = H.scores(R.document_type, R.pred, R.fold)
print(f"{len(R)} documents, accuracy {s['accuracy']:.1%}, macro-F1 {s['macro_f1']:.3f}  (expected about 84.0 % / 0.771)")
cols = ["bundle_id", "document_id", "document_type", "family", "fold", "profile", "title_type",
        "pred", "conf", "margin", "pred_model", "pred_specialist", "rule_fired"]
out = ROOT / "results" / "oof_predictions_best.csv"
R[[c for c in cols if c in R.columns]].to_csv(out, index=False)
print("saved", out)
