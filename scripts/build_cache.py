"""Build the cached inputs every experiment uses (run once, ~1 min):
  cache/documents.pkl      one row per true document of the 75 train+validation bundles (test bundles excluded)
  cache/kindB_pairs.csv    every same-patient document pair with text / layout / image similarity
  cache/layout_vectors.npy page-1 word-box grid (24 x 34) per document, row order = documents.pkl
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import hitl_lib as H
import kindB_detection as KB

out = ROOT / "cache"; out.mkdir(exist_ok=True)
D = H.load_data()
D["n_words"] = D.text.str.split().str.len()
F = KB.page_features(D)
P = KB.pair_table(D, F)
P.to_csv(out / "kindB_pairs.csv", index=False)
np.save(out / "layout_vectors.npy", np.vstack([F[(b, d)]["grid"].ravel() for b, d in zip(D.bundle_id, D.document_id)]).astype(np.float32))
D.to_pickle(out / "documents.pkl")
print(len(D), "documents,", len(P), "pairs")
