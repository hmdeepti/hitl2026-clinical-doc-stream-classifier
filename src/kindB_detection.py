"""Kind B detection: find documents of the same patient that look the same but carry different labels.

Cosine similarity of the text alone cannot tell whether two documents also LOOK the same (layout),
and it cannot tell which of two near-identical documents is the odd one out. So every pair of
documents in the same bundle is compared in three independent ways:

  text    word overlap (order-free): share of words the two documents have in common
  image   page 1 rendered as a picture: perceptual hash (pHash) + structural similarity (SSIM)
  layout  where the words sit on page 1: word boxes drawn into a coarse 24 x 34 grid, compared with IoU

A second, label-based check (confident learning, Northcutt et al. 2021) looks at each document on its own:
a document whose out-of-fold model strongly prefers another type than its label is a "suspicious label".
This is the same technique used to find annotator mistakes in real data sets.
"""
import re
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from skimage.metrics import structural_similarity

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hitl_lib import PROJECT_DIR, _read_jsonl_dir  # noqa: E402

GRID = (34, 24)  # rows, columns (A4 portrait)


def word_bag(text):
    return Counter(w for w in re.findall(r"[0-9a-zäöüß]+(?:-[0-9]+)*", text.lower().replace("_", " ")) if len(w) > 1)


def text_overlap(a, b):
    common = sum((a & b).values())
    return common / max(sum(a.values()), sum(b.values()), 1)


def layout_grid(boxes, width, height):
    g = np.zeros(GRID, bool)
    for x0, y0, x1, y1 in boxes:
        r0, r1 = int(GRID[0] * y0 / height), int(GRID[0] * y1 / height)
        c0, c1 = int(GRID[1] * x0 / width), int(GRID[1] * x1 / width)
        g[max(r0, 0):min(r1, GRID[0] - 1) + 1, max(c0, 0):min(c1, GRID[1] - 1) + 1] = True
    return g


def page_features(D):
    """Per document: word bag (all pages), page-1 picture hash + small grey image, page-1 layout grid."""
    v2 = _read_jsonl_dir(PROJECT_DIR / "data" / "ocr_v2" / "bundles").set_index(["bundle_id", "page_id"])
    feats = {}
    for r in D.itertuples():
        first = r.pages[0]
        img = Image.open(PROJECT_DIR / "data" / "layout_images" / f"{r.bundle_id}_{first}.jpg").convert("L")
        page = v2.loc[(r.bundle_id, first)]
        feats[(r.bundle_id, r.document_id)] = dict(
            bag=word_bag(r.text),
            phash=imagehash.phash(img, hash_size=16),
            small=np.asarray(img.resize((200, 283)), dtype=float),
            grid=layout_grid(page.boxes, page.image_width, page.image_height),
        )
    return feats


def pair_table(D, feats):
    rows = []
    for b, g in D.groupby("bundle_id"):
        for (_, a), (_, c) in combinations(g.iterrows(), 2):
            fa, fc = feats[(b, a.document_id)], feats[(b, c.document_id)]
            inter = (fa["grid"] & fc["grid"]).sum()
            union = (fa["grid"] | fc["grid"]).sum()
            rows.append(dict(
                bundle_id=b, doc_a=a.document_id, type_a=a.document_type, doc_b=c.document_id, type_b=c.document_type,
                family_a=a.family, family_b=c.family, same_label=a.document_type == c.document_type,
                text_sim=text_overlap(fa["bag"], fc["bag"]),
                image_sim=1 - (fa["phash"] - fc["phash"]) / 256,          # 256-bit hash -> 1 = identical
                ssim=structural_similarity(fa["small"], fc["small"], data_range=255),
                layout_iou=inter / union if union else 0.0,
                same_pages=a.n_pages == c.n_pages,
            ))
    return pd.DataFrame(rows)


def classify_pair(p, text_thr=0.9, look_thr=0.9):
    """Name each pair by what the three signals say (thresholds chosen from the plots in the notebook)."""
    same_text = p.text_sim >= text_thr
    same_look = (p.layout_iou >= look_thr) & (p.ssim >= look_thr)
    if same_text and same_look:
        kind = "same text + same look"
    elif same_text:
        kind = "same text, different look"
    elif same_look:
        kind = "different text, same look"
    else:
        kind = "different"
    return kind


def confident_learning(y, proba, classes):
    """Simplified confident learning: per class t, threshold = mean predicted probability of t on documents labelled t.
    A document labelled i is suspicious if, for some other class j, p(j) >= threshold_j and j is its most likely such class.
    Returns the suggested label (or None) and the self-confidence p(given label)."""
    idx = {c: i for i, c in enumerate(classes)}
    yi = np.array([idx[t] for t in y])
    thr = np.array([proba[yi == j, j].mean() if (yi == j).any() else 1.0 for j in range(len(classes))])
    suggested, self_conf = [], proba[np.arange(len(y)), yi]
    for n in range(len(y)):
        above = [j for j in range(len(classes)) if proba[n, j] >= thr[j]]
        if not above:
            suggested.append(None)
            continue
        j = max(above, key=lambda j: proba[n, j])
        suggested.append(classes[j] if j != yi[n] else None)
    return suggested, self_conf
