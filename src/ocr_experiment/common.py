import json, re, os, glob, time
import numpy as np, pandas as pd, pymupdf as fitz, pytesseract
from PIL import Image
from collections import Counter
from rapidfuzz.distance import Levenshtein
os.environ.setdefault("OMP_THREAD_LIMIT", "1")
import os
PROJ = os.environ.get("PROJ_ROOT", str(__import__('pathlib').Path(__file__).resolve().parents[2]))
DS = f"{PROJ}/data/prepper_dataset_v1"
TESS = f"{PROJ}/resources/tessdata"
S = __import__("os").environ.get("OCRX_WORK", f"{PROJ}/cache/ocr_experiment/")  # working folder for fake scans

def tess(img, lang, psm=None):
    cfg = f'--tessdata-dir "{TESS}"' + (f" --psm {psm}" if psm else "")
    d = pytesseract.image_to_data(img, lang=lang, config=cfg, output_type=pytesseract.Output.DICT)
    lines, conf = {}, []
    for i, t in enumerate(d["text"]):
        t = t.strip(); c = float(d["conf"][i])
        if not t or c < 0: continue
        conf.append(c); lines.setdefault((d["block_num"][i], d["par_num"][i], d["line_num"][i]), []).append(t)
    return "\n".join(" ".join(l) for l in lines.values()), (sum(conf)/len(conf) if conf else 0.0)

def ocr_both(img):
    r = {l: tess(img, l) for l in ("eng+deu", "deu+eng")}
    best = max(r, key=lambda l: r[l][1])
    return {"text": r[best][0], "conf": r[best][1], "lang": best, "text_ed": r["eng+deu"][0], "text_de": r["deu+eng"][0]}

W = re.compile(r"[A-Za-zÄÖÜäöüß]{2,}")
UML = re.compile(r"[äöüÄÖÜß]")
def bag(t): return Counter(w.lower() for w in W.findall(t or ""))
def metrics(truth, got):
    t, g = bag(truth), bag(got)
    n = sum(t.values()); m = sum(g.values())
    hit = sum(min(c, g[w]) for w, c in t.items())
    tu = {w: c for w, c in t.items() if UML.search(w)}
    uh = sum(min(c, g[w]) for w, c in tu.items()); un = sum(tu.values())
    junk = sum(max(c - t.get(w, 0), 0) for w, c in g.items())
    norm = lambda s: re.sub(r"\s+", " ", s or "").strip()
    return {"word_recall": hit/n if n else np.nan, "umlaut_recall": uh/un if un else np.nan,
            "junk_rate": junk/m if m else np.nan, "cer": Levenshtein.normalized_distance(norm(truth), norm(got)),
            "n_true_words": n, "n_umlaut_words": un}

def annotation(b): return json.load(open(f"{DS}/bundles/{b}/annotation.json"))
def pdf_of(b): return fitz.open(f"{DS}/bundles/{b}/" + annotation(b)["source"]["file"])
def render(page, dpi=300):
    pm = page.get_pixmap(dpi=dpi, colorspace=fitz.csGRAY)
    return Image.frombytes("L", (pm.width, pm.height), pm.samples)
