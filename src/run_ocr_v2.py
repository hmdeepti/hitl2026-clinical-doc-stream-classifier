"""Improved text extraction for the prepper bundles (v2).

Changes compared with run_ocr.py (which stays unchanged), each one tested in
notebooks/ocr_experiments (fake scans made from clean pages with known text):

1. Digital pages: the PDF already contains the exact text, so it is taken
   directly from the text layer (with word boxes) instead of running OCR.
2. Scanned pages: small isolated noise dots are removed, then a 3x3 median
   filter, before OCR. With Tesseract "best" models (--tessdata-dir pointing
   to tessdata_best) this raised correctly read words on fake 200 dpi scans
   from 79 % to 98 % and cut junk words from 25 % to 2 %.

Both language orders (eng+deu, deu+eng) are still run on scanned pages and the
result with the higher mean confidence is kept, so neither language is "main".
The output has the same columns as run_ocr.py, plus `text_source`.

    python scripts/run_ocr_v2.py --workers 8 --tessdata-dir resources/tessdata_best
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_THREAD_LIMIT", "1")

import cv2
import numpy as np
import pymupdf as fitz
import pytesseract
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_DIR / "data" / "prepper_dataset_v1"
DEFAULT_OUTPUT = PROJECT_DIR / "data" / "ocr_v2"
DEFAULT_TESSDATA = PROJECT_DIR / "resources" / "tessdata"
LANGUAGE_ORDERS = ("eng+deu", "deu+eng")
MIN_TEXT_LAYER_WORDS = 5


def render_page(pdf_page, dpi):
    pixmap = pdf_page.get_pixmap(dpi=dpi, colorspace=fitz.csGRAY)
    return np.frombuffer(pixmap.samples, np.uint8).reshape(pixmap.height, pixmap.width).copy()


def despeckle(gray, max_area=30, keep_distance=25):
    """Remove small isolated dark blobs (scanner noise) but keep i-dots, umlaut dots and punctuation near text."""
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    small = np.zeros(n, bool)
    small[1:] = stats[1:, cv2.CC_STAT_AREA] <= max_area
    large_ink = ink.copy()
    large_ink[small[labels]] = 0
    near_text = cv2.dilate(large_ink, cv2.getStructuringElement(cv2.MORPH_RECT, (keep_distance, keep_distance))) > 0
    cleaned = gray.copy()
    cleaned[small[labels] & ~near_text] = int(np.percentile(gray, 90))
    return cleaned


def run_tesseract(image, lang, tessdata_dir):
    data = pytesseract.image_to_data(
        Image.fromarray(image), lang=lang,
        config=f'--tessdata-dir "{tessdata_dir}"', output_type=pytesseract.Output.DICT,
    )
    lines, words, boxes, confidences = {}, [], [], []
    for i, raw_text in enumerate(data["text"]):
        text = raw_text.strip()
        confidence = float(data["conf"][i])
        if not text or confidence < 0:
            continue
        left, top = data["left"][i], data["top"][i]
        words.append(text)
        boxes.append([left, top, left + data["width"][i], top + data["height"][i]])
        confidences.append(confidence)
        line_key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(line_key, []).append(text)
    return {
        "text": "\n".join(" ".join(line) for line in lines.values()),
        "words": words, "boxes": boxes,
        "mean_confidence": sum(confidences) / len(confidences) if confidences else 0.0,
    }


def text_layer(pdf_page, dpi):
    """Exact text and word boxes from a digital page, boxes scaled to the rendered image size."""
    scale = dpi / 72.0
    words = pdf_page.get_text("words")  # x0, y0, x1, y1, word, block, line, word_no
    lines = {}
    for w in words:
        lines.setdefault((w[5], w[6]), []).append(w[4])
    return {
        "text": "\n".join(" ".join(line) for line in lines.values()),
        "words": [w[4] for w in words],
        "boxes": [[round(w[0] * scale), round(w[1] * scale), round(w[2] * scale), round(w[3] * scale)] for w in words],
    }


def load_annotation(dataset_dir, bundle_id):
    return json.loads((dataset_dir / "bundles" / bundle_id / "annotation.json").read_text(encoding="utf-8"))


def process_bundle(dataset_dir, output_dir, tessdata_dir, bundle_id, dpi, use_text_layer, use_despeckle):
    target = output_dir / "bundles" / f"{bundle_id}.jsonl"
    if target.exists():
        return bundle_id, "cached"
    annotation = load_annotation(dataset_dir, bundle_id)
    pdf = fitz.open(dataset_dir / "bundles" / bundle_id / annotation["source"]["file"])
    records = []
    for page in sorted(annotation["pages"], key=lambda p: p["index"]):
        pdf_page = pdf[page["index"]]
        width, height = round(pdf_page.rect.width * dpi / 72), round(pdf_page.rect.height * dpi / 72)
        layer = text_layer(pdf_page, dpi) if use_text_layer else None
        if layer and len(layer["words"]) >= MIN_TEXT_LAYER_WORDS:
            record = {"ocr_text": layer["text"], "ocr_language_order": "text_layer", "ocr_confidence": 100.0,
                      "confidence_eng_deu": None, "confidence_deu_eng": None, "orders_agree": True,
                      "words": layer["words"], "boxes": layer["boxes"], "text_source": "text_layer"}
        else:
            image = render_page(pdf_page, dpi)
            width, height = image.shape[1], image.shape[0]
            if use_despeckle:
                image = cv2.medianBlur(despeckle(image), 3)
            results = {lang: run_tesseract(image, lang, tessdata_dir) for lang in LANGUAGE_ORDERS}
            best_lang = max(LANGUAGE_ORDERS, key=lambda lang: results[lang]["mean_confidence"])
            best = results[best_lang]
            record = {"ocr_text": best["text"], "ocr_language_order": best_lang, "ocr_confidence": best["mean_confidence"],
                      "confidence_eng_deu": results["eng+deu"]["mean_confidence"],
                      "confidence_deu_eng": results["deu+eng"]["mean_confidence"],
                      "orders_agree": results["eng+deu"]["text"] == results["deu+eng"]["text"],
                      "words": best["words"], "boxes": best["boxes"],
                      "text_source": "ocr_cleaned" if use_despeckle else "ocr"}
        records.append({"bundle_id": bundle_id, "page_id": page["page_id"], "page_index": page["index"],
                        **record, "n_words": len(record["words"]), "image_width": width, "image_height": height})
    pdf.close()
    temporary = target.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(target)
    return bundle_id, f"{len(records)} pages"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--tessdata-dir", type=Path, default=DEFAULT_TESSDATA)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--no-text-layer", action="store_true", help="OCR digital pages too (old behaviour).")
    parser.add_argument("--no-despeckle", action="store_true", help="Skip noise-dot removal and median filter on scanned pages.")
    parser.add_argument("--bundles", nargs="*", help="Only these bundle ids (default: all).")
    args = parser.parse_args()

    dataset = json.loads((args.dataset_dir / "dataset.json").read_text(encoding="utf-8"))
    bundle_ids = args.bundles or sorted(b["bundle_id"] for b in dataset["bundles"])
    (args.output_dir / "bundles").mkdir(parents=True, exist_ok=True)
    print(f"v2 text extraction for {len(bundle_ids)} bundles, {args.workers} workers, "
          f"text layer={not args.no_text_layer}, despeckle={not args.no_despeckle}, models={args.tessdata_dir}", flush=True)
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(process_bundle, args.dataset_dir, args.output_dir, args.tessdata_dir, b, args.dpi,
                               not args.no_text_layer, not args.no_despeckle) for b in bundle_ids]
        for done, future in enumerate(as_completed(futures), start=1):
            bundle_id, status = future.result()
            print(f"[{done}/{len(bundle_ids)}] {bundle_id}: {status} ({time.time() - started:.0f}s)", flush=True)
    print(f"Done in {time.time() - started:.0f}s. Output: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
