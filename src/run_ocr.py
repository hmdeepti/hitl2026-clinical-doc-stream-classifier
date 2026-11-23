"""OCR every page of the prepper bundles with Tesseract (English + German).

For each page, both language orders (eng+deu and deu+eng) are run and the
result with the higher mean word confidence is kept, so neither language is
treated as the main one. Word boxes are stored too, for later layout models.

With --sample-pages N, a reproducible sample of pages is also OCR'd with
single-language models (eng only, deu only) for the comparison in the notebook.

Results are cached per bundle, so the script can be stopped and restarted.
Run it on a compute node (Jupyter terminal), not on the login node:

    python scripts/run_ocr.py --workers 8 --sample-pages 100
"""
import argparse
import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# One Tesseract thread per process; parallelism comes from the process pool.
os.environ.setdefault("OMP_THREAD_LIMIT", "1")

import fitz  # PyMuPDF
import pytesseract
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_DIR / "data" / "prepper_dataset_v1"
DEFAULT_OUTPUT = PROJECT_DIR / "data" / "ocr"
DEFAULT_TESSDATA = PROJECT_DIR / "resources" / "tessdata"
LANGUAGE_ORDERS = ("eng+deu", "deu+eng")


def render_page(pdf_page, dpi):
    pixmap = pdf_page.get_pixmap(dpi=dpi, colorspace=fitz.csGRAY)
    return Image.frombytes("L", (pixmap.width, pixmap.height), pixmap.samples)


def run_tesseract(image, lang, tessdata_dir):
    data = pytesseract.image_to_data(
        image,
        lang=lang,
        config=f'--tessdata-dir "{tessdata_dir}"',
        output_type=pytesseract.Output.DICT,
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
        "words": words,
        "boxes": boxes,
        "mean_confidence": sum(confidences) / len(confidences) if confidences else 0.0,
    }


def load_annotation(dataset_dir, bundle_id):
    path = dataset_dir / "bundles" / bundle_id / "annotation.json"
    return json.loads(path.read_text(encoding="utf-8"))


def ocr_bundle(dataset_dir, output_dir, tessdata_dir, bundle_id, dpi):
    target = output_dir / "bundles" / f"{bundle_id}.jsonl"
    if target.exists():
        return bundle_id, "cached"

    annotation = load_annotation(dataset_dir, bundle_id)
    pdf = fitz.open(dataset_dir / "bundles" / bundle_id / annotation["source"]["file"])
    records = []
    for page in sorted(annotation["pages"], key=lambda p: p["index"]):
        image = render_page(pdf[page["index"]], dpi)
        results = {lang: run_tesseract(image, lang, tessdata_dir) for lang in LANGUAGE_ORDERS}
        best_lang = max(LANGUAGE_ORDERS, key=lambda lang: results[lang]["mean_confidence"])
        best = results[best_lang]
        records.append({
            "bundle_id": bundle_id,
            "page_id": page["page_id"],
            "page_index": page["index"],
            "ocr_text": best["text"],
            "ocr_language_order": best_lang,
            "ocr_confidence": best["mean_confidence"],
            "confidence_eng_deu": results["eng+deu"]["mean_confidence"],
            "confidence_deu_eng": results["deu+eng"]["mean_confidence"],
            "orders_agree": results["eng+deu"]["text"] == results["deu+eng"]["text"],
            "n_words": len(best["words"]),
            "image_width": image.width,
            "image_height": image.height,
            "words": best["words"],
            "boxes": best["boxes"],
        })
    pdf.close()

    # Write to a temporary file first so an interrupted run never leaves a partial cache.
    temporary = target.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(target)
    return bundle_id, f"{len(records)} pages"


def ocr_single_language(dataset_dir, tessdata_dir, bundle_id, page_index, dpi):
    annotation = load_annotation(dataset_dir, bundle_id)
    pdf = fitz.open(dataset_dir / "bundles" / bundle_id / annotation["source"]["file"])
    image = render_page(pdf[page_index], dpi)
    pdf.close()
    page_id = next(p["page_id"] for p in annotation["pages"] if p["index"] == page_index)
    record = {"bundle_id": bundle_id, "page_id": page_id, "page_index": page_index}
    for lang in ("eng", "deu"):
        result = run_tesseract(image, lang, tessdata_dir)
        record[f"text_{lang}"] = result["text"]
        record[f"confidence_{lang}"] = result["mean_confidence"]
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--tessdata-dir", type=Path, default=DEFAULT_TESSDATA)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--sample-pages", type=int, default=100,
                        help="Pages for the single-language comparison (0 to skip).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataset = json.loads((args.dataset_dir / "dataset.json").read_text(encoding="utf-8"))
    bundle_ids = sorted(b["bundle_id"] for b in dataset["bundles"])
    (args.output_dir / "bundles").mkdir(parents=True, exist_ok=True)

    print(f"OCR for {len(bundle_ids)} bundles with {args.workers} workers at {args.dpi} dpi", flush=True)
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(ocr_bundle, args.dataset_dir, args.output_dir, args.tessdata_dir, bundle_id, args.dpi)
            for bundle_id in bundle_ids
        ]
        for done, future in enumerate(as_completed(futures), start=1):
            bundle_id, status = future.result()
            print(f"[{done}/{len(bundle_ids)}] {bundle_id}: {status} ({time.time() - started:.0f}s)", flush=True)

    sample_path = args.output_dir / "single_language_sample.jsonl"
    if args.sample_pages > 0 and not sample_path.exists():
        all_pages = [
            (bundle_id, page["index"])
            for bundle_id in bundle_ids
            for page in load_annotation(args.dataset_dir, bundle_id)["pages"]
        ]
        sample = random.Random(args.seed).sample(all_pages, min(args.sample_pages, len(all_pages)))
        print(f"Single-language comparison on {len(sample)} pages", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            records = list(pool.map(
                ocr_single_language,
                *zip(*[(args.dataset_dir, args.tessdata_dir, b, i, args.dpi) for b, i in sample]),
            ))
        with sample_path.open("w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Done in {time.time() - started:.0f}s. Output: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
