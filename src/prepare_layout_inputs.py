"""Build the inputs for the layout models (LayoutLMv3, LiLT, LayoutXLM).

One record per true document: words and word boxes of its first page from
data/ocr_v2 (umlaut-repaired for OCR pages), boxes normalised to 0-1000 as the
layout models expect, the page image rendered to data/layout_images/, the
document type and the cross-validation fold (same 5 folds as the TF-IDF baseline).

    python scripts/prepare_layout_inputs.py --folds results/folds.json
"""
import argparse
import json
import sys
from pathlib import Path

import pymupdf as fitz

sys.path.insert(0, str(Path(__file__).resolve().parent))
from umlaut_repair import fix_text  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASET = PROJECT_DIR / "data" / "prepper_dataset_v1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=Path, required=True)
    ap.add_argument("--ocr-dir", type=Path, default=PROJECT_DIR / "data" / "ocr_v2" / "bundles")
    ap.add_argument("--out", type=Path, default=PROJECT_DIR / "data" / "layout_inputs.jsonl")
    ap.add_argument("--image-dir", type=Path, default=PROJECT_DIR / "data" / "layout_images")
    ap.add_argument("--image-dpi", type=int, default=80)
    args = ap.parse_args()
    folds = json.loads(args.folds.read_text())
    args.image_dir.mkdir(parents=True, exist_ok=True)
    split = {}
    for line in (PROJECT_DIR / "data" / "splits.csv").read_text().splitlines()[1:]:
        b, s = line.split(",")
        split[b] = s
    n = 0
    with args.out.open("w", encoding="utf-8") as out:
        for ann_path in sorted((DATASET / "bundles").glob("*/annotation.json")):
            ann = json.loads(ann_path.read_text(encoding="utf-8"))
            b = ann["bundle_id"]
            pages = {p["page_id"]: p for p in ann["pages"]}
            ocr = {}
            for line in (args.ocr_dir / f"{b}.jsonl").read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                ocr[r["page_id"]] = r
            pdf = fitz.open(ann_path.parent / ann["source"]["file"])
            for d in ann["documents"]:
                first = d["pages"][0]
                r = ocr[first]
                W, H = r["image_width"], r["image_height"]
                words, boxes = [], []
                for w, (x0, y0, x1, y1) in zip(r["words"], r["boxes"]):
                    if r["text_source"] != "text_layer":
                        w = fix_text(w)
                    nb = [max(0, min(1000, round(v))) for v in (1000 * x0 / W, 1000 * y0 / H, 1000 * x1 / W, 1000 * y1 / H)]
                    if nb[2] < nb[0] or nb[3] < nb[1]:
                        continue
                    words.append(w)
                    boxes.append(nb)
                img_path = args.image_dir / f"{b}_{first}.jpg"
                if not img_path.exists():
                    pdf[pages[first]["index"]].get_pixmap(dpi=args.image_dpi).pil_save(img_path, quality=85)
                out.write(json.dumps({
                    "bundle_id": b, "document_id": d["document_id"], "document_type": d["document_type"],
                    "split": split.get(b), "fold": folds.get(b, -1), "n_pages": len(d["pages"]),
                    "text_source": r["text_source"], "words": words, "boxes": boxes,
                    "image": str(img_path.relative_to(PROJECT_DIR)),
                }, ensure_ascii=False) + "\n")
                n += 1
            pdf.close()
    print(f"wrote {n} documents to {args.out}")


if __name__ == "__main__":
    main()
