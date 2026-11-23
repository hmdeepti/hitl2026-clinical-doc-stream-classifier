# Data (not included in the repository)

The dataset and everything derived from it stay out of Git. It is synthetic, but we handle it like clinical data and do not redistribute it.

## 1. Dataset

`prepper_dataset_v1` (90 synthetic German/English clinical PDF bundles, provided by the course, Dr. M. Baez). Place it as:

```text
data/prepper_dataset_v1/
├── dataset.json
├── bundles/<bundle_id>/annotation.json + bundle PDF
└── provenance/<bundle_id>.json
data/splits.csv        bundle_id,split  (60/15/15 bundle split from notebooks/baseline.ipynb)
```

## 2. Language resources (`resources/`)

| Folder | Content | Source |
|---|---|---|
| `resources/tessdata/` | Tesseract `eng`, `deu` standard models | github.com/tesseract-ocr/tessdata |
| `resources/tessdata_best/` | Tesseract `eng`, `deu` "best" models (used by the new OCR) | github.com/tesseract-ocr/tessdata_best |
| `resources/dictionaries/` | `de_DE_frami.*`, `en_US.*` (Hunspell), `medicalterms_de.txt`, `icd-10-de.txt` | LibreOffice dictionaries; German medical word list (medicalterms, 2023-09-05); ICD-10-GM code titles (BfArM) |

## 3. Text extraction

```bash
python src/run_ocr.py                                                  # original OCR -> data/ocr/
python src/run_ocr_v2.py --workers 8 --tessdata-dir resources/tessdata_best   # new text -> data/ocr_v2/
python src/prepare_layout_inputs.py --folds results/folds.json         # page images -> data/layout_images/
```

`run_ocr_v2.py` takes about 1–2 hours on 8 CPU cores for all 1,328 pages.

## 4. Experiment cache

```bash
python scripts/build_cache.py        # cache/documents.pkl, cache/kindB_pairs.csv, cache/layout_vectors.npy (about 1 min)
python scripts/run_experiments.py --jobs 2   # cache/runs/*.pkl, all active-learning runs (about 80 min on 2 CPUs)
```
