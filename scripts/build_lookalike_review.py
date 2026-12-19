"""Collect the look-alike family documents for the expert-knowledge review (Deliverable 2).

Usage:
    python scripts/build_lookalike_review.py path/to/prepper_dataset_v1.zip OUTPUT_FOLDER

Only the 75 train/validation bundles (results/folds.json) are used; the 15 test bundles stay untouched.

The three look-alike families (medication, school, letters) cause almost all model errors
(storyboard notebook, part 5). Inside them there are two kinds of problem:
  * documents that look alike but differ in something visible (title, subject line, wording, layout).
    A person with the right knowledge can separate them, so these go to the annotators.
  * Kind B: two documents of the same patient that are identical (same text and layout) but carry
    different labels. Dr. Baez confirmed this is a mistake of the synthetic data generator, so we leave
    them out. The pairs are the 20 pairs found in storyboard part 10 (text + layout + image similarity).
Exact duplicates with the same label (dataset relation "duplicate_document") are kept once.

Output:
  OUTPUT_FOLDER/1_medication/<type>/<bundle>_<doc>.pdf     one PDF per document, all pages
  OUTPUT_FOLDER/2_school/...  3_letters/...
  OUTPUT_FOLDER/0_overview/<family>__<type>.pdf             page 1 of every document of a type, 4 per sheet
  OUTPUT_FOLDER/9_left_out_identical/<bundle>__<a>_vs_<b>.pdf   each Kind B pair side by side
  OUTPUT_FOLDER/index.csv                                   one row per document and why it was kept or left out
"""
import csv
import itertools
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image
from scipy.fft import dctn

ROOT = Path(__file__).resolve().parents[1]
FAMILY = {
    "medication_plan": "medication", "medication_reconciliation": "medication",
    "pharmacist_consult_note": "medication", "rescue_medication_plan": "medication",
    "training_note": "school", "school_letter_or_care_plan": "school",
    "seizure_action_plan_form": "school", "care_plan_summary": "school",
    "follow_up_letter": "letters", "mdt_summary": "letters", "outpatient_follow_up_note": "letters",
}
FAM_DIR = {"medication": "1_medication", "school": "2_school", "letters": "3_letters"}

# Kind B pairs from notebooks/storyboard.ipynb part 10 (bundle, type a, type b)
KIND_B = [
    ("bundle_000006", "medication_plan", "medication_reconciliation"),
    ("bundle_000006", "medication_plan", "medication_reconciliation"),
    ("bundle_000006", "pharmacist_consult_note", "medication_plan"),
    ("bundle_000006", "pharmacist_consult_note", "medication_reconciliation"),
    ("bundle_000006", "pharmacist_consult_note", "medication_plan"),
    ("bundle_000007", "medication_plan", "pharmacist_consult_note"),
    ("bundle_000004", "medication_reconciliation", "medication_plan"),
    ("bundle_000028", "medication_reconciliation", "medication_plan"),
    ("bundle_000064", "medication_plan", "rescue_medication_plan"),
    ("bundle_000022", "mdt_summary", "follow_up_letter"),
    ("bundle_000019", "medication_plan", "pharmacist_consult_note"),
    ("bundle_000010", "medication_plan", "medication_reconciliation"),
    ("bundle_000012", "medication_reconciliation", "medication_plan"),
    ("bundle_000022", "medication_reconciliation", "medication_plan"),
    ("bundle_000004", "pharmacist_consult_note", "medication_reconciliation"),
    ("bundle_000004", "pharmacist_consult_note", "medication_plan"),
    ("bundle_000018", "medication_plan", "medication_reconciliation"),
    ("bundle_000080", "medication_plan", "rescue_medication_plan"),
    ("bundle_000029", "follow_up_letter", "mdt_summary"),
    ("bundle_000061", "school_letter_or_care_plan", "training_note"),
]


def phash(page):
    pix = page.get_pixmap(dpi=40, colorspace=pymupdf.csGRAY)
    img = Image.frombytes("L", (pix.width, pix.height), pix.samples).resize((32, 32))
    h = dctn(np.asarray(img, float))[:8, :8]
    return (h > np.median(h)).flatten()


def load(zip_path):
    z = zipfile.ZipFile(zip_path)
    folds = json.loads((ROOT / "results" / "folds.json").read_text())
    docs, pdfs, dups = [], {}, set()
    for name in sorted(z.namelist()):
        if not name.endswith("annotation.json"):
            continue
        a = json.loads(z.read(name))
        b = a["bundle_id"]
        if b not in folds:
            continue
        prov = json.loads(z.read(f"prepper_dataset_v1/provenance/{b}.json"))
        var = {p["page_id"]: ((p.get("source_document_path") or "blank/").split("/")[-2:] + [""])[0] for p in prov["pages"]}
        index = {p["page_id"]: p["index"] for p in a["pages"]}
        pdfs[b] = pymupdf.open(stream=z.read(name.replace("annotation.json", "source.pdf")), filetype="pdf")
        for r in a["relations"]:
            if r["type"] == "duplicate_document":
                dups.add((b, r["target"]["document_id"]))     # the later copy
        for d in a["documents"]:
            t = d["document_type"]
            if t not in FAMILY:
                continue
            pids = [p if isinstance(p, str) else p["page_id"] for p in d["pages"]]
            pages = [index[p] for p in pids]
            docs.append(dict(bundle_id=b, document_id=d["document_id"], document_type=t, family=FAMILY[t],
                             n_pages=len(pages), scan=var.get(pids[0], ""), pages=pages,
                             hash=phash(pdfs[b][pages[0]])))
    return docs, pdfs, dups


def match_kind_b(docs):
    """Turn the (bundle, type, type) list into concrete document pairs: most similar page 1 wins."""
    used, pairs = set(), []
    for b, ta, tb in KIND_B:
        cand = []
        for x, y in itertools.permutations([d for d in docs if d["bundle_id"] == b], 2):
            if x["document_type"] == ta and y["document_type"] == tb:
                key = (b, frozenset([x["document_id"], y["document_id"]]))
                if key not in used:
                    cand.append((int((x["hash"] != y["hash"]).sum()), key, x, y))
        if not cand:
            print("NO MATCH", b, ta, tb, [(d["document_id"], d["document_type"]) for d in docs if d["bundle_id"] == b]); continue
        ham, key, x, y = min(cand, key=lambda c: c[0])
        used.add(key)
        pairs.append((x, y, ham))
    return pairs


def write_doc_pdf(pdf, pages, path):
    out = pymupdf.open()
    for i in pages:
        out.insert_pdf(pdf, from_page=i, to_page=i)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.save(path, garbage=3, deflate=True)


def sheet(cells, path, cols, rows, title):
    """cells: list of (pdf, page index, caption). Landscape A4 sheets with a grid of page images."""
    out = pymupdf.open()
    W, H = 842, 595
    per = cols * rows
    for s in range(0, len(cells), per):
        pg = out.new_page(width=W, height=H)
        pg.insert_text((24, 22), f"{title}   (sheet {s // per + 1} of {(len(cells) - 1) // per + 1})", fontsize=11)
        cw, ch = (W - 24 * 2) / cols, (H - 40 - 10) / rows
        for k, (pdf, i, cap) in enumerate(cells[s:s + per]):
            c, r = k % cols, k // cols
            x0, y0 = 24 + c * cw, 34 + r * ch
            pg.insert_text((x0 + 4, y0 + 10), cap, fontsize=8)
            pg.show_pdf_page(pymupdf.Rect(x0 + 4, y0 + 14, x0 + cw - 6, y0 + ch - 4), pdf, i)
            pg.draw_rect(pymupdf.Rect(x0 + 4, y0 + 14, x0 + cw - 6, y0 + ch - 4), color=(.7, .7, .7), width=.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.save(path, garbage=3, deflate=True)


def main(zip_path, out_dir):
    out = Path(out_dir)
    docs, pdfs, dups = load(zip_path)
    pairs = match_kind_b(docs)
    kind_b = {}
    for x, y, _ in pairs:
        for d, o in ((x, y), (y, x)):
            kind_b.setdefault((d["bundle_id"], d["document_id"]), []).append(f'{o["document_id"]} ({o["document_type"]})')

    rows = []
    for d in docs:
        key = (d["bundle_id"], d["document_id"])
        if key in kind_b:
            status, why = "left out", "identical to " + "; ".join(kind_b[key]) + " but labelled differently (generator mistake)"
        elif key in dups:
            status, why = "left out", "exact copy of another document of the same type in this bundle"
        else:
            status, why = "for annotators", ""
        d["status"] = status
        rows.append(dict(family=d["family"], document_type=d["document_type"], bundle_id=d["bundle_id"],
                         document_id=d["document_id"], n_pages=d["n_pages"], scan=d["scan"], status=status, reason=why,
                         file="" if status != "for annotators" else
                         f'{FAM_DIR[d["family"]]}/{d["document_type"]}/{d["bundle_id"]}_{d["document_id"]}.pdf'))
        if status == "for annotators":
            write_doc_pdf(pdfs[d["bundle_id"]], d["pages"], out / rows[-1]["file"])

    for (fam, t), grp in itertools.groupby(sorted([d for d in docs if d["status"] == "for annotators"],
                                                  key=lambda d: (d["family"], d["document_type"], d["bundle_id"])),
                                           key=lambda d: (d["family"], d["document_type"])):
        grp = list(grp)
        cells = [(pdfs[d["bundle_id"]], d["pages"][0], f'{d["bundle_id"]} {d["document_id"]}  ({d["n_pages"]} p., {d["scan"]})') for d in grp]
        sheet(cells, out / "0_overview" / f"{FAM_DIR[fam][0]}_{fam}__{t}.pdf", 2, 1, f"{t}: page 1 of all {len(grp)} documents")

    for x, y, ham in pairs:
        sheet([(pdfs[x["bundle_id"]], x["pages"][0], f'{x["document_id"]}  labelled {x["document_type"]}'),
               (pdfs[y["bundle_id"]], y["pages"][0], f'{y["document_id"]}  labelled {y["document_type"]}')],
              out / "9_left_out_identical" / f'{x["bundle_id"]}__{x["document_id"]}_vs_{y["document_id"]}.pdf', 2, 1,
              f'{x["bundle_id"]}: identical pages, different labels')

    with open(out / "index.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["family"], r["document_type"], r["status"], r["bundle_id"])))

    import collections
    c = collections.Counter((r["family"], r["document_type"], r["status"]) for r in rows)
    for k in sorted(c):
        print(*k, c[k], sep="\t")
    print("pairs:", [(x["bundle_id"], x["document_id"], y["document_id"], h) for x, y, h in pairs])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
