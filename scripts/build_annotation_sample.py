"""Pick the documents for the Deliverable 2 annotation task and prepare them for Label Studio.

Usage:
    python scripts/build_annotation_sample.py path/to/prepper_dataset_v1.zip

What it does:
  * uses only bundles from the 75 train/validation bundles (results/folds.json), so the
    15 test bundles stay untouched
  * picks 2 practice items, 5 pilot items and 22 main items (8 typical documents with a
    clear title, 12 look-alike documents, 2 easy control documents), and shows 2 of the
    look-alike documents twice under a different task id (repeat check)
  * renders every page as a JPEG and writes Label Studio task files with the pages
    embedded as images, so no file server is needed
  * writes the reference labels to a separate CSV that is never shown to annotators

Images and task files go to data/annotation/ (not committed, like all data).
The sample list and the reference labels go to annotation/sample/ (committed).
"""
import base64
import collections
import csv
import json
import random
import re
import sys
import zipfile
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
OUT_DATA = ROOT / "data" / "annotation"
OUT_REPO = ROOT / "annotation" / "sample"
SEED = 2026
DPI = 100

GROUP = {
    "eeg_report": "Test results", "video_eeg_monitoring_report": "Test results",
    "mri_brain_report": "Test results", "ct_head_report": "Test results",
    "lab_results_report": "Test results",
    "ed_note": "Visit notes", "outpatient_follow_up_note": "Visit notes",
    "neurology_consult_note": "Visit notes", "metabolic_consult_note": "Visit notes",
    "discharge_summary": "Letters", "follow_up_letter": "Letters", "mdt_summary": "Letters",
    "transition_letter": "Letters", "specialist_medication_review_letter": "Letters",
    "medication_plan": "Medication", "medication_reconciliation": "Medication",
    "rescue_medication_plan": "Medication", "pharmacist_consult_note": "Medication",
    "school_letter_or_care_plan": "School and care", "seizure_action_plan_form": "School and care",
    "training_note": "School and care", "care_plan_summary": "School and care",
}

# a clear title or subject line that a person can see on page 1
TITLE = {
    "eeg_report": r"eeg-befund", "mri_brain_report": r"mrt-befund",
    "discharge_summary": r"betreff\W{0,3}entlassungsbericht",
    "follow_up_letter": r"betreff\W{0,3}verlaufsbericht",
    "mdt_summary": r"betreff\W{0,3}mdt summary",
    "specialist_medication_review_letter": r"betreff\W{0,3}fach",
    "rescue_medication_plan": r"rescue medication plan",
    "seizure_action_plan_form": r"seizure action plan form",
    "transition_letter": r"betreff\W{0,3}transitionsbericht",
}

# how many documents of each kind we want
TYPICAL = ["eeg_report", "mri_brain_report", "discharge_summary", "follow_up_letter",
           "mdt_summary", "specialist_medication_review_letter", "rescue_medication_plan",
           "transition_letter"]
LOOKALIKE = {"medication_plan": 3, "medication_reconciliation": 2, "pharmacist_consult_note": 1,
             "school_letter_or_care_plan": 2, "training_note": 2, "seizure_action_plan_form": 1,
             "care_plan_summary": 1}
CONTROL = ["follow_up_letter", "specialist_medication_review_letter"]
PILOT = ["discharge_summary", "medication_plan", "training_note", "outpatient_follow_up_note",
         "neurology_consult_note"]
PRACTICE = ["follow_up_letter", "ed_note"]


def load(zip_path):
    z = zipfile.ZipFile(zip_path)
    folds = json.loads((ROOT / "results" / "folds.json").read_text())
    docs = []
    for name in sorted(z.namelist()):
        if not name.endswith("annotation.json"):
            continue
        a = json.loads(z.read(name))
        if a["bundle_id"] not in folds:          # test bundle: never used
            continue
        prov = json.loads(z.read(f"prepper_dataset_v1/provenance/{a['bundle_id']}.json"))
        variant = {p["page_id"]: ((p.get("source_document_path") or "blank/").split("/")[-2:] + [""])[0]
                   for p in prov["pages"]}
        index = {p["page_id"]: p["index"] for p in a["pages"]}
        pdf = pymupdf.open(stream=z.read(name.replace("annotation.json", "source.pdf")), filetype="pdf")
        for d in a["documents"]:
            pids = [p if isinstance(p, str) else p["page_id"] for p in d["pages"]]
            first = pdf[index[pids[0]]].get_text().lower()
            t = d["document_type"]
            docs.append(dict(bundle_id=a["bundle_id"], document_id=d["document_id"], document_type=t,
                             group=GROUP[t], n_pages=len(pids), scan=variant.get(pids[0], ""),
                             titled=bool(TITLE.get(t) and re.search(TITLE[t], first)),
                             pages=[index[p] for p in pids], pdf=pdf))
    return docs


def pick(docs, rng):
    used = set()

    def take(t, need_title=False, max_pages=6):
        # need_title: only digital documents where we could check that the title is really there
        base = [d for d in docs if d["document_type"] == t and d["document_id"] + d["bundle_id"] not in used
                and (not need_title or d["titled"] or (t not in TITLE and d["scan"] == "clean_digital"))]
        pool = [d for d in base if d["n_pages"] <= max_pages] or base
        d = rng.choice(pool)
        used.add(d["document_id"] + d["bundle_id"])
        return d

    chosen = []
    for t in PRACTICE:
        chosen.append(("practice", take(t, need_title=True)))
    for t in PILOT:
        chosen.append(("pilot", take(t)))
    for t in TYPICAL:
        chosen.append(("typical", take(t, need_title=True)))
    for t, n in LOOKALIKE.items():
        for _ in range(n):
            chosen.append(("lookalike", take(t)))
    for t in CONTROL:
        chosen.append(("control", take(t, need_title=True, max_pages=3)))
    return chosen


def page_images(d, folder):
    folder.mkdir(parents=True, exist_ok=True)
    uris = []
    for k, i in enumerate(d["pages"], 1):
        pix = d["pdf"][i].get_pixmap(dpi=DPI)
        jpg = pix.tobytes("jpeg", jpg_quality=70)
        (folder / f"page_{k}.jpg").write_bytes(jpg)
        uris.append("data:image/jpeg;base64," + base64.b64encode(jpg).decode())
    return uris


def main(zip_path):
    rng = random.Random(SEED)
    chosen = pick(load(zip_path), rng)
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    OUT_REPO.mkdir(parents=True, exist_ok=True)

    tasks = collections.defaultdict(list)
    rows = []
    n = collections.Counter()
    main_items = []
    for role, d in chosen:
        uris = page_images(d, OUT_DATA / "images" / f"{d['bundle_id']}_{d['document_id']}")
        rec = dict(item_id="", role=role, bundle_id=d["bundle_id"], document_id=d["document_id"],
                   document_type=d["document_type"], group=d["group"], n_pages=d["n_pages"],
                   scan=d["scan"], titled=d["titled"], repeat_of="")
        if role in ("practice", "pilot"):
            n[role] += 1
            rec["item_id"] = f"{role}_{n[role]:02d}"
            rows.append(rec)
            tasks[role].append({"data": {"item_id": rec["item_id"], "pages": uris}})
        else:
            main_items.append([rec, uris])

    # repeat check: two look-alike documents appear a second time
    for rec, uris in rng.sample([x for x in main_items if x[0]["role"] == "lookalike"], 2):
        main_items.append([{**rec, "role": "repeat", "repeat_of": rec}, uris])

    # random order, so look-alikes are not next to each other; ids are given after shuffling,
    # so the number of an item says nothing about its role
    rng.shuffle(main_items)
    for k, (rec, uris) in enumerate(main_items, 1):
        rec["item_id"] = f"item_{k:02d}"
    for rec, uris in main_items:
        if rec["role"] == "repeat":
            rec["repeat_of"] = rec["repeat_of"]["item_id"]
        rows.append(rec)
        tasks["main"].append({"data": {"item_id": rec["item_id"], "pages": uris}})

    for name, lst in tasks.items():
        (OUT_DATA / f"tasks_{name}.json").write_text(json.dumps(lst))
    with open(OUT_REPO / "reference_labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(collections.Counter(r["role"] for r in rows))
    for name, lst in tasks.items():
        size = (OUT_DATA / f"tasks_{name}.json").stat().st_size / 1e6
        print(f"tasks_{name}.json: {len(lst)} tasks, {size:.1f} MB")


if __name__ == "__main__":
    main(sys.argv[1])
