# How the annotation samples were chosen

The correct answers in this folder are never shown to annotators.

## Pilot (`pilot_v2_reference.csv`, Label Studio project 32)

Five documents chosen by hand to test the guide: one easy warm-up with a Betreff line, three untitled look-alikes, and one outpatient note. pilot_05 is an untitled training note with the layout of a seizure action plan form; it is in the pilot on purpose to see whether people fall for it.

## Main round (`main_reference.csv`, Label Studio project 34)

The main round was rebuilt after the pilot (reasons in [../pilot_to_main_changes.md](../pilot_to_main_changes.md)).

**Pool.** The 172 training and validation documents of the three families that are left after removing the 20 identical pairs (Kind B). We also removed the 5 pilot documents, the 6 documents whose crops appear in the guide, and documents longer than 4 pages. After the pilot we also removed untitled documents where neither of the two hints applies, because the type cannot be found on the page.

**Title.** A document counts as titled when it has a title box or a Betreff line on page 1. For the school family we used the documents where our title rule fires; no medication document in the pool has a title line.

**Hints.** A document counts as "hint applies" when its OCR text contains BETREUUNGSPERSON (carer panel) or does not contain PATIENTENDATEN (patient data grid). All 8 hint documents in the sample have both: a carer panel and no grid.

**The 25 documents.**

| Group | Documents | Types |
|---|---|---|
| Letters and visit notes, title or Betreff | 8 | follow-up letter (5), outpatient follow-up note (2), MDT summary (1) |
| School and care with a title | 9 | seizure action plan form (3), training note (3), school letter or care plan (2), care plan summary (1) |
| School and care without a title, hint applies | 8 | school letter or care plan (4), training note (3), care plan summary (1) |

**Control documents.** main_02 (a follow-up letter) and main_07 (a school letter or care plan): an obvious title and the model is right and sure. An annotator who gets these wrong probably did not read the guide.

**Model predictions and suggestions.** Each document has the out-of-fold prediction of our best system (`results/oof_predictions_best.csv`): the document was predicted by a model that never saw it in training. On the main screen the suggestion is shown only when the model's confidence is at least 0.6 (threshold X). That is the case for 7 documents, and all 7 suggestions are correct. The other 18 show "No suggestion available." The model is wrong on 5 of the 25 documents, all of them below the threshold.

**One project for everyone.** All three annotators label all 25 documents in project 34 (link: https://labelstudio.marcosbaez.com/projects/34/). Project 33 (on your own) and the half A / half B split were planned for a crossover comparison but are not used; the `half` column in the answer key is kept only for reference. The order is shuffled (seed 7).

**Columns in `main_reference.csv`.** `group`, `role` (control or test), `document_type` (reference), `expected_answer` (the exact type, or "can't decide, seizure action plan form not ticked" for hint documents), `has_title`, `has_carer_panel`, `has_patient_grid`, `model_pred`, `model_conf`, `model_margin`, `suggestion_shown` and the exact `suggestion_text` shown on screen.
