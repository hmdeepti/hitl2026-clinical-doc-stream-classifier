# Deliverable 2: why untitled look-alike documents cannot be classified, and what goes into the annotation guide

Date: 19 December 2026. Analysis run by Goutam on the yourAI cluster (script and full output: `~/gd_analysis/untitled_analysis.py` and `untitled_analysis.txt` in Goutam's cluster home, outside the project folder). Data: the 75 train + validation bundles, 368 documents (the 15 test bundles were not used). Model predictions: `results/oof_predictions_best.csv` (82.9 % accuracy, macro-F1 0.737).

## 1. The question

After removing the Kind B pairs (identical pages with different labels) and fixing the titled look-alikes with rules (Kind A), the model still makes mistakes. The pilot showed that humans struggle with the same documents. We wanted to know: **when a document has no title, is there anything else on the page, or around it, that tells the exact type?** If yes, it should go into the annotation guide. If no, "Can't decide" is the honest answer and the problem is the synthetic data.

## 2. Where the remaining errors are

| Group | Documents | Model accuracy |
|---|---|---|
| School family, titled (rule fires) | 19 | 100 % |
| School family, untitled | 64 | 53 % |
| Medication family (no title rule fires) | 56 | 50 % |
| Letters family (almost all have a Betreff line) | 78 | 100 % |
| All other types | 151 | 97 % |

**58 of the 63 remaining errors are untitled school or medication documents.** Wherever a title or Betreff rule fires, the model is right every time.

## 3. What we checked and how

| Check | How | Result |
|---|---|---|
| A. Do medication documents have a title we never used? | Listed the lines at the top of page 1 for all 56 medication documents | Only **3** (all "Rescue medication plan", 3 of 11 rescue plans) have a title line. Plans, reconciliations and pharmacist notes never do. A title rule would fix at most 3 documents. |
| B. Words that separate the types | For each type: words and phrases present in at least 60 % of that type's documents and at most 10 % of the family's other types | **School: none** (all 83 documents and the 64 untitled ones). **Medication:** only rescue medication plans mention "rescue meds, underuse / misuse" (64 % vs 9 %). Care plan summaries (only 3 untitled) talk about transfer to adult care. |
| B. Section headings | Share of each type's documents containing each section heading | **Medication: all four types have the same 8 sections in 100 % of documents.** School: all four types share Kontext, Empfehlungen, Ansprechpartner and Risiko- und Beratungskontext. Two differences, see Section 4. |
| C. Information outside the page | For position in the bundle, relative position (first / middle / last), number of pages, scan quality, patient group, clinic, doctor, number of documents in the bundle, and other family documents in the bundle: predicted the type from the most common type per value, learned on 4 folds and tested on the 5th | Nothing beats guessing the most common type, except one weak signal: in the school family, seizure action plans are often the last document (47 % vs 38 % baseline). Medication: nothing. |
| D. Hidden near-copies across patients (gap in the earlier Kind B check, which only compared documents of the same patient) | Compared every pair of untitled documents across all patients by text (TF-IDF cosine and word overlap): 2,016 school pairs, 1,540 medication pairs | **0 near-identical pairs with different labels between different patients.** The only near-identical medication pairs (5) are within the same patient: the known Kind B pairs, already left out of annotation. |
| D. Is the type in the text at all? | Average similarity of same-type pairs vs different-type pairs; and whether the most similar document of another patient has the same type | **Different types are as similar as the same type** (school 0.24 vs 0.23, medication 0.19 vs 0.18). The most similar document has the same type only **42 % (school)** and **41 % (medication)** of the time, which is chance level (baselines 38 % and 54 %). |

## 4. Conclusion

Without a title, the type information is almost entirely absent from the document. The synthetic generator uses one template per family, fills it with the patient's story (diagnosis, comorbidities, recommendations), and states the type only in the title. This is why the model is at chance level on untitled documents, why human annotators struggle in the same way, and why two pages with the same layout (pilot_03 and pilot_05) carry different reference types. It is a property of the synthetic data, not a modelling or annotation failure. In a real hospital the content would differ (a seizure action plan says what to do during a seizure; a training note records who was trained; a reconciliation sets an old list next to a new one).

## 5. What goes into the annotation guide (only these two findings)

Only two findings are reliable enough for annotators. Both only **rule out** one type; they never decide a type on their own.

| Finding | Evidence |
|---|---|
| **1. A Betreuungsperson (carer) panel means: not a seizure action plan form.** | 0 of 26 seizure action plan forms have the panel (other school types: 24–38 %). |
| **2. No patient data grid (PATIENTENDATEN) means: not a seizure action plan form.** | 26 of 26 seizure action plan forms have the grid (other school types: 62–76 %). |

### Exact text to add

**In the annotation guide (school and care family section), as a bold note:**

> **When there is no title: two things to check.**
> **1. If the page has a large BETREUUNGSPERSON (carer) panel, it is NOT a seizure action plan form.**
> **2. If the page has NO patient data grid (PATIENTENDATEN box), it is NOT a seizure action plan form.**
> These clues only rule out the seizure action plan form. They do not tell you which of the other types it is. If more than one type is still possible, choose "Can't decide between types" and tick the possible ones.

**In the yellow reminder box on the Label Studio screen (one line):**

> **No title? Carer panel or no patient grid = not a seizure action plan form.**

### Disclaimer for the report ("What we changed after the pilot")

> These two hints come from a data analysis of the labelled training and validation documents, the same pool the main-round documents are drawn from. Part of any improvement in the main round may therefore come from fitting the guide to this data. They are also likely to be properties of the synthetic generator and may not carry over to real hospital documents. They do not resolve the hardest cases: pilot_03 and pilot_05 both have the grid and no carer panel, so they remain "Can't decide" between seizure action plan form and training note.

## 6. Findings deliberately NOT added to the guide

| Finding | Why not |
|---|---|
| "Rescue meds / misuse" text points to rescue medication plan | Only a tendency (64 % vs 9 %); as a rule it would cause errors. |
| Seizure action plans are often the last document in a bundle | Too weak (47 % vs 38 %), and annotators see one document at a time. |
| "One current medicine list means medication plan, not reconciliation" | Not supported by the data: all medication types contain the same "Änderungen der Medikation" section in 100 % of documents. It was expert reasoning, not a measured result. |
| Title rule for medication documents | Only 3 documents have a medication title, and the guide's golden rule "the title decides" already covers them. |
| Care plan summary is about transfer to adult care | Only 3 untitled documents; too few to trust. |

## 7. One-paragraph summary for the professor

After removing the Kind B duplicates and fixing the titled look-alikes with rules, almost all remaining errors (58 of 63) are untitled school and medication documents, where the model is at chance level and human annotators struggle in the same way. We checked whether anything other than the title separates the types: words, section headings, title lines, position in the bundle, page count, clinic, doctor, and near-copies across all patients. Different types are as similar to each other as documents of the same type, and the nearest neighbour has the right type only at chance level. Without a title, the type information is not in the document. This is a property of the synthetic generator. We therefore keep "Can't decide" for these documents and route them to a human, and we add only two exclusion hints to the guide (carer panel or no patient grid means not a seizure action plan form), clearly marked as data-derived.
