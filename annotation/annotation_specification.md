# Annotation Specification: What Kind of Clinical Document Is This?

**Project:** Clinical Document Stream Classifier
**Team:** Deepti Hegde Mahabaleshwar and Goutam Ravi Dubashi
**Deliverable 2:** Human Annotation and Quality Evaluation

The sections follow the Annotation Design Canvas from Lab 06 and have the same numbers. A two-page summary is in [annotation_design_canvas.pdf](annotation_design_canvas.pdf), and the guide the annotators read is [annotation_guidelines.pdf](annotation_guidelines.pdf).

---

## Part 1: What are we asking people to judge?

### 1. Application goal

A hospital often receives a patient's paperwork as one long PDF with many documents inside. Our system sorts every document into a type so that it ends up in the right place in the patient record. Our best model reaches 84.0 % accuracy (macro-F1 0.771), and most of its mistakes fall into three families of documents that look almost the same: medication, school and care, and letters and visit notes. These are the documents our system sends to a person.

So we ask people only about these three families. For each document we want the family, the exact type, how sure they are, and, when they cannot decide, which types are still possible.

### 2. Target concept

The document type is the kind of document, recognised by its title, its subject line ("Betreff"), its section headings and its layout. It is not the patient's illness: two documents can describe the same seizure and still be different types.

### 3. Annotation unit

One annotation covers one whole document with all its pages. The type belongs to the document, not to a page, because later pages usually have no title.

### 4. Labels

The decision has two steps: first the family, then the exact type inside it.

| Family | Document types |
|---|---|
| Letters and visit notes | follow-up letter, MDT summary, outpatient follow-up note |
| Medication | medication plan, medication reconciliation, rescue medication plan |
| School and care | seizure action plan form, training note, school letter or care plan, care plan summary |

Other answers:

* **"None of these / cannot tell the family"** for an unreadable document.
* **"Can't decide between types"**, with tick boxes for every type that is still possible.
* **"Sure" or "Not sure".**
* **"Did anything make it hard?"**: nothing, no title, conflicting clues, a German word, a bad scan, missing pages, or something else (which needs a comment).
* **A comment box.**

### 5. Difficult cases and exceptions

* **No title.** Without the title, the three medication types look the same, and so do the four school types. Annotators should choose "Can't decide" and tick the possible types instead of guessing.
* **Misleading sentences.** "Dieses Dokument betrifft ..." and "Der Bezugskontakt war ..." do not name the type. An emergency medicine row also appears in ordinary medication plans.
* **Look-alike layout.** The PATIENTENDATEN grid with signature fields belongs to the seizure action plan form, but some training notes have it too.
* **Bad scans, blank or repeated pages.** Use zoom and rotate. They do not change the type.
* **Left out on purpose.** 20 pairs of documents are identical but carry different labels, a mistake of the data generator confirmed by Dr. Baez. Nobody could label them correctly, so we left them out.

### 6. Examples

* **Typical:** page 1 says "Betreff: Verlaufsbericht", so it is a follow-up letter. An MDT summary differs only in its Betreff line.
* **Counterexample:** an outpatient follow-up note reads like a letter but has no Betreff line and no address box, and starts with VORSTELLUNGSANLASS.
* **Borderline:** an untitled training note with the PATIENTENDATEN grid looks like a seizure action plan form.

---

## Part 2: Who annotates, and how?

### 7. Annotators

Friends and colleagues: trained non-experts, not doctors, mostly without German. This is realistic, because in a hospital this sorting is done by documentation staff and the type depends on the form of the document, not on medical knowledge. The two-page guide gives one or two clues per type, pictures and a German word list.

The pilot had 5 annotators and the main round 3. Answers are stored under codes (P1 to P5, M1 to M3), not names.

### 8. Decision path

1. If page 1 has a title box or a Betreff line that names the type, that is the answer.
2. Without a title, decide the family from the look of the page: tables of medicines, a child with carer and school fields, or running text from the clinic.
3. In letters and visit notes the Betreff line decides; no Betreff and no address box means an outpatient follow-up note.
4. In medication or school documents without a title, use the hints in the guide. If two or more types are still possible, choose "Can't decide" and tick them.
5. Never decide from a single word in the text.

### 9. Context, bias and privacy

Annotators see all pages of one document with zoom and rotate. We hide the dataset label, the other annotators' answers and the position of the document in the bundle. In the main round the model's suggestion is shown only when its confidence is at least 0.6, so that a weak suggestion cannot steer people (see [model_assisted_annotation.md](model_assisted_annotation.md)).

A reminder box on every screen repeats the main rules: the title decides, look at all pages, work on your own, "not sure" and "can't decide" are allowed, no translation or AI tools, and the documents are made up.

The data is synthetic, so there are no real patients. We uploaded only the documents for this task, and only to the course Label Studio server.

### 10. Interface

The document pages are on the left. On the right are the reminder box, a fold-out picture guide, step 1 (family), step 2 (type, shown only for the chosen family), the "can't decide" tick boxes, "sure / not sure", "what made it hard" and the comment box. In the main round a blue box above step 1 shows the model's suggestion, or "No suggestion available." The configurations are in [label_studio/](label_studio/).

### 11. Pilot and main round

**Pilot** (Label Studio project 32): 5 documents, 5 annotators.

| Item | Document | What it tests |
|---|---|---|
| pilot_01 | follow-up letter with a Betreff line | the title rule (warm-up and control) |
| pilot_02 | medication plan without a title | "can't decide" |
| pilot_03 | seizure action plan form without a title | the grid hint |
| pilot_04 | outpatient follow-up note | the letters rule |
| pilot_05 | training note without a title that looks like pilot_03 | the look-alike trap |

**Main round** (Label Studio project 34): 25 documents, 3 annotators, everyone labels every document.

* 8 letters and 9 school documents with a title or Betreff line, two of them control documents;
* 8 untitled school documents where one of the two hints applies; the expected answer is "can't decide" without the seizure action plan form.

The sample and the reference labels are in [sample/](sample/).

**Effort:** 25 documents x 3 people x about 2 minutes, plus 5 minutes to read the guide.

---

## How the task changed

**Before the pilot.** Our first version asked for one of 22 types. After a talk with Dr. Baez we kept only the three look-alike families (10 types), left out the identical pairs, wrote the two-page guide, and added "Can't decide" and the "what made it hard" tick boxes.

**After the pilot.** The pilot showed that people agree on the family but not on the type of untitled look-alikes. Our data analysis ([untitled_lookalike_analysis.md](untitled_lookalike_analysis.md)) confirmed that without a title the type is not on the page, apart from two clues that rule out the seizure action plan form. We changed:

* the guide and the reminder box: a bold box with the two hints;
* the guide: "Versorgungspfad: Stationär" does not make an outpatient note a discharge letter;
* about two minutes per document instead of one, and a new answer "Nothing, it was easy";
* the main sample: untitled documents where no hint applies were left out, which also removed the medication family;
* the model's suggestion: shown only at a confidence of 0.6 or more.

The details and the evidence for each change are in [pilot_to_main_changes.md](pilot_to_main_changes.md).
