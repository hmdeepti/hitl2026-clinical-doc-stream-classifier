# Annotation Specification: What Kind of Clinical Document Is This?

**Project:** Clinical Document Stream Classifier
**Team:** Deepti Hegde Mahabaleshwar and Goutam Ravi Dubashi
**Deliverable 2:** Human Annotation and Quality Evaluation

We followed the Annotation Design Canvas from Lab 06, so the sections below have the same numbers as the canvas. This is version 2 of the task. Version 1 asked people to choose between all 22 document types; after a first test run and a talk with Dr. Baez we narrowed it down, as explained in "How the task changed" at the end. The guide that annotators read is [annotation_guidelines.pdf](annotation_guidelines.pdf) (two pages).

---

## Part 1: What are we asking people to judge?

### 1. Application goal and what we need from people

A hospital often receives a patient's paperwork as one long PDF with many documents inside. Our system sorts every document into a document type, so that it ends up in the right place in the patient record. Our best model reaches 84.0 % accuracy (macro-F1 0.771) in cross-validation, and most of its mistakes fall into three families of documents that look almost the same: medication documents, school and care documents, and letters and visit notes. In our project plan these are exactly the documents that the system should not sort on its own but send to a person.

So we ask people only about these three families. For each document we need the family, the exact type, how sure they are, and, when they cannot decide, which types are still possible and why. This tells us whether trained non-experts can do the job the model fails at, and which documents are hard even for people.

### 2. What we mean by "document type"

The document type is the kind of document, recognised by its title, its subject line ("Betreff"), its section headings and its layout. It is not the patient's illness. Two documents can describe the same seizure and still be two different types.

### 3. What one annotation is about

One annotation covers one whole document with all of its pages (usually one to four). The type belongs to the document, not to a single page: the second page of a letter usually has no title at all, so asking about single pages would create disagreement that has nothing to do with the document. We do not ask where one document ends and the next begins; that is a different task.

### 4. What the annotator can answer

The decision is split into two steps, as suggested in the lecture on task decomposition. First the family, then the exact type inside that family.

| Family | Document types |
|---|---|
| Letters and visit notes | follow-up letter, MDT summary, outpatient follow-up note |
| Medication | medication plan, medication reconciliation, rescue medication plan |
| School and care | seizure action plan form, training note, school letter or care plan, care plan summary |

That is 10 types. The pharmacist consult note belongs to the medication family as well, but all four of its documents in our training data are identical copies of other documents (see section 5), so none were left to show.

Besides the types, the annotator has these answers:

* **"None of these / cannot tell the family"** at step 1, for an unreadable document or one that fits no family.
* **"Can't decide between types"** at step 2. When it is chosen, tick boxes open and the annotator marks every type that is still possible. A person who says "plan or reconciliation" has still told us something useful: the family was right, only the last step was impossible.
* **"Sure" or "Not sure".**
* **"Did anything make it hard?"**, a set of tick boxes: no title, two clues pointing to different types, a German word they did not understand, a bad scan, missing or mixed pages, or something else. If "something else" is ticked, a comment becomes required.
* **A free comment box.**

The Lab 06 examples showed that a comment box alone is not enough, because comments cannot be counted. With the tick boxes we can say, for example, how many of the hard documents were hard because they had no title.

### 5. Difficult cases and exceptions

**Documents without a title.** Medication plans, reconciliations and rescue plans share the same tables and the same headings. Without the title box nothing on the page tells them apart. The same holds for the four school and care types. Here we ask annotators not to guess but to choose "Can't decide between types" and tick the possible types. A wrong guess would look like a confident label; an honest "can't decide" shows where even an expert would need more information.

**Misleading sentences.** "Dieses Dokument betrifft ..." describes the patient's situation, not the document type, and the same wording appears in letters and in school documents. "Der Bezugskontakt war ..." names an event, not the type. An emergency medicine row ("Notfallmedikation", "Rescue plan") appears in ordinary medication plans too.

**Look-alike layout.** A grid of boxes under "PATIENTENDATEN" with signature fields is typical of the seizure action plan form, but some training notes have exactly the same layout. Without a title this is a "can't decide" case.

**Bad scans, blank or repeated pages.** Annotators use the zoom and rotate buttons. A blank page or a page that appears twice inside a document does not change its type.

**Documents we left out on purpose.** Among the look-alikes we found two kinds. In the first kind (we call it Kind A) the documents look similar but still differ, for example in the title box or the subject line. In the second kind (Kind B) two documents in the same bundle are pixel for pixel identical but carry different labels. Dr. Baez confirmed that Kind B is a mistake of the data generator, so no person could ever label those correctly. We left all 20 Kind B pairs out and only show Kind A documents. Of the 217 training documents in the three families, 172 remain for annotation and 45 were left out.

### 6. Examples that show where the boundaries are

A typical case is a letter whose first page says "Betreff: Verlaufsbericht". It is a follow-up letter. An MDT summary looks the same in every other way; only its Betreff line ("MDT summary") separates the two.

A counterexample is an outpatient follow-up note. It also comes from the neurology clinic and reads like a letter, but it has no Betreff line and no address box, and it starts with capital headings such as VORSTELLUNGSANLASS and ZWISCHENANAMNESE.

A borderline case is a training note without a title that has the PATIENTENDATEN grid and a signature field. It looks like a seizure action plan form. We expect people to disagree on it, and we put one such document into the pilot on purpose.

---

## Part 2: Who annotates, and how?

### 7. Who should annotate

The annotators are fellow students and friends: trained non-experts, not doctors, and most of them do not read German. In the main round we could not find enough outside annotators in time, so the two of us labelled the documents as well, each on our own, together with one outside annotator (see the limitations in the quality notebook). We think this is realistic, because in a hospital this sorting is done by documentation staff and the type depends on form, not on medical knowledge. To bring them close to an expert, the two-page guide gives one or two unique clues per type, pictures of the clues, and the meaning of every German word they need. We wrote these clues by comparing the titles, headings and layout of every type with the other types of its family.

The pilot uses five annotators and the main round three. Neither of us annotates: we know the answers. Answers are stored under codes (A1, A2 and so on), not names.

### 8. How to decide, step by step

1. Look at the top of page 1. If there is a title box or a Betreff line that names the type, that is the answer, whatever the rest of the document says.
2. Without a title, decide the family from the look of the page: mostly tables of medicines means Medication; a child, a carer panel, school fields and Ja / Nein tick boxes means School and care; running text from the clinic in sections means Letters and visit notes.
3. Inside Letters and visit notes the Betreff line decides: "Verlaufsbericht" is a follow-up letter, "MDT summary" an MDT summary, and no Betreff and no address box an outpatient follow-up note.
4. Inside Medication or School and care without a title, use the hints in the guide (for example: a big BETREUUNGSPERSON panel is never a seizure action plan form). If two or more types are still possible, choose "Can't decide" and tick them.
5. Never decide from a single word in the text.

### 9. What we show, what we hide, and responsibility

The annotator sees all pages of one document as images, with zoom and rotate buttons. We hide the label from the dataset, the other annotators' answers and the position of the document in the patient's bundle. The model's prediction is hidden in the on-your-own version and shown only in the model-assisted version (see [model_assisted_annotation.md](model_assisted_annotation.md)), because the lecture showed that a visible prediction can steer people towards it.

Every document screen carries the same reminder box:

* The title box or the Betreff line on page 1 decides the type.
* Look at all pages before you answer. Decide from the title and the layout, never from one word in the text.
* Work on your own, using only the guide.
* "Not sure" or "can't decide" is an allowed, useful answer. Please don't guess.
* You do not need to know German or medicine; follow the guide.
* Stuck for more than two minutes? Choose "Can't decide" and move on.
* Do not use Google Translate or AI tools.
* Your answers are saved under a code, not your name. You can stop at any time.
* The documents are made up. Do not write personal details in comments.

Our data is synthetic, so there are no real patients in it. We still treat it like clinical data: we upload only the documents needed for this task, and only to the course Label Studio server. With real hospital data this would not be acceptable without pseudonymising the documents first, because in the free version of Label Studio every user on the server can see every project.

### 10. What the annotation screen looks like

The pages of the document fill the left side, with arrows to move between pages. On the right, from top to bottom: the reminder box, a fold-out "Picture guide" with the example clues, step 1 (family), step 2 (type, appearing only for the chosen family), the "can't decide" tick boxes when needed, "sure / not sure", the "what made it hard" tick boxes, and the comment box. The full guide opens with the Instructions button. In the main round the same screen has one extra blue box above the questions: the model's suggestion when its confidence is at least 0.6, otherwise "No suggestion available." The annotator always answers the questions themselves.

Following Lab 06, all annotators work in the same Label Studio project. The setting "annotations per task" (the professor's `configure_lstudio.py` script changes the same setting) makes every document stay open until the planned number of people have answered it. Data Manager tabs give each annotator their own batch in the main round.

### 11. The pilot and the main round

**Pilot** (Label Studio project 32). Five documents, five annotators each:

| Item | Document | Why it is in the pilot |
|---|---|---|
| pilot_01 | follow-up letter with a Betreff line | easy warm-up; tests the golden rule |
| pilot_02 | medication plan without a title | should lead to "can't decide" |
| pilot_03 | seizure action plan form without a title | tests the grid and signature hint |
| pilot_04 | outpatient follow-up note | no Betreff; tests the letters rule |
| pilot_05 | training note without a title that looks like a seizure action plan form | tests whether people fall for the look-alike |

The correct answers are kept in [sample/pilot_v2_reference.csv](sample/pilot_v2_reference.csv) and are never shown. We look at where people disagree, how often they choose "not sure" or "can't decide", what they tick under "what made it hard", what they write, and how long each document takes. What we learn goes into the main round.

**Main round** (one shared project, 34). 25 documents, three annotators each. The main round was rebuilt after the pilot (see below and [pilot_to_main_changes.md](pilot_to_main_changes.md)):

* 8 letters and visit notes and 9 school and care documents that have a title or Betreff line;
* 8 untitled school and care documents where one of the two new hints applies (carer panel, or no patient data grid); the expected answer is "can't decide" with the seizure action plan form not ticked;
* two of the titled documents are control documents with an obvious title, as our quality check: someone who gets these wrong probably did not read the guide.

All three annotators label all 25 documents on the same screen. The model's suggestion is shown only when its confidence is at least 0.6 (7 documents); on the other 18 the box says "No suggestion available." (details in [model_assisted_annotation.md](model_assisted_annotation.md)).

**Effort.** With the formula from the lecture: the pilot was planned as 5 documents times 5 people times about one minute; the pilot showed a median of about two minutes, so the main round is 25 documents times 3 people times about two minutes, about two and a half hours in total (about 50 minutes per person), plus five minutes per person for reading the guide.

---

## How the task changed

**From version 1 to version 2 (before the pilot).** Version 1 asked for one of 22 types in five groups and was tried once by one of us as a test run (the answers are kept in [results/pilot_v1_test_run.csv](results/pilot_v1_test_run.csv)). Since that person knew the answers, it showed us nothing about the difficulty, but it showed that the task was long and that most types are easy because of their title. After talking with Dr. Baez we changed:

* only the three look-alike families, 10 types instead of 22;
* Kind B documents (identical pages with different labels) left out;
* a two-page expert guide with pictures and a German word list, written for people without German or medical knowledge;
* "Can't decide between types" with tick boxes instead of "give your best guess";
* "What made it hard" tick boxes, and a required comment for "something else";
* the reminder box, the picture guide, and zoom and rotate buttons;
* a model-assisted version for the main round.

While choosing the pilot documents we also found that our first rule for untitled school documents ("grid and signature means seizure action plan form") was wrong for some training notes, so we weakened it to a hint.

**What we changed after the pilot.** The full reasoning and numbers are in [pilot_to_main_changes.md](pilot_to_main_changes.md). In short, the pilot (five annotators) showed that people agree on the family but not on the type of untitled look-alikes: three of five independently answered "can't decide: seizure action plan form or training note" for both pilot_03 and pilot_05. A follow-up data analysis ([untitled_lookalike_analysis.md](untitled_lookalike_analysis.md)) confirmed that without a title the type is not in the document, apart from two hints that rule out the seizure action plan form. We changed:

* the guide and the reminder box: a bold box with the two hints (carer panel, or no patient data grid, means not a seizure action plan form), marked as data-derived;
* the guide: one line that "Versorgungspfad: Stationär" does not make an outpatient note a discharge letter (three people were confused by it);
* the time estimate from one to two minutes per document, and a new answer "Nothing, it was easy" under "What made it hard?";
* the main-round sample: untitled documents where neither hint applies are left out, like the identical pairs, because their type cannot be found on the page; this removes the medication family from the main round;
* the model-assisted screen: the suggestion is shown only when the model's confidence is at least 0.6 (threshold X, from the model's out-of-fold predictions: 90 % right above 0.6, 69 % below).

The two hints come from the same labelled pool as the main-round documents and are probably properties of the synthetic generator, so part of any improvement may come from fitting the guide to this data. The main round is easier than the pilot on purpose; we report its accuracy as "how well people do when the information is on the page".
