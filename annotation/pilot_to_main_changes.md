# From the pilot to the main round: what we learned and what we changed

The pilot was there to test the guide, the screen and the task before the main round. This file explains what the pilot showed, what our follow-up data analysis found, and every change we made for the main round because of it.

## 1. The pilot

Label Studio project 32, five documents, five annotators (P1 to P5). The documents were chosen to be hard: four of the five have no title, and two (pilot_03 and pilot_05) look the same but have different reference types. The answers are in [results/pilot_v2_answers.csv](results/pilot_v2_answers.csv), the reference in [sample/pilot_v2_reference.csv](sample/pilot_v2_reference.csv).

### Results

| Item | Document | Family right | Type right | Right or honest "can't decide" |
|---|---|---|---|---|
| pilot_01 | follow-up letter with Betreff line | 4 of 5 | 4 of 5 | 4 of 5 |
| pilot_02 | medication plan, no title | 4 of 5 | 3 of 5 | 4 of 5 |
| pilot_03 | seizure action plan form, no title | 4 of 5 | 0 of 5 | 3 of 5 |
| pilot_04 | outpatient follow-up note | 5 of 5 | 4 of 5 | 4 of 5 |
| pilot_05 | training note, no title | 5 of 5 | 0 of 5 | 3 of 5 |

"Honest can't decide" means the person chose "Can't decide between types" and the correct type was among the ones they ticked. The guide asks for this when the page does not show the type, so we count it as acceptable.

| | All 5 annotators | Without P3 |
|---|---|---|
| Agreement on the family (Fleiss' kappa) | 0.64 | 1.00 |
| Agreement on the type (Fleiss' kappa) | 0.29 | 0.61 |

Median time per document: 136 seconds.

### What the pilot showed

1. **The family is easy, the exact type is not.** Without P3 everybody agreed on the family for every document. The disagreements are all inside a family.
2. **The disagreements are exactly the untitled look-alikes.** Nobody got the type of pilot_03 or pilot_05 right by choosing one type. Three of five people independently chose "can't decide: seizure action plan form or training note" for both. They saw what the data analysis later confirmed: these two pages cannot be told apart.
3. **The "can't decide" option works.** All seven "can't decide" answers were marked "not sure", and the correct type was always among the ticked ones. People used it as intended instead of guessing.
4. **The control document works as a quality check.** P3 answered "medication" for the titled warm-up letter and had the wrong family on three of five documents. We report P3 but leave P3 out of the agreement numbers above (second column).
5. **A new confusion we did not expect.** On pilot_04 (outpatient follow-up note), three people ticked "conflicting clues". In their comments they explained that the header says "Versorgungspfad: Stationär" (inpatient) and the history mentions a discharge, which made them think of a discharge letter.
6. **The rescue plan confusion we expected did not happen.** We thought the Diazepam "Rescue plan" line would push people to "rescue medication plan" on pilot_02. People mentioned it in comments but nobody chose it.
7. **The task takes longer than we said.** The guide said about one minute per document; the median was more than two minutes.
8. **A missing answer option.** One person ticked "Something else" and wrote "Easy", because "What made it hard?" had no option for "nothing".

## 2. The follow-up data analysis

The pilot raised a question: when a document has no title, is there anything else on the page that tells the type? Goutam ran an analysis on the 368 training and validation documents to answer it (full text: [untitled_lookalike_analysis.md](untitled_lookalike_analysis.md)). In short:

* 58 of the model's 63 remaining errors are untitled school or medication documents. Wherever a title or Betreff rule fires, the model is right every time.
* Words, section headings, position in the bundle, page count, clinic and doctor do not separate the types. Different types are as similar to each other as documents of the same type.
* **Without a title, the type is not in the document.** The synthetic generator uses one template per family and writes the type only in the title. This is a property of the data, not a failure of the model or of the annotators.
* Only two findings are reliable enough for annotators, and both only rule out one type:
  * a large BETREUUNGSPERSON (carer) panel means: not a seizure action plan form (0 of 26 seizure action plans have it);
  * no patient data grid (PATIENTENDATEN) means: not a seizure action plan form (26 of 26 seizure action plans have it).

## 3. What we changed for the main round

### The guide and the screen

| Change | Why (evidence) |
|---|---|
| A bold box in the school section: "When there is no title, check two things: a carer panel, or no patient data grid, means not a seizure action plan form. Tick the types that are still possible." | Data analysis, section 2 |
| A bold line in the yellow reminder box on the screen with the same two hints | Same; annotators see it on every document |
| One line for outpatient notes: "A header Versorgungspfad: Stationär or a hospital stay in the history does not make it a discharge letter." | Pilot finding 5 |
| "About two minutes per document" instead of one; the two-minute rule on the screen became three minutes | Pilot finding 7 |
| New answer "Nothing, it was easy" under "What made it hard?" | Pilot finding 8 |

### Which documents go into the main round

The pilot and the data analysis show that for untitled documents where no hint applies, neither people nor the model can find the type: the reference label cannot be recovered from the page. Asking people to label them would measure guessing, not annotation quality. We therefore treat them like the identical pairs (Kind B) we had already left out:

* **Left out:** untitled documents where neither hint applies. This removes all untitled medication documents (no medication document in our pool has a title line, and neither hint applies to medication, so the medication family drops out of the main round), and untitled school documents with the patient grid and no carer panel.
* **Kept:** documents with a title or Betreff line, and untitled school documents where a hint applies (carer panel or no grid). For those, the expected answer is "can't decide" with the seizure action plan form not ticked; this tests whether people use the new hint.

The main round (one shared Label Studio project, 34, for all three annotators) now has 25 documents:

| Group | Documents | Expected answer |
|---|---|---|
| Letters and visit notes (title or Betreff line) | 8 | the exact type |
| School and care with a title | 9 | the exact type |
| School and care without a title, hint applies | 8 | "can't decide", seizure action plan form not ticked |

Two of them are control documents (an obvious follow-up letter and an obvious school letter). Details and the answer key: [sample/README.md](sample/README.md) and [sample/main_reference.csv](sample/main_reference.csv).

**What this means for the results.** The main round is easier than the pilot on purpose. Its accuracy shows how well people do when the information is on the page; it does not show that untitled look-alikes became solvable. We report this next to the main-round numbers.

### The model's suggestion: confidence threshold X

In the pilot plan the model-assisted screen showed the model's top choice for every document. On these families the model is often unsure, and a suggestion that is wrong half of the time can mislead people. We therefore set a threshold before the main round, using the model's out-of-fold predictions for the three families (217 documents, each with a model confidence and a reference label):

| Model confidence | Documents | Model right |
|---|---|---|
| 0.5 or more | 97 | 83 % |
| 0.6 or more | 42 | 90 % |
| 0.7 or more | 16 | 94 % |
| below 0.6 | 175 | 69 % |

**Why 0.6 and not 0.5 or 0.7.** At 0.5 about one suggestion in six would be wrong (83 % right), and a wrong suggestion can pull people towards a wrong answer. At 0.7 the suggestions are slightly better (94 %), but only 16 of 217 documents would get one, so the suggestion would hardly ever appear. 0.6 is the balance: 9 in 10 suggestions are right, and still about one document in five gets one.

**X = 0.6.** On the model-assisted screen the suggestion is shown only when the model's confidence is at least 0.6. Below that the box says only "No suggestion available." The questions are the same as in the pilot in both cases; the person always answers them. In the main round 7 of the 25 documents get a suggestion, and all 7 suggestions are correct.

We also simplified the setup: instead of two projects (half on your own, half with suggestions), all three annotators label all 25 documents in one project, and the threshold alone decides where a suggestion appears. This is simpler for the annotators.

After the main round we check X against the people's answers: how often people agreed with the model above and below 0.6, and whether a different X would have been better.

## 4. Limitations of these changes

* The two hints come from the same labelled pool that the main-round documents are drawn from. Part of any improvement in the main round may come from fitting the guide to this data.
* The hints are probably properties of the synthetic generator and may not carry over to real hospital documents.
* The hints do not solve the hardest cases: pilot_03 and pilot_05 both have the grid and no carer panel, so they remain "can't decide".
* The threshold X was chosen on out-of-fold predictions of 217 documents; with 42 documents above it, 90 % is an estimate with real uncertainty.
* The pilot had five annotators and five documents. Its numbers are counts, not stable percentages.
