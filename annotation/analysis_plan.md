# Analysis plan for the pilot and the main round

We wrote this plan before seeing any pilot answers (section 5 was updated after the pilot, when the main round was rebuilt), so that we decide what counts as a problem before we know the results. With 5 annotators and 5 documents the pilot numbers are small, so we report counts ("4 of 5") rather than percentages.

## 1. How we score one answer

The guide tells people not to guess when a document has no title. So an answer can be:

| Level | Meaning | Counts as |
|---|---|---|
| Correct | the right type | correct |
| Honest "can't decide" | "Can't decide between types" with the right type among the ticked ones | acceptable, not an error |
| Soft error | the wrong type, but marked "Not sure" | error, but the person noticed the doubt |
| Hard error | the wrong type marked "Sure", the wrong family, or "can't decide" without the right type ticked | error |

We report a **strict accuracy** (only "correct") and a **lenient accuracy** ("correct" plus "honest can't decide").

## 2. What we accept and what we do not accept in the pilot

| Item | Correct type | We accept | We do not accept | Rule we check |
|---|---|---|---|---|
| pilot_01 | Follow-up letter | only the correct type | any other answer, including "can't decide" | the title is on page 1, so 5 of 5 should be right |
| pilot_02 | Medication plan | correct, or "can't decide" with medication plan ticked | "Sure" on reconciliation or rescue plan | no title in the medication family |
| pilot_03 | Seizure action plan form | correct, or "can't decide" with it ticked | "Sure" on training note or school letter | the grid with signatures |
| pilot_04 | Outpatient follow-up note | only the correct type | follow-up letter | no Betreff line means outpatient note |
| pilot_05 | Training note | "can't decide" with training note ticked, or correct | "Sure" on seizure action plan form | the trap: it looks like pilot_03 |

**Family:** every document should get the right family from at least 4 of 5 people. The family step should be easy even without German.

## 3. Where we expect confusion

1. **pilot_05 against pilot_03.** Both have the PATIENTENDATEN grid. We expect some people to answer "seizure action plan form" on pilot_05. If they do so while marked "Sure", the grid hint in the guide is still too strong.
2. **pilot_02, plan against reconciliation and rescue plan.** Without a title the three medication tables look alike. The "Notfallmedikation" row can push people towards the rescue plan.
3. **pilot_04 against follow-up letter.** An outpatient note reads like a letter. People who miss that the Betreff line is absent will pick follow-up letter.
4. **pilot_01 against MDT summary.** Only the Betreff line separates them. Page 2 has no title, so people who look only at a later page may hesitate.
5. **Interface problems.** People not turning pages, skipping step 2, never opening the picture guide, or overusing "can't decide" on titled documents.

## 4. What we change for the main round, depending on what we see

| If we see in the pilot | Then for the main round we |
|---|---|
| pilot_01 or pilot_04 wrong, or "can't decide" on them | make the letter rule clearer and repeat "the title decides; can't decide is only for documents without a title" |
| "Sure" on seizure action plan for pilot_05 by 2 or more people | add the training-note hint to the guide and the picture guide, and say plainly that without a title these two cannot be told apart |
| many "can't decide" answers with the right type ticked on 02, 03, 05 | keep the design: people follow the guide and are honest about what the page shows |
| rescue plan chosen for pilot_02 | add a line that a Notfallmedikation row alone does not make a rescue plan |
| wrong family from 2 or more people on one document | rewrite the family descriptions on page 1 of the guide |
| "German word" ticked often | add the missing words to the word list |
| median time above 3 minutes per document | shorten the guide and the reminders |
| comments about the screen (page arrows, zoom, picture guide not found) | move or relabel those elements |

Every change is written into "What we changed after the pilot" in annotation_specification.md, with the pilot evidence that led to it.

## 5. Main round analysis (for the quality notebook)

1. **Quality check with the control documents:** the two titled control documents should be right. An annotator who gets both wrong is reported and analysed separately.
2. **Accuracy against the reference:** strict and lenient, per group (letters, titled school, untitled school with a hint) and per type. For the hint documents, "correct" means "can't decide" without the seizure action plan form ticked.
3. **Agreement:** Fleiss' kappa between the 3 annotators, at family level and at type level. We expect high agreement on the family and lower agreement on the type.
4. **Disagreements:** a table of every document where the 3 annotators do not agree, with their answers, comments and "what made it hard" ticks.
5. **Aggregation:** majority vote (2 of 3). If there is no majority, or the majority is "can't decide", the document is marked "needs an expert". We compare the majority vote with the reference and with the model.
6. **People against the model:** on the 18 documents below the threshold (no suggestion shown), are people more accurate than the model?
7. **With and without a suggestion** (one shared project; 7 documents with a suggestion, 18 without):
   - accuracy and "can't decide" rate for both groups
   - time per document (lead time from Label Studio)
   - how often people's answer matches the suggestion
   - **threshold check:** how often people agree with the model above and below X = 0.6
8. **Threshold X:** chosen before the main round from the model's out-of-fold predictions (X = 0.6, see pilot_to_main_changes.md) and checked afterwards against the people's answers.
