# Model-assisted annotation (optional part 3 of Deliverable 2)

Draft plan, written before the main annotation round. It will be updated with the real numbers once the annotations are in.

## Why we do this

Our classifier (84.0 % accuracy, macro-F1 0.771 in cross-validation) is not good enough to replace people, but it is right most of the time. If it shows its guess to the annotator, the annotator may only need to check it instead of working out the type from scratch. On clinical text, Kholghi et al. (2017) found that showing the model's suggestions (pre-annotation) cut annotation time by about a further 20 %, and Lingren et al. (2014) found no measurable bias from the suggestions in their study. Lab 08 (mini-demo 1) also shows the other side: when the suggestion is wrong, people can be pulled towards the wrong answer. So we measure both time and accuracy, as the lab does.

## What the annotator sees

After the pilot we decided on one shared main project (Label Studio project 34): all three annotators label all 25 documents on the same screen (`label_studio/labeling_config_assisted.xml`). The screen has exactly the pilot layout (family, exact type with "can't decide", how sure, what made it hard, comment) plus one blue box above the questions:

* when the model's confidence is at least the threshold X = 0.6, the box shows the model's top choice and its confidence, for example "The model suggests: Training note (confidence 63 %)";
* otherwise the box says only "No suggestion available."

The annotator always answers the questions themselves; there is no accept button. Whether they followed a suggestion is seen from their answer: if it matches the suggestion, they agreed with the model. The suggestion is the model's top choice for that document, taken from the cross-validation run, so the model never saw the document while it was trained. The reminder box adds one line: "When the model makes a suggestion, check the page yourself; the model can be wrong." The pilot screen (`label_studio/labeling_config.xml`) is the same without the blue box.

## What we measure

In the main round 7 of the 25 documents get a suggestion and 18 do not. For both groups we report:

* accuracy against the reference label, and how often people chose "can't decide";
* time per document, which Label Studio records for every annotation (lead time);
* for the documents with a suggestion: how often people's answer matches the suggestion.

With 25 documents and three people these are descriptive numbers, not a statistical test. We say so in the notebook.

## The confidence threshold X (added after the pilot)

On our look-alike families the model is often torn between two types. It always has a top choice, even when that choice is close to a coin flip, and a suggestion that is wrong half of the time is more likely to mislead than to help. We therefore show the suggestion only when the model is confident enough.

**How we chose X.** We used the model's out-of-fold predictions for the three families (217 training and validation documents, each with a model confidence and a reference label) and looked at how often the top choice is right above each confidence level:

| Model confidence | Documents | Model right |
|---|---|---|
| 0.5 or more | 97 | 83 % |
| 0.6 or more | 42 | 90 % |
| 0.7 or more | 16 | 94 % |
| below 0.6 | 175 | 69 % |

At 0.6 the model is right about 9 times out of 10 while still covering a fifth of the documents, so **X = 0.6**. In the main round 7 of the 25 documents are above X, and all 7 suggestions are correct; the 5 documents the model gets wrong are all below X and get no suggestion.

**What we check after the main round.** For each document we compare the people's answers with the model's top choice: how often they agree above and below 0.6, and whether people's time and accuracy differ between documents with and without a suggestion. If people disagree with the model often above 0.6, X should be higher.

**Future work.** With more annotated documents, X could be chosen from human answers instead of the reference labels, and documents far above X could skip the person entirely. This is the hybrid pipeline from Lab 08 (mini-demo 2), where the model's label is trusted above a confidence threshold and people are asked below it. In our version the model never decides alone above the threshold: it only makes a suggestion that a person still checks.

## References

* Kholghi, M., Sitbon, L., Zuccon, G., and Nguyen, A. (2017). Active learning reduces annotation time for clinical concept extraction. *International Journal of Medical Informatics*, 106, 25 to 31.
* Lingren, T., Deleger, L., et al. (2014). Evaluating the impact of pre-annotation on annotation speed and potential bias: natural language processing gold standard development for clinical named entity recognition in clinical trial announcements. *Journal of the American Medical Informatics Association*, 21(3), 406 to 413.
* Lab 08, mini-demos 1 and 2 (course repository mbaezpy/hsbi-hitl-2026).
