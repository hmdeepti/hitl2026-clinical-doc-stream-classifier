"""Writes annotation/quality_evaluation.ipynb (Deliverable 2, part 2 and the optional part 3).

Run from the repository root:
    python scripts/build_quality_notebook.py
    jupyter nbconvert --to notebook --execute --inplace annotation/quality_evaluation.ipynb
"""
import nbformat

cells = []
md = lambda s: cells.append(nbformat.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbformat.v4.new_code_cell(s.strip()))

md("""
# Deliverable 2: Annotation quality evaluation

**Project:** Clinical document type classification for neurology document streams
**Team:** Deepti Hegde Mahabaleshwar, Goutam Ravi Dubashi

In this notebook we evaluate the human annotations we collected for our project. In the main round, three annotators labelled the same 25 documents in Label Studio, which gives us 75 answers. We also use the 5 pilot documents to see whether the changes we made after the pilot helped.

## Summary of results

| Question | What we found |
|---|---|
| Do people find the right family (letters or school and care)? | Yes, in all 75 answers. Fleiss' kappa is 1.00 |
| Do they find the right type when the document has a title? | Letters: 24 of 24. Titled school documents: 24 of 27 |
| And when there is no title? | Only 7 of 24 answers are exactly what the guide asks for. People were honest about it (every answer was "Not sure"), but they often left the right type out of their list |
| How well do the annotators agree on the type? | Fleiss' kappa 0.87, compared with 0.29 in the pilot |
| Can we trust an answer marked "Sure"? | Yes. 47 answers were marked "Sure" and none of them was wrong |
| What does a majority vote give us? | A label for 16 of the 25 documents, all of them correct. The other 9 go to an expert |
| Does the suggestion threshold of 0.6 work? | The model was right on all 7 documents above 0.6 and people agreed with it each time. All 5 model errors were below 0.6 |

## Where to find each part of the task

| Requirement | Section |
|---|---|
| Accuracy against the reference label | 3 |
| Agreement between annotators (raw pairwise, Cohen's kappa, Fleiss' kappa) | 4 |
| Disagreements, ambiguous items and annotation errors | 5 |
| Quality checks | 6 (control documents, rule checks, confidence check) |
| Aggregation | 7 (majority vote with an expert fallback, short-list vote, people plus model) |
| Optional part: model-assisted annotation | 8 |
| Findings, limitations and improvements | 9 and 10 |

The annotation task itself is described in [annotation_specification.md](annotation_specification.md), and the pilot together with what we changed afterwards is in [pilot_to_main_changes.md](pilot_to_main_changes.md).
""")

md("""
## 1. The data

We use four files:

* `sample/main_reference.csv` holds the 25 main documents with their reference label from the dataset, the group each one belongs to, and the model's out-of-fold prediction with its confidence.
* `results/main_answers.csv` holds the 75 answers exported from Label Studio. The annotators are pseudonymised as M1, M2 and M3. M1 and M2 are the two members of our team and M3 is an outside annotator (see the limitations in section 10).
* `sample/pilot_v2_reference.csv` and `results/pilot_v2_answers.csv` hold the 5 pilot documents and the 25 pilot answers (P1 to P5).

We chose the 25 documents in three groups, so that we can see where the task is easy and where it is hard:

| Group | Documents | Why it is easy or hard |
|---|---|---|
| Letters | 8 | The type is written in a title or a Betreff line |
| School, with a title | 9 | The type is written in a title |
| School, without a title | 8 | There is no title. The guide asks people to choose "Can't decide", tick the types that are still possible, and leave out the seizure action plan form when the page has a carer panel or no patient data grid |

Two titled documents, main_02 and main_07, are control documents. Anyone who reads the page carefully should get them right.
""")

code("""
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

pd.set_option("display.max_colwidth", 120)
pd.set_option("display.width", 200)

ref = pd.read_csv("sample/main_reference.csv")
ans = pd.read_csv("results/main_answers.csv", keep_default_na=False)
pilot_ref = pd.read_csv("sample/pilot_v2_reference.csv")
pilot = pd.read_csv("results/pilot_v2_answers.csv", keep_default_na=False)

SAP = "seizure_action_plan_form"
SHORT = {"follow_up_letter": "follow-up letter", "outpatient_follow_up_note": "outpatient note",
         "mdt_summary": "MDT summary", "seizure_action_plan_form": "seizure action plan",
         "training_note": "training note", "school_letter_or_care_plan": "school letter/care plan",
         "care_plan_summary": "care plan summary", "cannot_decide": "can't decide",
         "medication_plan": "medication plan", "": "(none)"}
GROUP = {"letters (title or Betreff)": "letters",
         "school with title": "school, title",
         "school, no title, hint applies": "school, no title"}
ref["grp"] = ref["group"].map(GROUP)
ref["hint"] = ref["grp"] == "school, no title"

print(f"Answers: {len(ans)}   documents: {ans.item_id.nunique()}   annotators: {ans.annotator.nunique()}")
display(ref.groupby("grp").size().rename("documents").to_frame())
display(ans.groupby("annotator").size().rename("answers").to_frame())
""")

md("""
Every document has exactly three answers and every annotator answered all 25 documents, so no judgments are missing.

## 2. How we score an answer

We fixed the scoring rule before the main round started (see [analysis_plan.md](analysis_plan.md)). Our guide tells people not to guess when a document has no title, so an answer of "Can't decide" is not automatically wrong. We use four levels:

| Level | Document with a title | Document without a title |
|---|---|---|
| Correct | The right type | "Can't decide" with the right type ticked and the seizure action plan form not ticked, which is exactly what the guide asks for |
| Acceptable | "Can't decide" with the right type ticked | "Can't decide" with the right type ticked but the seizure action plan form ticked as well, or the right type chosen directly |
| Soft error | A wrong answer marked "Not sure" | A wrong answer marked "Not sure" |
| Hard error | A wrong answer marked "Sure", or the wrong family | The same |

Strict accuracy counts only the correct answers. Lenient accuracy counts the correct and the acceptable ones.
""")

code("""
def score(df, ref_df):
    d = df.merge(ref_df, on="item_id", suffixes=("", "_ref"))
    d["cands"] = d["candidates"].str.split()
    d["family_ok"] = d["family"] == d["family_ref"]
    d["exact"] = d["type"] == d["document_type"]
    d["cd"] = d["type"] == "cannot_decide"
    d["true_in"] = [t in c for t, c in zip(d["document_type"], d["cands"])]
    d["sap_ticked"] = [SAP in c for c in d["cands"]]
    d["sap_any"] = d["sap_ticked"] | (d["type"] == SAP)
    d["strict"] = np.where(d["hint"], d["cd"] & d["true_in"] & ~d["sap_ticked"], d["exact"])
    d["lenient"] = d["strict"] | (d["cd"] & d["true_in"]) | d["exact"]
    d["level"] = np.select([d["strict"], d["lenient"], d["confidence"] == "not_sure"],
                           ["correct", "acceptable", "soft error"], "hard error")
    return d

d = score(ans, ref)
d[["item_id", "annotator", "grp", "document_type", "type", "candidates", "confidence", "level"]].head(6)
""")

md("## 3. Accuracy against the reference label")

code("""
def acc_table(d, by):
    return d.groupby(by).agg(answers=("strict", "size"), family=("family_ok", "mean"),
                             strict=("strict", "mean"), lenient=("lenient", "mean"))

pct = {"family": "{:.0%}", "strict": "{:.0%}", "lenient": "{:.0%}"}
by_group = acc_table(d, "grp")
overall = pd.DataFrame({"answers": [len(d)], "family": [d.family_ok.mean()],
                        "strict": [d.strict.mean()], "lenient": [d.lenient.mean()]}, index=["all"])
display(pd.concat([by_group, overall]).style.format(pct))

fig, ax = plt.subplots(figsize=(7, 3.2))
by_group[["strict", "lenient"]].plot.bar(ax=ax, color=["#2f6f8f", "#9cc3d5"], rot=0)
ax.set_ylim(0, 1.05); ax.set_ylabel("share of answers"); ax.set_xlabel("")
ax.set_title("Accuracy against the reference, by document group")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.legend(frameon=False); plt.tight_layout(); plt.show()

pd.crosstab(d["grp"], d["level"]).reindex(columns=["correct", "acceptable", "soft error", "hard error"], fill_value=0)
""")

md("""
The family step works well now. All 75 answers have the right family, while in the pilot it was 88%. Two things helped here: the clearer family descriptions we added to the guide after the pilot, and leaving the medication family out of the main round, so that the family question became a choice between two families instead of three.

Documents with a title are easy. All 24 answers on letters are right, and 24 of 27 on titled school documents. The three misses all belong to one document, main_24, which we look at in section 5.

Documents without a title are hard, as we expected. Only 7 of 24 answers are exactly what the guide asks for, and 12 of 24 count as acceptable. The lenient score stays low because people often leave the right type out of their "Can't decide" list (see section 4).

Most importantly, there are no hard errors at all. Every wrong answer was marked "Not sure", so people knew when they did not know.
""")

code("""
per_ann = acc_table(d, "annotator")
per_ann["median seconds"] = d.groupby("annotator")["seconds"].median()
per_ann["seizure plan ticked or chosen on the 8 untitled docs"] = d[d.hint].groupby("annotator")["sap_any"].sum()
per_ann.style.format({**pct, "median seconds": "{:.0f}"})
""")

md("""
The three annotators are close to each other, with strict accuracy between 72% and 76%, so the results do not depend on one person. Where they differ is in how they handle the untitled documents. M1 followed the hint almost every time and ticked the seizure action plan form only once. M3 ticked or chose it on 5 of the 8 documents, although the hint rules it out. M2 worked fastest, with a median of 20 seconds per document, and has the lowest lenient score.
""")

code("""
order = ref.sort_values(["grp", "item_id"])["item_id"]
codes = {"correct": 3, "acceptable": 2, "soft error": 1, "hard error": 0}
grid = d.pivot(index="item_id", columns="annotator", values="level").loc[order]
fig, ax = plt.subplots(figsize=(5, 7.5))
cmap = plt.matplotlib.colors.ListedColormap(["#c0392b", "#f0b27a", "#9cc3d5", "#2f6f8f"])
ax.imshow(grid.apply(lambda c: c.map(codes)).values, cmap=cmap, vmin=0, vmax=3, aspect="auto")
ax.set_xticks(range(3)); ax.set_xticklabels(grid.columns)
grp_of = ref.set_index("item_id")["grp"]
ax.set_yticks(range(len(grid))); ax.set_yticklabels([f"{i}  ({grp_of[i]})" for i in grid.index], fontsize=8)
for (r, c), v in np.ndenumerate(grid.values):
    ax.text(c, r, v, ha="center", va="center", fontsize=7, color="white" if v == "correct" else "black")
ax.set_title("Every answer, scored (dark = correct)", fontsize=10)
plt.tight_layout(); plt.show()
""")

md("""
The figure shows the same pattern at a glance. The letters and the titled school documents are almost all dark, apart from one row (main_24). The soft errors are all in the untitled group.

## 4. Agreement between annotators

We use the measures from Lab 07:

* Raw pairwise agreement is the share of annotator pairs that gave the same label to the same document.
* Cohen's kappa compares two annotators and Fleiss' kappa compares all three. Both correct for the agreement we would expect by chance, so 1 means perfect agreement and 0 means chance level.

We measure agreement on the family and on the type. For the type, "Can't decide" counts as an answer of its own.
""")

code("""
def fleiss_kappa(table):
    t = np.asarray(table, dtype=float)
    n = t.sum(axis=1)[0]                       # raters per item (here always 3)
    p_j = t.sum(axis=0) / t.sum()              # share of each category
    P_i = ((t ** 2).sum(axis=1) - n) / (n * (n - 1))
    P_bar, P_e = P_i.mean(), (p_j ** 2).sum()
    return np.nan if P_e == 1 else (P_bar - P_e) / (1 - P_e)

def raw_pairwise(table):
    t = np.asarray(table, dtype=float)
    n = t.sum(axis=1)
    return (t * (t - 1) / 2).sum() / (n * (n - 1) / 2).sum()

def cohen_kappa(a, b):
    a, b = pd.Series(a).reset_index(drop=True), pd.Series(b).reset_index(drop=True)
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in set(a) | set(b))
    return np.nan if pe == 1 else (po - pe) / (1 - pe)

def agreement(df, col):
    table = pd.crosstab(df["item_id"], df[col])
    return pd.Series({"raw pairwise": raw_pairwise(table), "Fleiss kappa": fleiss_kappa(table)})

agree = pd.DataFrame({
    "family, all 25 docs": agreement(d, "family"),
    "type, all 25 docs": agreement(d, "type"),
    "type, 17 titled docs": agreement(d[~d.hint], "type"),
    "type, 8 untitled docs": agreement(d[d.hint], "type"),
}).T
display(agree.round(2))

wide = d.pivot(index="item_id", columns="annotator", values="type")
pd.DataFrame([{"pair": f"{a} and {b}", "same type": (wide[a] == wide[b]).mean(),
               "Cohen kappa": cohen_kappa(wide[a], wide[b])}
              for a, b in itertools.combinations(wide.columns, 2)]).set_index("pair").round(2)
""")

md("""
The annotators agree completely on the family and very well on the type overall, with a Fleiss' kappa of 0.87 and pairwise Cohen's kappa between 0.85 and 0.90.

The untitled documents are an example of the kappa paradox we discussed in VL07. Raw agreement is 0.75, but Fleiss' kappa is slightly below zero. Almost every answer on these documents is "Can't decide", so the agreement expected by chance is already very high and kappa has nothing left to reward. In fact the annotators do agree here: they agree that the page does not tell them the type. Since kappa on the type label cannot show what they disagree about, we also compare the lists of possible types they ticked.
""")

code("""
def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0

cd_docs = d[d.cd].groupby("item_id").filter(lambda g: len(g) >= 2)
jac = (cd_docs.groupby("item_id")["cands"]
       .apply(lambda s: np.mean([jaccard(x, y) for x, y in itertools.combinations(s, 2)])))
print(f"Mean overlap (Jaccard) of the ticked short lists on {len(jac)} documents "
      f"with at least two 'can't decide' answers: {jac.mean():.2f}")

ticks = d[d.hint].explode("cands")
share = (ticks.groupby("cands").size() / d.hint.sum()).rename("share of the 24 untitled answers that tick it")
kept = d[d.hint].groupby("document_type")["true_in"].mean().rename("right type kept in the list")
display(share.rename(index=SHORT).to_frame().style.format("{:.0%}"))
kept.rename(index=SHORT).to_frame().style.format("{:.0%}")
""")

md("""
On average, the lists ticked by two people overlap by about two thirds. The tick counts show where the problem is. "School letter or care plan" is ticked in 79% of the untitled answers and "care plan summary" in 62% (15 of 24), but "training note" in only 46%. When the document really is a training note, it appears in the person's list in only 1 of 9 answers (11%). For care plan summaries this is 33% and for school letters 75%.

So the annotators are not just unsure. On untitled pages with a carer panel they consistently leave out the training note. We think the pilot taught them to connect training notes with the look of a seizure action plan form (the patient data grid, as on pilot_05), so a page with a carer panel and no grid does not look like a training note to them. The hint only rules out the seizure action plan form and says nothing about training notes, but people read more into it than it says.

The seizure action plan form is also still ticked in 7 of the 24 untitled answers (29%) and chosen directly in 2 more, even though both hints rule it out on all 8 documents.
""")

code("""
p = score(pilot, pilot_ref.assign(hint=False))
pd.DataFrame({
    "pilot (5 docs, 5 people)": [agreement(p, "family")["Fleiss kappa"], agreement(p, "type")["Fleiss kappa"],
                                 p.family_ok.mean(), p.lenient.mean(), p.seconds.median()],
    "main (25 docs, 3 people)": [agreement(d, "family")["Fleiss kappa"], agreement(d, "type")["Fleiss kappa"],
                                 d.family_ok.mean(), d.lenient.mean(), d.seconds.median()],
}, index=["Fleiss kappa, family", "Fleiss kappa, type", "family accuracy", "lenient type accuracy",
          "median seconds per document"]).round(2)
""")

md("""
Compared with the pilot, family agreement went up from 0.64 to 1.00 and type agreement from 0.29 to 0.87. The comparison is not completely fair, because the main round has more titled documents (17 of 25, against 2 of 5 in the pilot) and partly different people. Still, the family step and the titled documents, which we changed the guide for, clearly improved. People were also much faster, with a median of 29 seconds instead of 136. This is partly because they already knew the guide and partly because a titled document takes only about 16 seconds.

## 5. Disagreements, ambiguous items and annotation errors

The table below lists every document where the three people did not give the same answer, or where at least one answer is not correct.
""")

code("""
def show(g):
    out = []
    for _, r in g.sort_values("annotator").iterrows():
        s = SHORT[r["type"]]
        if r["cd"]:
            s += " [" + ", ".join(SHORT[c] for c in r["cands"]) + "]"
        out.append(f"{r.annotator}: {s} ({r.confidence.replace('_', ' ')})")
    return "\\n".join(out)

dis = d.groupby("item_id").filter(lambda g: g["type"].nunique() > 1 or g["candidates"].nunique() > 1 or (~g["strict"]).any())
dis_table = (dis.groupby("item_id")
             .apply(lambda g: pd.Series({"group": g.grp.iloc[0], "reference": SHORT[g.document_type.iloc[0]],
                                         "answers": show(g), "correct": int(g.strict.sum())}),
                    include_groups=False))
dis_table.style.set_properties(subset=["answers"], **{"white-space": "pre-wrap", "text-align": "left"})
""")

md("""
We see three kinds of disagreement.

**A real annotation error on main_24.** This document does have a title, "Schul- und Betreuungsplan", but it is printed in the top-right corner of the header box, in small capitals above a bold version. Two of the three people ticked "No title" and chose "Can't decide", and the third chose care plan summary. All three were unsure. On the other titled school documents people found the title within seconds (median 16 seconds). So the problem is the position of the title, not the annotators: when they did not see a title where they expected one, they switched to the rules for untitled documents.

**Ambiguous items: the 8 untitled documents.** Here people disagree about which types to keep in their list (section 4). These documents really are ambiguous. Our analysis in [untitled_lookalike_analysis.md](untitled_lookalike_analysis.md) shows that the type is not written anywhere on these pages, so the disagreement comes from the data and not from careless work.

**Slips against the hint.** Some answers choose or tick the seizure action plan form on untitled pages with a carer panel. M2 chose it on main_03 and M3 on main_21, and across all 8 documents M3 ticked or chose it 5 times. This goes against the hint in the guide, but all of these answers were marked "Not sure".

Only one other titled document caused any hesitation. On main_17, an outpatient note, M2 answered "Not sure" and ticked "conflicting clues", but the answer was still correct.
""")

code("""
d[d.item_id == "main_24"][["annotator", "type", "candidates", "confidence", "difficulty", "comment"]]
""")

md("""
### What the annotators said made it hard

After the pilot we added the option "Nothing, it was easy" to the question "Did anything make it hard?", because in the pilot people ticked "Something else" when a document was simply easy. The table counts every ticked reason in the main round by group, next to the pilot.
""")

code("""
REASON = {"nothing": "Nothing, it was easy", "no_title": "No title", "conflicting_clues": "Conflicting clues",
          "language": "German word", "bad_scan": "Bad scan", "missing_pages": "Missing pages",
          "other": "Something else", "none_ticked": "(no box ticked)"}

def reasons(df):
    return df.assign(reason=df["difficulty"].replace("", "none_ticked").str.split()).explode("reason")

main_r = reasons(d)
tab = pd.crosstab(main_r["reason"], main_r["grp"])
tab["main, all 75 answers"] = tab.sum(axis=1)
tab = tab.join(reasons(pilot)["reason"].value_counts().rename("pilot, all 25 answers"), how="outer").fillna(0).astype(int)
tab = tab.reindex([r for r in REASON if r in tab.index])
tab.index = tab.index.map(REASON)
display(tab)
print("Documents where 'No title' was ticked:", ", ".join(sorted(main_r.loc[main_r.reason == "no_title", "item_id"].unique())))
""")

md("""
The change worked. In the main round nobody ticked "Something else" (once in the pilot), while "Nothing, it was easy" was ticked 34 times, almost always on letters and titled school documents. Nobody ticked "German word" either, compared with 6 times in the pilot, so the picture guide and the word list seem to have been enough.

"No title" was ticked 20 times: 18 times on the untitled documents and twice on main_24, the document whose title people missed. It was never ticked on any other titled document, so people used it exactly where it belongs. "Conflicting clues" also sits mostly on the untitled documents (10 of 13). 19 answers left the question empty, 16 of them on titled documents.
""")

md("""
## 6. Quality checks

We use three quality checks. The control documents were planned before the round, following section 6 of Lab 07. The other two are based on the rules in our guide and on the confidence field.

### 6.1 Control documents
""")

code("""
controls = ref.loc[ref.role == "control", "item_id"].tolist()
ctrl = d[d.item_id.isin(controls)].pivot(index="annotator", columns="item_id", values="strict")
ctrl["passed both"] = ctrl.all(axis=1)
ctrl
""")

md("""
All three annotators passed both control documents, so nobody is excluded and every answer is used in the aggregation. In the pilot, one person failed the control document, which is exactly the kind of case this check is meant to catch.

### 6.2 Rule checks

These are things the guide says should not happen. Each one is a reason to look at an answer again, not proof that it is wrong.
""")

code("""
flags = pd.DataFrame({
    "fast answer (under 15 s on a document with 3 or more pages)": d[(d.seconds < 15) & (d.n_pages >= 3)].groupby("annotator").size(),
    "'Sure' on a document without a title": d[d.hint & (d.confidence == "sure")].groupby("annotator").size(),
    "'can't decide' on a titled document": d[~d.hint & d.cd].groupby("annotator").size(),
    "seizure action plan ticked or chosen against the hint": d[d.hint & d.sap_any].groupby("annotator").size(),
}).reindex(["M1", "M2", "M3"]).fillna(0).astype(int).T
flags
""")

md("""
Nobody answered "Sure" on an untitled document, so the rule not to guess was followed completely.

The four fast answers on long documents are all letters, and all four are correct. Answering fast is fine when the title or Betreff line is on the first page.

The two "Can't decide" answers on a titled document both belong to main_24, the document with the hidden title.

The hint about the seizure action plan form is the only rule that was not followed well, with 9 of 24 untitled answers going against it, mostly by M3.

### 6.3 Can we trust the confidence field?
""")

code("""
conf = d.groupby("confidence").agg(answers=("lenient", "size"), right_lenient=("lenient", "sum"),
                                   wrong=("lenient", lambda s: (~s).sum()))
conf
""")

md("""
All 47 answers marked "Sure" are right, and all 13 wrong answers were marked "Not sure". This makes the confidence field a useful quality check in practice: a "Sure" answer can be accepted, while a "Not sure" answer should be reviewed or combined with other answers. It also shows that people did not overrate themselves, which we were worried about after the pilot.

## 7. Aggregation

### 7.1 Majority vote with an expert fallback

This was our planned strategy. A type wins if at least two of the three people chose it. If there is no majority, or the majority answer is "Can't decide", the document is marked as needing an expert. We did not use reliability-weighted voting (Lab 07, section 4.3), because all three annotators passed the control documents and have almost the same accuracy, so the weights would not change anything here.
""")

code("""
def majority(g):
    vc = g["type"].value_counts()
    return vc.index[0] if vc.iloc[0] >= 2 and vc.index[0] != "cannot_decide" else "needs an expert"

agg = d.groupby("item_id").apply(majority, include_groups=False).rename("majority").to_frame()
agg = agg.join(ref.set_index("item_id")[["grp", "document_type", "model_pred", "model_conf"]])
agg["majority right"] = agg["majority"] == agg["document_type"]
display(agg.groupby("grp").agg(documents=("majority", "size"),
                               decided=("majority", lambda s: (s != "needs an expert").sum()),
                               right=("majority right", "sum")))
dec = agg[agg.majority != "needs an expert"]
print(f"Majority vote decides {len(dec)} of 25 documents and {dec['majority right'].sum()} of them match the reference. "
      f"{25 - len(dec)} documents go to an expert.")
""")

md("""
The majority vote gives a label to 16 documents, all of them correct, and sends 9 documents to an expert: the 8 untitled documents and main_24. That is a coverage of 64% with no wrong labels. Sending these 9 to an expert is the right outcome, because for 8 of them the document itself does not contain the answer, and main_24 is the case with the hidden title.

### 7.2 Combining the short lists

For the documents the majority vote could not decide, we combine the lists of possible types. A type stays in the combined list if at least two of the three people ticked it. An expert would then only need to choose between those types.
""")

code("""
def shortlist(g):
    if (g["type"] != "cannot_decide").sum() >= 2:
        return None
    votes = pd.Series([c for cs in g["cands"] for c in cs] + [t for t in g["type"] if t != "cannot_decide"])
    return sorted(votes.value_counts()[lambda v: v >= 2].index)

agg["short list"] = d.groupby("item_id").apply(shortlist, include_groups=False)
sl = agg[agg["short list"].notna()].copy()
sl["right type in list"] = [t in s for t, s in zip(sl.document_type, sl["short list"])]
sl["seizure plan in list"] = [SAP in s for s in sl["short list"]]
sl["list size"] = sl["short list"].str.len()
sl["model in list"] = [m in s for m, s in zip(sl.model_pred, sl["short list"])]
sl["model right"] = sl.model_pred == sl.document_type
sl["short list"] = sl["short list"].apply(lambda s: ", ".join(SHORT[x] for x in s))
display(sl[["grp", "document_type", "short list", "list size", "right type in list", "seizure plan in list"]])
print(f"The right type is in the combined short list for {sl['right type in list'].sum()} of {len(sl)} documents; "
      f"average list size {sl['list size'].mean():.1f} of the 4 school types.")
""")

md("""
The combined list narrows the four school types down to 2.6 on average, but the right type survives in only 4 of the 9 lists. It is missing for all three training notes (main_14, main_20 and main_21) and for main_01 and main_03. This is the training note problem from section 4 again, now at group level: once two of three people leave a type out, the combined list leaves it out too. So we cannot give an expert this list and ask them to choose from it. The expert has to see all four school types.

### 7.3 People plus model

This idea comes from the hybrid pipelines in Lab 08. Can the model break the tie? Our rule is: if the model's prediction is in the people's combined list, we take the model's label.
""")

code("""
print(f"Model prediction inside the short list: {sl['model in list'].sum()} of {len(sl)}; "
      f"right: {(sl['model in list'] & sl['model right']).sum()} of {len(sl)}")
sl[["document_type", "model_pred", "model_conf", "model in list", "model right"]].assign(model_conf=lambda x: x.model_conf.round(2))
""")

md("""
The model's prediction is always in the combined list, but it is right on only 4 of these 9 documents, and its confidence is below 0.6 on all of them. So this rule adds nothing here. On untitled documents neither the people nor the model can tell the type from the page, which agrees with our look-alike analysis. These documents need information from outside the document, for example the neighbouring documents in the same bundle or someone who knows the case.

## 8. Optional part: people, the model and the suggestion threshold

In the main round, the model's suggestion was shown only when its confidence was at least 0.6. We chose this threshold before the round, using the model's out-of-fold predictions (see [model_assisted_annotation.md](model_assisted_annotation.md)). Below 0.6, the box on the screen simply said "No suggestion available."

### 8.1 People compared with the model
""")

code("""
agg["model right"] = agg.model_pred == agg.document_type
pd.DataFrame({
    "documents": agg.groupby("grp").size(),
    "model right": agg.groupby("grp")["model right"].sum(),
    "majority vote right": agg.groupby("grp")["majority right"].sum(),
    "majority vote: needs an expert": agg.groupby("grp")["majority"].apply(lambda s: (s == "needs an expert").sum()),
})
""")

md("""
On titled documents people and the model do equally well. The model is also right on main_24, where the people missed the title. On untitled documents the model always gives a label but is wrong on 5 of 8, while the people do not guess. For training data, an honest "needs an expert" is better than a confident wrong label, because a model learns a wrong label without anyone noticing.
""")

code("""
d["shown"] = d.model_conf >= 0.6
d["matches model"] = d["type"] == d["model_pred"]
sv = d[~d.hint].groupby("shown").agg(documents=("item_id", "nunique"), answers=("strict", "size"),
                                     strict=("strict", "mean"), matches_model=("matches model", "mean"),
                                     median_seconds=("seconds", "median"))
sv.index = sv.index.map({True: "suggestion shown (confidence >= 0.6)", False: "no suggestion (confidence < 0.6)"})
sv.style.format({"strict": "{:.0%}", "matches_model": "{:.0%}", "median_seconds": "{:.0f}"})
""")

md("""
Here we compare titled documents only, so that the two groups are comparable. On the 7 documents with a suggestion, all 21 answers were correct and agreed with the suggestion, with a median time of 16 seconds. On the 10 titled documents without a suggestion, 90% of the answers were correct (the misses are on main_24), with a median of 21 seconds. We do not read this as an effect of the suggestion: the documents are different, there are only three people, and the documents with a suggestion happen to be the clearest ones. These numbers describe what happened; they are not a statistical test.

### 8.2 Checking the threshold with the annotators' answers
""")

code("""
agg["people agree with model"] = agg["majority"] == agg["model_pred"]
rows = []
for x in [0.4, 0.5, 0.6, 0.7]:
    above, below = agg[agg.model_conf >= x], agg[agg.model_conf < x]
    rows.append({"X": f"{x:.1f}", "docs above": len(above), "model right above": above["model right"].mean(),
                 "people's majority agrees above": above["people agree with model"].mean(),
                 "docs below": len(below), "model right below": below["model right"].mean()})
display(pd.DataFrame(rows).set_index("X").style.format("{:.0%}", subset=["model right above", "people's majority agrees above", "model right below"]))
agg[~agg["model right"]][["grp", "document_type", "model_pred", "model_conf", "majority"]].round(2)
""")

md("""
With a threshold of 0.6, the model is right on all 7 documents above it, and the people's majority agrees with the model on all 7. All 5 model errors are below 0.6, the highest at 0.59. With a threshold of 0.5, one wrong suggestion would have been shown (main_03, where the model predicted a training note for a school letter). This supports the threshold we chose from the out-of-fold data, where the model was right on 90% of the documents above 0.6. With only 25 documents this is a check rather than a proof.

## 9. Time and effort
""")

code("""
t = d.groupby("grp")["seconds"].agg(["median", "mean"]).round(0).astype(int)
display(t)
print("Total time per annotator (hours):", (d.groupby("annotator")["seconds"].sum() / 3600).round(2).to_dict())
print(f"Effort N*k*t/3600 with N=25, k=3 and the median t={d.seconds.median():.0f} s: {25*3*d.seconds.median()/3600:.1f} hours")
""")

md("""
In our specification we planned about two minutes per document, or 2.5 hours for the whole round. In practice the median was 29 seconds: about 16 seconds for titled school documents, 38 seconds for letters and 65 seconds for untitled documents. The time goes where the difficulty is, which is what we would hope for. For a larger round we could plan with about one minute per document.

## 10. Findings, limitations and proposed improvements

### Findings

1. The task works well for documents with a title. The family was right in every answer, letters in every answer, and titled school documents in 89% of the answers, with all misses on one document whose title is hard to see. Agreement is high (Fleiss' kappa 0.87 on the type and 1.00 on the family) and much higher than in the pilot (0.29 and 0.64).
2. Untitled school documents cannot be labelled from the page alone. People correctly avoid guessing (no "Sure" answers, and the majority vote always sends them to an expert), and the model is wrong on 5 of 8.
3. People tend to leave out the training note. On untitled pages with a carer panel, it was missing from the list in 8 of 9 answers, and combining the lists made this worse rather than better.
4. "Sure" answers can be trusted. All 47 of them were right, and every error was marked "Not sure".
5. A majority vote with an expert fallback suits this task: it gave 16 labels, all correct, and sent the 9 unclear documents to an expert.
6. The suggestion threshold of 0.6 held up. Above it the model was always right and people agreed with it, and all model errors were below it.

### Limitations

* The sample is small, with 25 documents and three annotators, so a single document (main_24) changes the accuracy on titled school documents by 11 percentage points. All numbers are descriptive.
* The reference labels come from a synthetic document generator. For untitled documents, the reference type is not something a person could know from the page.
* We found the two hints in the same pool of documents we annotated, so how well they work here is not an independent test.
* The suggestion was only shown on documents where the model was confident, and these were also the clearest documents, so we cannot separate the effect of the suggestion from the effect of the document.
* Two of the three annotators in the main round, M1 and M2, are the two members of our team. We could not find more outside annotators before the deadline, so we labelled the documents ourselves, each of us on our own. We knew the guide and how the sample was put together, so we are not independent annotators. M3 is an outside annotator, and M3's results are close to ours: strict accuracy 72% (M1 76%, M2 72%), every one of M3's 16 "Sure" answers is right, and M3 agrees with M1 at Cohen's kappa 0.90 and with M2 at 0.85. So the main findings do not rest on the team members alone.
* The medication family is not part of the main round. None of our medication documents has a title and no hint helps there, so people could only have answered "Can't decide". The model makes about as many mistakes there as in the school family (28 of 56 medication documents wrong in the out-of-fold predictions, 50% accuracy), so our human results do not cover an important part of the problem. Medication was only tested in the pilot (pilot_02).
* The annotators are not clinical experts.

### Proposed improvements

1. Show where a title can appear. We would add main_24 to the picture guide as an example of a title in the top-right corner of the header.
2. Fix the training note problem. We would add one sentence to the hint box: "The carer panel only rules out the seizure action plan form. A training note can still have a carer panel." Another option is to drop the list of possible types for untitled school documents and only ask for "Can't decide", since the lists turned out to be unreliable.
3. Route by confidence. A "Sure" answer from one person could be accepted, and only "Not sure" answers would get a second and third judgment. In this round almost two thirds of the answers were "Sure" and all of them were right, so this would save many judgments without losing accuracy.
4. Send untitled school documents straight to an expert, or label them with the help of the neighbouring documents in the bundle, instead of asking more annotators.
5. Keep the threshold at 0.6 and check it again in a larger round, ideally showing the same documents with and without the suggestion to different people.
""")

nb = nbformat.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbformat.write(nb, "annotation/quality_evaluation.ipynb")
print("wrote annotation/quality_evaluation.ipynb with", len(cells), "cells")
