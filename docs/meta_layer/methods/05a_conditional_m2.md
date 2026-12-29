# Supplement to M2: a tissue-conditional M2, and how the M4 form expresses it

M2-S says whether a position is a splice site. It does not say *where in the body*. A site that is heavily used in liver and nearly silent in brain gets the same answer for both.

This page works through what it would take to make M2 answer for a stated tissue. It then shows that the question has the same shape as M4's, so that the design already worked out for M4K-S can express it with one piece swapped.

To follow it you need the M2 idea from [the six formulations](05_m2_variant_formulations.md), where this option appears as "tissue as an input". A **donor** is the position where an intron starts and an **acceptor** is where it ends. **Usage** is the share of RNA molecules that splice at a position.

**Status:** a design. It builds on M2-S, which exists and is tissue-agnostic, and on the design of M4K-S.

*Supplement to [M2: six ways to pose it](05_m2_variant_formulations.md). See also [M4K-S](07_m4_perturbation_response.md) and [the annotation is a modelling decision](02_annotation_driven_splice_prediction.md).*

---

## 1. What M2-S cannot say

![On the left, M2-S gives one answer for a position: yes, a splice site, with the same score whichever tissue is meant. On the right, a tissue-conditional M2 gives the share of molecules that splice there in each tissue: 0.80 in liver, 0.40 in muscle, 0.05 in brain](../../images/conditional-m2-one-position.svg)

***Figure 1.** One position, asked about in three tissues. M2-S as built gives one pooled answer. A tissue-conditional M2 would give the share of molecules that splice there in each tissue. The pooled answer is right, and it hides the difference a tissue-specific question is about. Values are illustrative.*

M2-S is trained on an annotation, and an annotation lists a site if it is used anywhere. Its evidence channels are summaries across tissues. So its answer is pooled: "this is a splice site somewhere".

That answer is correct, and for many purposes it is the wrong one. Someone studying a liver disease wants to know what is spliced in liver.

## 2. What makes a model conditional

It takes more than adding an input. Three things have to change together.

| | What changes | Why it is needed |
|---|---|---|
| **The input** | the model is told which tissue is meant | otherwise it has no way to answer differently |
| **The labels** | a position's label depends on the tissue | if every tissue shares one label, the tissue input has nothing to explain and the model learns to ignore it |
| **The test** | results are judged on positions whose answer differs between tissues | on positions used everywhere, a model that ignores the tissue scores just as well |

The second row is the one most easily missed. A conditional model with pooled labels is an unconditional model with an unused input.

## 3. What to predict: a call, or a usage

There are two ways to make the label depend on the tissue.

| | Per-tissue call | Per-tissue usage |
|---|---|---|
| The label | donor, acceptor or neither, counted as a site only where reads support it in that tissue | the share of molecules that splice at the position in that tissue |
| Output | the same three scores as M2-S | a number between 0 and 1 per position and role |
| Strength | drops straight into the existing network and loss | keeps "how much", which is what differs between tissues |
| Weakness | needs a cutoff for "supported", and a site used by 5% and by 95% of molecules look alike | needs read counts per tissue, not just a list of sites |

The original proposal was the per-tissue call. This page argues for usage, for a practical reason: the project now has a tested way to turn sequencing reads into per-position usage, built for M4, and it is defined for any sample. A tissue is a sample.

## 4. The M4 question, stated generally

[M4K-S](07_m4_perturbation_response.md) predicts how usage changes when a regulator is knocked down. Its research notes state the question in a general form, which is worth having in front of us:

> Given a stretch of RNA, the state of the cell, and a move from one condition to another, predict the change in usage at each position.

Four things go in. Each has a symbol in those notes; they are listed here once and then referred to in words.

| Symbol | Meaning | In M4K-S |
|---|---|---|
| `X` | the DNA window and the evidence aligned to it | the same |
| `C` | the cellular context: which cells, in what state | one cell line, so not a separate input |
| `a₀` | the reference condition | control cells; supplied as *measured* usage |
| `a₁` | the intervention | one regulator knocked down |

M4K-S is that question with three pieces held fixed. The cell context never varies, and the reference is not predicted at all: it is measured and handed to the model.

## 5. Two pieces of one prediction

M4K-S's output is built in two steps. It starts from how a position is used in control cells, and adds a learned shift:

```
usage after the knockdown  =  σ( logit(usage in control cells) + shift )
```

`logit` turns a usage into log-odds, the scale on which a fixed shift means the same thing wherever a site starts, and `σ` (the sigmoid) turns log-odds back into a usage between 0 and 1.

That splits any prediction into a **starting point** and a **shift**. Seen that way, the models in this project divide the work between them.

![A grid of four models against two columns. M2-S learns a pooled starting point. A conditional M2 would learn the starting point for a stated tissue. M4K-S takes the starting point as a measurement and learns the shift. The two together would learn both](../../images/conditional-baseline-and-shift.svg)

***Figure 2.** Which model learns the starting point (how a position is used before anything is done) and which learns the shift (how that changes under an intervention). The formula at the bottom is how the two combine.*

**A conditional M2 is a model of the starting point.** It learns exactly the piece M4K-S has to be given.

That is why the two fit together. M4K-S's notes list "a cell type with no control measurement" as an open problem: the model needs to know how the cell splices before the knockdown, and for a cell type nobody has sequenced there is nothing to supply. A conditional M2 is the model that would supply it.

A worked example shows why the starting point matters. Take the knockdown shift of −1.69 from the M4K-S page and apply it to the same position in two tissues:

| Tissue | Starting usage | After a shift of −1.69 | Change |
|---|---:|---:|---:|
| liver | 0.80 | 0.42 | −0.38 |
| brain | 0.05 | 0.01 | −0.04 |

The regulator did the same thing in both. The visible effect is roughly nine times larger in liver, entirely because of where the site started. A model that had only the pooled answer could not tell these apart.

## 6. Writing conditional M2 in M4K-S's form

The fit is closer than "they are complementary". A conditional M2 can be written as the same computation as M4K-S, with the condition meaning something else.

![Two rows with the same layout. In the first, M4K-S: the condition is which regulator was removed, the starting point is usage in control cells, and the output is usage after the knockdown. In the second, a conditional M2: the condition is which tissue, the starting point is usage pooled over other tissues, and the output is usage in that tissue](../../images/conditional-same-machine.svg)

***Figure 3.** M4K-S and a tissue-conditional M2 written as the same machine: the same trunk, the same adjustment, the same way of adding a shift. What changes is what the condition describes and what the starting point is.*

Read the second row as: start from how the position is used across tissues in general, and predict the shift that takes you to one particular tissue.

```
usage in a tissue  =  σ( logit(usage pooled over tissues) + shift for that tissue )
```

With the three tissues from section 1, and a pooled usage of 0.42:

| Tissue | Usage | Shift from the pooled value |
|---|---:|---:|
| liver | 0.80 | +1.71 |
| muscle | 0.40 | −0.08 |
| brain | 0.05 | −2.62 |

The model's job is to predict that last column from the sequence, the evidence and a description of the tissue.

**What carries over from M4K-S unchanged.**

| Piece | In M4K-S | In a conditional M2 |
|---|---|---|
| The trunk | taken from M2-S | the same |
| How the condition enters | a description of the regulator sets a scale and a shift for each internal channel | a description of the tissue does |
| What is predicted | a shift in log-odds | the same |
| The loss | compares read counts, so well-covered positions count for more | the same |
| Unobserved positions | left out of the loss, not treated as zero | the same |

**Describing a tissue.** M4K-S describes a regulator by things that can be computed for any protein, so that a protein it never trained on still gets a description. The same rule applies here: describe a tissue by something measurable, such as how strongly it expresses each splicing regulator, and a tissue outside the training set still gets a description. A learned code per tissue would work only for the tissues in the training data.

**A rule that also carries over.** M4K-S keeps the reads that set the starting point separate from the reads that judge the change, because sharing them lets a rule with no biology in it score above chance. The same trap exists here. The pooled starting point must be computed from the *other* tissues, leaving out the one being predicted.

**Where the two meet.** If a tissue is described by its regulator levels, then a knockdown is a description too: the same cell with one regulator turned down. On that view the tissue and the knockdown are not two kinds of input but two moves in one space, and a single description could serve both. This is an idea to test, not a result.

## 7. Where the comparison stops

The form is shared. The meaning is not, and three differences should stay in view.

- **A tissue is not an intervention.** A knockdown removes one protein and has a matched control handled the same way. Two tissues differ in thousands of things at once. A predicted shift between tissues describes a difference; it does not say what causes it.
- **A pooled value is not a control.** In M4K-S the starting point is the same cells without the knockdown. Here it is an average over other tissues, which is a convenient reference and nothing more.
- **Samples are not matched.** Tissue samples come from different donors, with different handling and sequencing depth. Some of any measured difference is that, and a model can learn it.

So a conditional M2 written this way is a description of how splicing differs across tissues. It is not a model of what would happen if a tissue were changed.

## 8. What it would take

| Need | State |
|---|---|
| Junction read counts per tissue | available for normal human tissues; already used to group evaluation results by tissue |
| Per-tissue usage labels | not built. The M4 label builder is defined for any sample; whether the tissue tables carry everything it needs has to be checked |
| A description of each tissue | not in the project. Expression levels of splicing regulators per tissue are the natural source |
| A training loop over gene-and-tissue pairs | not built |

**Tests it would have to pass**, in order:

| Test | What it rules out |
|---|---|
| Beat "no shift", meaning the pooled value for every tissue, on genes held out of training | a model that has learned nothing about tissues |
| Do the same on **tissues held out of training** | a model that memorised each training tissue instead of using its description |
| Get worse when given the wrong tissue's description | a model that ignores the description and relies on something else |

The third is the counterpart of M4K-S's held-out-regulator test: the only kind of check that shows the condition is being used.

## Summary

- M2-S gives a pooled answer. A conditional M2 answers for a stated tissue, and needs a tissue input, tissue-specific labels and a test on positions that differ between tissues.
- Predicting per-tissue **usage** is preferred to a per-tissue call, since the label machinery built for M4 applies to any sample.
- M4K-S splits a prediction into a starting point and a shift, and is handed the starting point as a measurement. **A conditional M2 is a model of that starting point**, which is the piece M4K-S would need for a cell type nobody has sequenced.
- It can be written in M4K-S's own form: start from usage pooled over other tissues, and predict the shift to one tissue from a description of it. The trunk, the way the condition enters, the loss and the handling of unobserved positions are the same.
- The shared form does not make a tissue an intervention. The result would describe differences between tissues, not their causes.
