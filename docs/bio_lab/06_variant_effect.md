# 6. Variant Effect

This page takes one single-letter change in the genome and shows what it does to the splice-site scores around it. It reports the change according to the base model and according to a meta model, side by side.

![The Variant Effect page for a G to T change in CDKN2C: the input fields and example variants, a one-line verdict, four delta scores for the meta model and for the base model, and a plot of the change in score around the variant.](../images/bio_lab/variant-effect.png)

***Figure 1.** The Variant Effect page for a change at the first intron position after an exon of CDKN2C. The meta model (M2-S) reports the loss of a donor site with a score of 0.784. The base model reports the same kind of change with a score of 0.011.*

## How it works

The page scores the same stretch of DNA twice: once with the reference letter and once with the changed letter. At each position it subtracts the first score from the second. A position whose score went up has become more like a splice site, and one whose score went down has become less like one.

## What to enter

| Field | Meaning |
|---|---|
| **Chrom**, **Position** | where the change is, on GRCh38. Positions count from 1. |
| **Ref**, **Alt** | the reference letter and the letter it changes to |
| **Strand** | the strand of the gene the change falls in |
| **Gene** | a label for the display. It does not affect the scores. |
| **Meta model** | which meta model to compare with the base model |

The buttons under the fields fill in ready-made examples. Then press **Score Variant**.

## Reading the result

**What kind of change.** One line names the largest effect: the gain or loss of a donor or an acceptor, the position it happens at, and how far that is from the variant.

**Delta scores.** Four numbers for each model, following the convention SpliceAI introduced:

| Score | Meaning |
|---|---|
| `DS_DG` | donor gain: the largest rise in donor score |
| `DS_DL` | donor loss: the largest fall in donor score |
| `DS_AG` | acceptor gain |
| `DS_AL` | acceptor loss |

Each is taken over the positions within 50 letters of the variant, and each comes with the distance to the position where it occurs. The largest of the four is highlighted.

**Where the change is.** The plot shows the change in score at every position within 300 letters of the variant.

## A worked example

Press the **CDKN2C** example and choose **M2-S**. The variant changes the first letter of an intron, the `G` of the `GT` that marks a donor site, so it should destroy that donor.

| | Donor loss (`DS_DL`) | Where |
|---|---|---|
| Base model | 0.011 | 2 letters before the variant |
| M2-S | 0.784 | 2 letters before the variant |

Both models name the same kind of change at the same place. They differ in how strongly. The base model barely scored this donor to begin with, so it has little to lose. M2-S recognised the donor in the reference sequence and reports its loss clearly.

## What the page does not tell you

- **It handles single-letter changes only.** Insertions and deletions shift the positions after them, and the position-by-position subtraction no longer lines up.
- **A delta score is not a statement about disease.** It says the model expects splicing to change nearby. Whether that change is harmful is a separate question.
- **The meta model runs here on sequence and base scores, without its evidence channels.** That is what lets the page work for any gene without preparation. It also means the numbers will differ somewhat from a run with evidence switched on. Use the page to explore, and the [variant analysis pages](../variant_analysis/README.md) for measured results.

**Back to: [the Lab overview](README.md)**
