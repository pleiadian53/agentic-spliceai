# Meta-layer results

The meta layer sits on top of a frozen base model and refines its per-nucleotide splice-site scores using measured evidence. Four models share that design and ask four different questions about a position.

This page is the index: what each model asks, what came out, and the conventions that make the numbers comparable. Each model has its own page that builds its result up from scratch.

!!! info "Results, not recipes"
    The [meta-layer workflow series](../../workflows/meta_layer/README.md) tells you *how* to produce and evaluate these models. This series tells you *what came out*.

---

## The four questions

| | The question | Labels come from | Status |
|---|---|---|---|
| **[M1](m1_canonical.md)** | Is this one of the splice sites every reference agrees on? | MANE | promoted |
| **[M2](m2_alternative.md)** | Is it a site a broader annotation records but the reference transcript omits? | Ensembl | promoted |
| **[M3](m3_novel.md)** | Is it a site no annotation records at all? | RNA-seq junction evidence | research |
| **M4** | How does splicing change under a perturbation, and which sites does it induce? | perturbation experiments | research, no trained model; the knockdown variant, M4K-S, is first |

The four serve different purposes. They also differ in how much has been recorded to learn from: a curated annotation for M1, a broader one for M2, only sequencing reads for M3, and only experiments that measure a change for M4.

## What came out

| Model | Measured against | Result | Base model |
|---|---|---|---|
| **[M1-S](m1_canonical.md)** | MANE sites, 5,459 held-out genes, every position | macro PR-AUC **0.991**; at best-F1, 3,092 false calls and 2,787 misses | 0.982; 4,672 and 5,556 |
| **[M2-S](m2_alternative.md)** | Ensembl-only sites, 14,724 held-out genes, against all background | alt-site PR-AUC **0.453**; **59%** of them found at best-F1 | 0.224; 25% |
| **[M3-v1](m3_novel.md)** | independent long-read and disease truth, held-out chromosomes | D1 precision@5 **0.335**; D2 recall@20 **0.79** | 0.277; 0.51 |
| **[M3-anchor](m3_novel.md)** | the same, with disease anchors folded into training | D2 recall@20 **0.86**, D1 unchanged | not promoted |
| **[M3-R](m3_novel.md)** | the same, as a candidate refiner | **ties the base model**: a reported negative worth reading | not promoted |
| **M4** | planned: held-out regulators on held-out genes | no model result yet; per-position labels built for a first knockdown dataset ([status](../../meta_layer/methods/07_m4_perturbation_response.md)) | no perturbation input |

**The one-line story.** On canonical sites the base model is already strong and the meta layer removes about half its remaining misses. On annotated sites outside the reference transcript, the task where multimodal refinement earns the most, it roughly doubles what the base model finds while still leaving four in ten unfound. On genuinely unannotated sites a learned recognizer helps, but the evidence channels on their own do not, for a reason that turns out to explain several earlier puzzles: they carry [locus-level, not position-level](m3_novel.md) information.

**Which signals earn the M2 lift** is a separate question with its own page, [modality attribution](m2_ablation.md). Short answer: the evidence, and within it the RNA-seq junction reads.

## How to read these numbers

Four conventions are applied on every page.

**PR-AUC, not accuracy.** Splice sites are well under 1% of positions, so accuracy is uninformative. PR-AUC needs no threshold. Its floor is not 0.5 but the prevalence of the target, which is about 1 in 6,800 for canonical sites and 1 in 17,200 for alternative ones, so these numbers are read against a floor near zero rather than near a half. ([Why](../../workflows/meta_layer/06_evaluation.md).)

**Every position counts.** PR-AUC is computed over all positions of all test genes, with no sampling of the background, because precision depends on how many negatives are in the pool.

**Each model is scored at its own operating point.** A base model and a meta model refined from it have differently shaped score distributions, so one shared cutoff flatters whichever it happens to suit. When error counts appear they are at each model's own best-F1 threshold, and the threshold is named. Counts at a fixed 0.5 are never used.

**Discovery is scored anti-circularly.** For M3, evaluating against the annotation the model trained on would measure label reproduction. M3 is scored on independently collected truth with annotated positions subtracted first.

## Leakage control

Test genes sit on chromosomes 1, 3, 5, 7 and 9, never trained on. Genes with close sequence relatives in the training set are additionally removed from validation and test, so a result cannot come from a memorised paralog. On the Ensembl evaluation that removes 2,975 of 17,699 candidate test genes.

## Model files

| Model | Checkpoint | Note |
|---|---|---|
| M1-S | `m1s_v4_cleanannot` | promoted, canonical |
| M2-S | `m2s_v4_cleanannot` | promoted, alternative |
| M3-v1 | `m3_v1` | best general novel-site ranker |
| M3-anchor | `m3s_anchorpos` | improves held-out SF3B1; single chromosome split, not promoted |
| M3-R | `m3r_candidate_refiner` | reported negative; its pooled AUC is reusable as locus triage |

Naming follows `<variant>.<architecture>.<corpus>`, set out in the [naming convention](../../meta_layer/methods/naming_convention.md).

## Pages

- **[M1, canonical sites](m1_canonical.md)**: does refining help where the base model is already strong?
    - supplement: **[M1-P, a tabular baseline](m1p_tabular_baseline.md)**: which kinds of evidence matter, and by how much?
- **[M2, alternative sites](m2_alternative.md)**: finding the sites a reference transcript leaves out.
    - supplement: **[which annotations cover what](m2_annotations.md)**: what the base models were trained on, and why half the target set is non-coding genes.
    - supplement: **[what carries the M2 result](m2_ablation.md)**: the evidence, or the broader annotation?
- **[M3, novel sites](m3_novel.md)**: finding sites no annotation records, and how to score that honestly.
- **M4, perturbation response** (on GitHub): [the knockdown data](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/position_level/01a_knockdown_data.md), [the label](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/position_level/01_usage_labels.md), [the model design](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/position_level/02_model_architecture.md). An earlier event-level study, which graded changes for pre-defined splicing events, is kept as a [parked baseline](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/event_level/README.md); its figures describe that study and are not M4's results.
