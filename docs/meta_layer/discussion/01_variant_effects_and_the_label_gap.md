# Why a yes-or-no label cannot teach where splicing changes

Some genetic variants change how a gene is spliced. Predicting which ones, and what they do, is one of the main clinical uses of a splice-site model.

The predecessor of this project, Meta-SpliceAI, spent four experiments on that problem and did not solve it. Their original write-ups are kept in the [Meta-SpliceAI archive](../meta-spliceai-archive/experiments/README.md), and each is linked below where its result is quoted. This page tells that story, because the reason it failed is more useful than the result: the labels that exist answer a different question from the one we want answered. That observation is what later shaped M4.

To follow it you need to know what a training label is and what a correlation coefficient measures. A **donor** is the position where an intron starts and an **acceptor** is where it ends.

*Part of the [design discussions](README.md). Next: [from splice sites to junctions](02_from_sites_to_junctions.md).*

---

## 1. The goal, and the label that was available

**The goal.** Given a variant, say what it does to splicing: which splice site is weakened or created, where, and by how much.

**The label.** SpliceVarDB is a curated database of about 50,000 variants whose effect on splicing was tested in the laboratory. For each one it records a verdict.

| What we would like to know | Is it in the database? |
|---|---|
| Which variant, and where it sits | yes |
| Does it affect splicing? | **yes**: splice-altering, not splice-altering, or uncertain |
| Which splice site is affected | no |
| Is a site gained or lost? | no |
| Donor or acceptor? | no |
| How large is the effect? | no |
| What transcript results | no |

So the label is one word per variant. Knowing that a variant is "splice-altering" says that something happens, not what, where or how much. The variant might destroy a splice site's core motif, weaken the sequence around it, create a new site nearby, or disturb a regulatory element hundreds of bases away.

## 2. Four attempts

Each experiment tried a different way to get from that one-word label to a useful prediction. The numbers in this section are the predecessor's, as recorded in its experiment reports.

| | What was trained | Result | What it showed |
|---|---|---|---|
| [1](../meta-spliceai-archive/experiments/001_canonical_classification/README.md) | a classifier for known splice sites, hoping it would react to variants | 99% accurate on known sites, yet flagged only 17% of splice-altering variants, where the base model alone flagged 67% | recognising known sites is the wrong practice task |
| [2](../meta-spliceai-archive/experiments/002_delta_prediction/README.md) | a model to predict the base model's own score change between the reference and altered sequence | correlation 0.38 | a target copied from the base model cannot beat the base model |
| [3](../meta-spliceai-archive/experiments/003_binary_classification/README.md) | a classifier for the database's yes-or-no verdict, from sequence alone | AUC 0.61, F1 0.53 | there is a signal, and it is weak |
| [4](../meta-spliceai-archive/experiments/004_validated_delta/README.md) | experiment 2, with the target forced to zero whenever the database says "no effect" | correlation 0.41, the best | cleaning the target helped more than any change of network |

### Attempt 1: learn known sites, hope it transfers

A model that reads sequence together with base-model scores learned to classify positions as donor, acceptor or neither, on balanced classes, and reached 99% accuracy.

Shown variants, it noticed 17% of the splice-altering ones. The base model on its own noticed 67%, so the extra training made things worse ([report](../meta-spliceai-archive/experiments/001_canonical_classification/README.md)). It had never seen an altered sequence in training, and its objective rewarded confident answers on textbook sites, which works against sensitivity to small disturbances.

**Lesson:** being good at "is this a known splice site?" says little about "did this change alter splicing?".

### Attempt 2: predict the base model's change in score

Run the base model on the reference sequence and on the altered one, take the difference, and train a network to predict that difference.

Several loss functions were tried. The one that worked best penalised under-prediction more than over-prediction, which keeps the network from answering "no change" for everything, since most variants do nothing.

The ceiling was structural. The target *is* the base model's opinion. Where the base model wrongly reports a change, the network is trained on that error. A student graded against the teacher's answers cannot learn what the teacher gets wrong.

**Lesson:** the quality of the target was the limit, not the network or the loss. ([Report](../meta-spliceai-archive/experiments/002_delta_prediction/README.md); [method notes](../meta-spliceai-archive/methods/PAIRED_DELTA_PREDICTION.md).)

### Attempt 3: predict the verdict directly

Use the laboratory verdict itself as the label: given the sequence around a variant and the two bases involved, is it splice-altering?

AUC 0.61 means the surrounding sequence does carry some information. F1 0.53 means it is not usable. Three reasons were identified: the window was 501 bases, too short to see regulatory elements that act from further away; the model had no base-model scores to build on; and the variant was described only by its two bases, with no sense of where it sat relative to a splice site.

A follow-on plan to predict the type and position of the effect was gated on this step reaching F1 0.7. It did not, so those steps were never run. ([Report](../meta-spliceai-archive/experiments/003_binary_classification/README.md).)

### Attempt 4: trust the two sources for what each is good at

The fourth experiment mixed the two kinds of information:

- if the database says **splice-altering**, use the base model's score change as the target;
- if it says **not splice-altering**, force the target to zero;
- if it is uncertain, leave the variant out.

The reasoning is an asymmetry. When a variant really does alter splicing, the base model's change is probably pointing the right way even if its size is off. When a variant does nothing, any change the base model reports is an error by definition, and the laboratory verdict can overrule it.

This gave the best correlation, 0.41, with a network almost identical to attempt 3's. The gain came from the target.

Its limits are worth stating plainly. The 0.41 is measured on splice-altering variants only; at telling altering from non-altering variants the model scored AUC 0.58. It was trained on about 2,000 of the 50,000 available variants. And for a variant whose effect the base model misses entirely, the target is still close to zero, so the model has no way to discover what the base model cannot see. ([Report](../meta-spliceai-archive/experiments/004_validated_delta/README.md); [method notes](../meta-spliceai-archive/methods/VALIDATED_DELTA_PREDICTION.md).)

## 3. The ladder of labels

Set side by side, the four attempts show one thing: the questions about a splicing change form a ladder, and the labels sit on the wrong rung.

![A ladder of six questions about a splicing change, from which positions are splice sites down to how much usage changes, with the source and abundance of labels for each. The label available for variants sits at level 1, while a useful prediction must answer levels 3 and 3.5](../../images/label-ladder.svg)

***Figure 1.** Six levels of question about a splicing change, and where a label for each could come from. The yellow row is the yes-or-no label that was available for variants. The blue rows are what a useful prediction has to say. The gap between them is the whole difficulty: a yes-or-no label cannot say where the change is, or which donor pairs with which acceptor.*

Laboratory verdicts live at Level 1. A useful prediction lives at Level 3 and below. The experiments tried to bridge the two with the base model's own scores, which supplies a noisy Level 3 signal, but only for effects the base model already half-detects.

This is why the problem is not ordinary supervised learning. In the ordinary case you have examples of the answer you want. Here you have examples of a coarser answer and must somehow recover the finer one.

## 4. Four ways to frame the problem

With the ladder in view, four framings were sketched. They differ in what the model outputs and in how they cope with the missing rungs.

| | The idea | How it copes with missing labels |
|---|---|---|
| **A. Conditional landscape** | predict the full per-position splice scores *given* a perturbation; the change is the difference from the unperturbed prediction | free constraints: no change for variants known to do nothing; changes should touch few positions |
| **B. Latent state** | one part of the model learns what makes a position splice-competent from abundant ordinary labels; a second, small part learns how a perturbation shifts that | splits a well-labelled problem from a poorly labelled one |
| **C. Contrastive** | learn representations in which altering variants move a position and non-altering ones do not | learns structure without needing position labels |
| **D. General perturbation** | treat variants, protein binding, drugs and tissue state as instances of one thing | pools supervision across kinds of perturbation |

Two points from that comparison turned out to matter.

**Predict the landscape, not the correction.** A model that outputs a correction to the base model can only adjust what the base model already reports. A model that outputs its own landscape under a stated condition can report a site the base model scores at zero.

**Separate knowing splice sites from knowing perturbations.** These are two learning problems with very different amounts of data. Mixing them wastes the plentiful labels on the scarce problem.

## 5. What happened since

This analysis was written in March 2026. Here is where each thread went.

**The framing carried forward, with a different perturbation.** M4 adopts the core of framings A and B: the cause of the change is an input to the model, and a trunk that already recognises splice sites is adjusted by a description of what was perturbed. The perturbation in active work is the knockdown of an RNA-binding protein, not a variant. See [what each model asks](../methods/00_model_variants_m1_m4.md) and the [M4 design](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/position_level/02_model_architecture.md).

**The labels moved to the bottom of the ladder.** Knockdown experiments come with RNA sequencing of treated and control cells, so the change in a site's usage can be measured directly at every position: Level 4, with position included. That removes the need to climb from Level 1. See [how the label is built](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/position_level/01_usage_labels.md).

**Variants are still waiting on labels.** The variant branch of M4 is named and not started, for exactly the reason this page describes: there is almost no data recording the measured, per-position splicing change caused by a variant. Scoring a variant by running a model on both sequences works today and is used for benchmarks, but it is not trained on variant effects. See the [variant analysis notes](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/variant_analysis/results/m4_variant_arm_status.md).

**Not built:** the contrastive framing, the multi-task framing across perturbation types, and the specific constraints proposed for variants (zero change for known non-altering variants, and sparse changes).

## 6. What still stands

- **Check which rung your labels are on before choosing a model.** Four experiments differed mostly in architecture and loss, and what moved the result was the target.
- **A target derived from a model inherits that model's blind spots.** It can sharpen what the model sees and cannot reveal what it misses.
- **Asymmetric trust is a usable trick.** Two imperfect sources can be combined by taking from each only what it is reliable for.
- **A coarse label is not a weak version of a fine one.** "Something changed" does not contain "where", however much of it you collect.
