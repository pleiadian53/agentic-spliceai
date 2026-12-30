# The four meta-layer models: what each one asks

The meta layer sits on top of a frozen base model (for example OpenSpliceAI, SpliceAI, or a SpliceBERT-derived splice-site predictor) and refines its per-nucleotide splice-site scores using measured evidence. Four models share that design, and they are not four versions of one task.

![One stretch of DNA with three positions. The base model scores a canonical site 0.97, a real site outside the reference transcript 0.05 and a look-alike motif 0.40. Evidence rows show what was measured at each. The meta layer returns 0.99, 0.86 and 0.03](../../images/meta-layer-overview.svg)

***Figure 1.** What the meta layer does at three positions on one stretch of DNA. The base model, reading sequence only, scores each position. The meta layer reads the sequence, those scores and the measured evidence together, raises the real site the base model scored low and lowers the look-alike that has no support. Its answer keeps the base model's format: a donor, acceptor and neither score for every nucleotide. Values are illustrative.*

The base model is a slot, not a fixed choice: any model that returns a donor, acceptor and neither score for every nucleotide can fill it, including a predictor built on a genomic foundation model. Three are registered today. The measured results in this documentation use OpenSpliceAI, as one instance of that slot.

![Four base models on the left, SpliceAI, OpenSpliceAI, a SpliceBERT-derived predictor and a placeholder for any other, all feeding one contract: three probabilities per nucleotide for donor, acceptor and neither. The meta layer, evaluation, variant scoring and the Lab UI consume that format](../../images/base-model-slot.svg)

***Figure 2.** The base model is a slot. Any model that returns a donor, acceptor and neither probability for every nucleotide can fill it. Everything on the right reads that same table, so adding a base model is a registration step and nothing downstream has to change. One caveat: a meta model learns from one base model's scores, so pairing it with a different base model means retraining it.*

This page is the orientation: what each model asks, what distinguishes them, and where the detail lives. It links out rather than restating, so it should stay short enough to read in one sitting.

| Looking for | Go to |
|---|---|
| Measured results and current status | [results index](../../results/meta_layer/README.md) |
| The network, the blend, the nine channels | [meta layer architecture](../../system_design/meta_layer_architecture.md) |
| Why a model is named what it is | [naming convention](naming_convention.md) |

!!! note "Models and evaluation protocols are different things"
    M1 to M4 name **models**, defined by what they train on. Eval-MANE, Eval-Ensembl-Alt and the rest name **evaluation protocols**. A single trained model can be run under several protocols, which is how M1-S gets scored on alternative sites even though it never trained on them.

---

## 1. Four questions, four purposes

Four people come to a splice-site model wanting different things.

1. A molecular biologist asks *"where are the splice sites in this gene?"* and needs to be right about the sites every reference already agrees on.
2. A genomics researcher asks *"which other splice sites does this gene use, beyond its one reference transcript?"* and needs the sites that a broader catalogue (Ensembl or GENCODE) lists and the reference set (MANE) leaves out.
3. A computational biologist asks *"are there splice sites here that no database records?"* and has no label to train on at all.
4. A precision-medicine team asks *"what changes in splicing when this regulator is lost, or this variant is present?"* and needs a prediction about a condition the reference genome does not describe.

The four differ in purpose, and with it in what evidence exists, what counts as ground truth, and how rare the positive signal is. One model serving all four would compromise on all four, so each has its own.

![The same four-exon gene drawn four times, once per question: the sites a curated annotation contains, an alternative site in a broader annotation, a cryptic exon in no annotation, and a site used only after a regulator is knocked down](../../images/agentic-spliceai-task-hierarchy.svg)

***Figure 3.** One locus, four questions. M1 marks the sites a curated annotation already contains, M2 the alternative sites a broader annotation adds, M3 sites no annotation lists, and M4 what changes under a perturbation.*

They also differ in how much has been recorded to learn from. M1 has a curated annotation, M2 a broader one, M3 only sequencing reads at positions no annotation lists, and M4 only experiments that measure a change. Each model's design follows from what its question has to work with, as section 4 sets out.

## 2. Two model lines: `-P` and `-S`

The naming allows each variant two forms.

| Suffix | Input | Output | Purpose |
|---|---|---|---|
| **-P**, position-level | pre-selected positions with tabular features | one 3-class prediction per position | baselines and feature-importance work |
| **-S**, sequence-level | an arbitrary DNA sequence | `[L, 3]` per nucleotide | the practical predictor |

**Position-level models** score positions somebody already chose, usually about 1% of the genome sampled for tractability. They are good for asking which features matter, and they are not splice predictors.

**Sequence-level models** follow the same contract as SpliceAI and OpenSpliceAI: sequence in, a donor, acceptor and neither score for every nucleotide out. Everything downstream, from evaluation to variant scoring to the Lab UI, consumes that contract unchanged.

The distinction matters most from M2 onward. You cannot pre-select the interesting positions when the whole point is to find positions the base model missed. A position-level model needs someone to nominate query points, which assumes the answer.

Every promoted model is `-S`. The only `-P` model that was built is **M1-P**, an XGBoost baseline for canonical sites; M2-P and M3-P are names the convention allows and nobody trained.

## 3. The shared foundation

All four build on one feature-engineering pipeline, and it produces two different things that are easy to confuse.

**The dense channels** are what the sequence models actually read: nine values at **every** nucleotide.

![Nine tracks aligned under a window of DNA that contains the end of an exon and its donor site. Conservation tracks are high over the exon, histone and accessibility tracks form broad humps, the two junction tracks are empty except for a sharp mark at the donor site, and the protein-binding track shows blocks near the site](../../images/meta-layer-evidence-channels.svg)

***Figure 4.** The nine evidence channels, drawn over one stretch of DNA that contains the end of an exon and its donor site. Junction reads mark a single base, while histone and accessibility signals spread over hundreds of bases. M1-S and M2-S read all nine. M3-S reads seven, because the two junction rows (in red) are its training label and it must not see them. Shapes are schematic.*

| Channels | Evidence |
|---|---|
| `phylop_score`, `phastcons_score` | conservation across species |
| `h3k36me3_max`, `h3k4me3_max` | histone marks |
| `atac_max`, `dnase_max` | chromatin accessibility |
| `junction_log1p`, `junction_has_support` | RNA-seq junction reads |
| `rbp_n_bound` | RNA-binding proteins bound |

**The tabular feature table** is a wider set, roughly 100 columns across nine modality groups, computed at *sampled* positions for the `-P` models and for feature-importance studies. It includes derived base-score statistics, annotation context and sequence summaries that the dense path does not carry.

These are not interchangeable, and a claim about one does not transfer to the other. The [feature catalog](../../multimodal_feature_engineering/feature_catalog.md) describes the table; the [architecture page](../../system_design/meta_layer_architecture.md) describes the channels.

A tenth group, features from a genomic foundation model, is implemented for the table and switched off; no promoted model uses it.

**The junction toggle.** RNA-seq junction reads play different roles in different models, and that single switch is what separates recognising known alternative sites from discovering unknown ones.

![Two panels. For M1-S and M2-S, RNA-seq junction reads sit among the inputs and the label is annotated splice sites. For M3-S, junction reads are removed from the inputs and become the label](../../images/meta-layer-junction-role.svg)

***Figure 5.** The same junction reads play opposite roles. For M1-S and M2-S they are an input. For M3-S they define the label, so they are taken out of the inputs: a model that could read them would simply copy its answer. Moving them from input to label is a configuration change, not a new network.*

## 4. The four models

### M1, canonical sites

**Asks:** is this one of the splice sites every reference agrees on?
**Labels:** MANE, the same annotation the base model trained on.
**Junction reads:** an input.

M1 changes only the inputs while holding the labels fixed, which makes it the control experiment of the meta layer. It establishes that refinement does not damage what already works before harder tasks are attempted.

→ [M1 results](../../results/meta_layer/m1_canonical.md)

### M2, alternative sites

**Asks:** is this a site a broader annotation records but the reference transcript omits?
**Labels:** Ensembl.
**Junction reads:** an input, and the load-bearing one.

M2 changes the labels as well as the inputs, which is why it is a separate model rather than a retrained M1. Refining a model with the annotation that created its blind spot cannot close the blind spot.

M2-S is trained on Ensembl and tested on genes it never saw, so what it shows is that a broader annotation teaches the model to find alternative sites in new genes. GENCODE, which is broader still, has so far been used only as a second evaluation set, not for training.

→ [M2 results](../../results/meta_layer/m2_alternative.md) · [which annotations cover what](../../results/meta_layer/m2_annotations.md) · [what carries the result](../../results/meta_layer/m2_ablation.md) · [variant formulations](05_m2_variant_formulations.md)

### M3, novel sites

**Asks:** is this a site no annotation records at all?
**Labels:** RNA-seq junction evidence.
**Junction reads:** the **target**, so they are removed from the inputs (seven channels, not nine).

Without that removal the model could copy its own label. Novelty is decided afterwards, by checking predictions against the annotations. Scoring is the hard part, and is done against independently collected truth.

→ [M3 results](../../results/meta_layer/m3_novel.md) · [novel-site formulation](06_m3_novel_site_formulation.md)

### M4, induced splice sites and splicing change

**Asks:** when something perturbs the cell, how does splicing change? Which sites are used more or less, and which sites appear that were silent before?
**Labels:** experiments that measure a perturbed state against a reference state, not annotation.
**Junction reads:** the measurement the label is built from.

The sites that switch on only under a perturbation are called **induced** sites. They are in no annotation and are not used in normal cells, so none of the other three models can be asked about them.

M4 is a family. The members share one design, in which the cause of the change is an input to the model, and differ in the kind of cause, because each kind needs its own experiments and its own way of describing the cause.

| Variant | The cause | State |
|---|---|---|
| **M4K** | a splicing regulator is knocked down | **being built first**, as M4K-S; this is where measurements of both states exist at scale |
| **M4V** | a genetic variant is present | named; waits for measured per-position labels |
| **M4D** | a drug is applied | named; not started |
| others | stress, a disease state, a change of cell type | the design leaves room for them |

More variants are expected as data for other kinds of cause become usable. The suffix says how a variant reads its input: `-S` for sequence, position by position.

M4 is also the one model whose output does not fit the `[L, 3]` contract, because it predicts a change relative to a reference condition rather than a probability.

!!! info "Current status"
    For M4K-S, the labels are built for a first knockdown dataset, and the model is designed and not yet trained. The dataset is expected to grow, and a model will follow, so the counts and the state of the work are kept in one place and not repeated here: the status box at the top of [M4K-S: the method](07_m4_perturbation_response.md).

An earlier study at the event level, scoring changes for pre-defined splicing events, is kept as a parked baseline. Its figures describe that study and are not M4's results.

→ [M4K-S: the method](07_m4_perturbation_response.md) · [the knockdown data](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/position_level/01a_knockdown_data.md) · [the label](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/position_level/01_usage_labels.md) · [the model design](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/position_level/02_model_architecture.md)

## 5. What stays the same across all four

One architecture, one contract, one feature pipeline. What changes is the labels, the role of junction evidence, and the evaluation protocol.

| | M1-S | M2-S | M3-S | M4K-S |
|---|---|---|---|---|
| State | promoted | promoted | research deliverable | designed, not trained |
| Training labels | MANE | Ensembl | junction evidence | knockdown experiments |
| Junction reads are | input | input | **target** | the measurement the label is built from |
| Dense channels | 9 | 9 | 7 | in design |
| Extra input | none | none | none | which regulator was knocked down |
| Output per nucleotide | 3 scores | 3 scores | 3 scores | a change in usage, not a probability |

The table lists the sequence-level models, one per question. Other members of each family: M1-P (a tabular baseline, built), M3-R and M3-anchor (research variants on the [M3 page](../../results/meta_layer/m3_novel.md)), and M4V and M4D (named, not started).

Switching M3's junction channels from input to target is a configuration change, not a new architecture. The network is described once on the [architecture page](../../system_design/meta_layer_architecture.md).

## 6. One expectation that did not survive measurement

The original design predicted that multimodal evidence would matter more at every step from M1 to M4, on the reasoning that as base scores weaken, context has to carry more.

That is not what happened.

- For **M2** it holds emphatically. Blanking the evidence channels removes the entire lift over the base model.
- For **M3** it fails. The same channels add about 0.016 to within-gene novel-site ranking, and a candidate refiner built on them trained to AUC 0.88 and then tied the base model outright.

The reason is that conservation, chromatin and binding tracks are measured over windows far wider than the spacing between candidate positions inside a gene, so they barely vary across them. They carry **locus-level** information, which helps answer "is this the kind of place a site occurs" and cannot answer "which base is the site".

Discovery needs position-level evidence. That finding, more than any single score, sets the direction for what comes next.

→ [the decomposition](../../results/meta_layer/m3_novel.md) · [the M2 ablation](../../results/meta_layer/m2_ablation.md)

## 7. Where to read next

**Methods series**, in order:

| | Page | Topic |
|---|---|---|
| 00 | this page | what each model asks |
| 02 | [the annotation is a modelling decision](02_annotation_driven_splice_prediction.md) | training labels and evaluation sets as separate choices |
| 05 | [M2: six ways to pose it](05_m2_variant_formulations.md) | the candidate ways to train and evaluate M2, and which was taken |
| 05a | [a tissue-conditional M2](05a_conditional_m2.md) | supplement to 05: M2 for a stated tissue, written in M4K-S's form |
| 06 | [M3 novel-site formulation](06_m3_novel_site_formulation.md) | how the novel-site model is set up and scored |
| 07 | [M4K-S: change under a knockdown](07_m4_perturbation_response.md) | the label, the design and how it will be judged |
| — | [naming convention](naming_convention.md) | models vs evaluation protocols |

The numbering has gaps because three earlier pages moved. They are now the [design discussions](../discussion/README.md): essays on the label gap for variant effects, on pairing sites into junctions, and on where labels for induced splicing come from.

**In the codebase:**

| What | Where |
|---|---|
| The network | `src/.../meta_layer/models/meta_splice_model_v3.py` |
| Dense feature extraction | `src/.../features/dense_feature_extractor.py` |
| Disk-backed dataset | `src/.../meta_layer/data/sequence_level_dataset.py` |
| Training | `examples/meta_layer/shared/01_train_sequence_model.py` |
| Evaluation | `examples/meta_layer/shared/02_evaluate_sequence_model.py`, `m2/01_...`, `m3/01_...` |

**Predecessor.** Meta-SpliceAI ran four experiments on variant-level splice prediction. Their finding was that label quality, not model capacity, was the bottleneck; the story is told in [why a yes-or-no label cannot teach where splicing changes](../discussion/01_variant_effects_and_the_label_gap.md), and the original reports are in the [Meta-SpliceAI archive](../meta-spliceai-archive/experiments/README.md).

**External.** Jaganathan et al., *Cell* 2019 (SpliceAI). Chao et al., *bioRxiv* 2025 (OpenSpliceAI). GTEx Consortium, *Science* 2020.
