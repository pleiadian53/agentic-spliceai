# The meta layer

A base model reads DNA and scores every nucleotide as a donor splice site, an acceptor splice site, or neither. The meta layer sits on top of it and re-reads those scores in the light of measured evidence: conservation, chromatin state, RNA-seq junction reads and protein binding.

The base model is a slot, not a fixed choice. Any model that returns the three scores per nucleotide can fill it, such as OpenSpliceAI, SpliceAI, or a predictor built on a genomic foundation model. The measured results here use OpenSpliceAI.

![One stretch of DNA with three positions. The base model scores a canonical site 0.97, a real site outside the reference transcript 0.05 and a look-alike motif 0.40. Evidence rows show what was measured at each. The meta layer returns 0.99, 0.86 and 0.03](../images/meta-layer-overview.svg)

***Figure 1.** What the meta layer does at three positions on one stretch of DNA. The base model, reading sequence only, scores each position. The meta layer reads the sequence, those scores and the measured evidence together, raises the real site the base model scored low and lowers the look-alike that has no support. Its answer keeps the base model's format: a donor, acceptor and neither score for every nucleotide. Values are illustrative.*

Four models share this design and ask four different questions of a position: is it a canonical site (M1), a site outside the reference transcript (M2), a site in no annotation (M3), and how does its use change under a perturbation (M4).

## Where to start

| If you want | Read |
|---|---|
| What each model asks, in ten minutes | [the four models](methods/00_model_variants_m1_m4.md) |
| The whole system on one page | [system architecture](ARCHITECTURE.md) |
| How the network works | [how the meta layer works](../system_design/meta_layer_architecture.md) |
| What was measured | [results](../results/meta_layer/README.md) |
| How to train and evaluate one | [workflow series](../workflows/meta_layer/README.md) |

## Sections

### [Results](../results/meta_layer/README.md)

What came out, model by model, with how each number was measured.

- [M1, canonical sites](../results/meta_layer/m1_canonical.md)
- [M2, alternative sites](../results/meta_layer/m2_alternative.md), with supplements on [what the annotations cover](../results/meta_layer/m2_annotations.md) and [what carries the result](../results/meta_layer/m2_ablation.md)
- [M3, novel sites](../results/meta_layer/m3_novel.md)

### Methods

How each model is set up, and why.

- [The four models: what each asks](methods/00_model_variants_m1_m4.md)
- [The annotation is a modelling decision](methods/02_annotation_driven_splice_prediction.md)
- [M2: six ways to pose it, and the one that was taken](methods/05_m2_variant_formulations.md)
    - supplement: [a tissue-conditional M2, and how the M4 form expresses it](methods/05a_conditional_m2.md)
- [M3: how the novel-site model is set up](methods/06_m3_novel_site_formulation.md)
- [M4K-S: predicting how splicing changes when a regulator is lost](methods/07_m4_perturbation_response.md)
- [Naming convention](methods/naming_convention.md)

### [Design discussions](discussion/README.md)

Three essays on questions that had to be answered before the models could be designed, each ending with what happened afterwards.

- [Why a yes-or-no label cannot teach where splicing changes](discussion/01_variant_effects_and_the_label_gap.md)
- [From splice sites to junctions: the pairing problem](discussion/02_from_sites_to_junctions.md)
- [Where labels for induced splicing can come from](discussion/03_data_sources_and_related_tools.md)

### M4, perturbation response

M4 is in active research. Its method is summarised in [M4K-S](methods/07_m4_perturbation_response.md); the full working notes live with the research code and are promoted here as they mature: [overview](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/README.md), [the label](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/position_level/01_usage_labels.md), [the model design](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/position_level/02_model_architecture.md).

### History

The predecessor project, Meta-SpliceAI, is kept for reference. The [Meta-SpliceAI archive](meta-spliceai-archive/experiments/README.md) holds its four experiments on variant effects and their [method notes](meta-spliceai-archive/methods/README.md), which the first design discussion summarises.

## Code

| What | Where |
|---|---|
| The network | `src/.../meta_layer/models/meta_splice_model_v3.py` |
| Evidence extraction | `src/.../features/dense_feature_extractor.py` |
| Disk-backed dataset | `src/.../meta_layer/data/sequence_level_dataset.py` |
| Training | `examples/meta_layer/shared/01_train_sequence_model.py` |
| Evaluation | `examples/meta_layer/shared/02_evaluate_sequence_model.py` |
| Figures on these pages | `scripts/docs/make_meta_layer_figures.py` |
