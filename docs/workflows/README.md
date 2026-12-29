# Workflows

A workflow page is a procedure: the commands to run, in order, with what each one reads and writes and how to check it. The reasoning behind the methods is on the [methods pages](../meta_layer/methods/00_model_variants_m1_m4.md), and the measured outcomes are on the [results pages](../meta_layer/results/README.md).

## Building a meta model

The **[meta-layer workflow](meta_layer/README.md)** goes from an annotation file and a reference genome to a trained, evaluated and registered model.

![The workflow as two rows of cards. The main path has six cards: labels, base scores, evidence and features, training, evaluation, and reporting. A branch for novel sites leaves after the third card and has its own label curation, training and evaluation.](../images/workflow-pipeline.svg)

***Figure 1.** The meta-layer workflow. Each card is one page of that series, and the stage numbers match the file names. The main path builds M1-S and M2-S. The branch after stage 3 builds the novel-site model, and stage 8 is an optional way to run the heavy stages.*

The main path builds M1-S (canonical sites) and M2-S (alternative sites):

1. [Labels](meta_layer/01_data_preparation.md): from an annotation file to a table of known splice sites
2. [Base scores](meta_layer/02_base_scoring.md): the base model's three probabilities at every nucleotide
3. [Evidence and features](meta_layer/03_feature_engineering.md): conservation, chromatin, junction reads and protein binding
4. [Training M1-S](meta_layer/04_training_m1s.md) and 5. [Training M2-S](meta_layer/05_training_m2s.md)
6. [Evaluation](meta_layer/06_evaluation.md): the meta model against the base model on held-out genes
7. [Reporting and promotion](meta_layer/07_reporting.md): cross-checked numbers, a provenance record, a registry entry
8. [GPU pods](meta_layer/08_gpu_pods.md), optional: running the heavy stages on a rented GPU

M3 (novel sites) reuses stages 1 to 3 and then has its own branch, because a site that no annotation lists cannot be labelled from an annotation or tested against one:

9. [Labels for M3](meta_layer/09_m3_label_curation.md): positives from sequencing reads, and two truth sets kept aside
10. [Training M3](meta_layer/10_training_m3.md): the main model and a smaller candidate model
11. [Evaluating M3](meta_layer/11_m3_evaluation.md): ranking inside each gene, against independent truth

## Testing what a model relies on

The **[ablation workflow](ablation/README.md)** removes one kind of evidence at a time and measures what is lost. It applies to any trained meta model.

## Related pages

- [Running a base model](../base_layer/01_running_a_base_model.md): the base layer on its own
- [Data preparation CLI](../base_layer/06_data_preparation_cli.md): the data-processing commands
- [Agency patterns](../agency/MEMORY_PATTERNS.md): memory patterns for agentic workflows
