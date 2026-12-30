# The meta-layer workflow: from an annotation file to an evaluated model

This series walks through building a meta model end to end. It starts from two files you can download (a gene annotation and a reference genome) and ends with a trained model, its scores on genes it has never seen, and an entry in the registry that lets the rest of the system find it by name.

Each page is one stage. A stage page tells you what the stage is for, the command that runs it, what it reads, what it writes, and how to check the result before moving on. The reasoning behind the design lives on the [methods pages](../../meta_layer/methods/00_model_variants_m1_m4.md), and the measured outcomes live on the [results pages](../../results/meta_layer/README.md). This series is the procedure that connects them.

![The workflow as two rows of cards. The main path has six cards: labels, base scores, evidence and features, training, evaluation, and reporting. A branch for novel sites leaves after the third card and has its own label curation, training and evaluation.](../../images/workflow-pipeline.svg)

***Figure 1.** The workflow. Each card is one page of this series, and the stage numbers match the file names. The main path builds M1-S and M2-S. The branch after stage 3 builds the novel-site model, and stage 8 is an optional way to run the heavy stages.*

## Which model does which path build?

The meta layer has four models, each answering a different question about a splice site. This series covers three of them.

| Model | Question it answers | Path in this series |
|---|---|---|
| **M1-S** | Where are the canonical splice sites? | Stages 1 to 7 |
| **M2-S** | Where are the alternative sites that the canonical annotation leaves out? | Stages 1 to 7, with a second label file |
| **M3-S** | Where are sites that no annotation lists at all? | Stages 1 to 3, then stages 9 to 11 |

M4, which predicts how splicing changes under a perturbation, is not part of this series. Its inputs are experiments (a knockdown and its control) and its labels are read counts, so its data preparation and training are different in kind. The [M4K-S method page](../../meta_layer/methods/07_m4_perturbation_response.md) describes that design and links to its working notes.

## The stages

Stage numbers match the file names. Training takes two pages: `04` for M1-S and `05` for what changes for M2-S.

| # | Stage | Script that runs it | Reads | Writes |
|---|---|---|---|---|
| [1](01_data_preparation.md) | Labels | `data_preparation/04_generate_ground_truth.py` | annotation file (GTF or GFF) | `data/<source>/<build>/splice_sites_enhanced.tsv` |
| [2](02_base_scoring.md) | Base scores | `base_layer/05_genome_precomputation.py` | genome sequence, gene coordinates | `…/<model>_eval/precomputed/predictions_{chrom}.parquet` |
| [3](03_feature_engineering.md) | Evidence and features | `scripts/data/*`, `features/06_multimodal_genome_workflow.py` | base scores, public evidence tracks | local evidence files; `…/analysis_sequences/analysis_sequences_{chrom}.parquet` |
| [4](04_training_m1s.md), [5](05_training_m2s.md) | Training | `meta_layer/shared/01_train_sequence_model.py` | labels, base scores, evidence | `output/meta_layer/<model>/` (`best.pt`, `config.pt`) |
| [6](06_evaluation.md) | Evaluation | `shared/02_evaluate_sequence_model.py`, `m2/01_evaluate_alternative_sites.py`, `m2/02_evaluate_tissue_stratified.py` | trained model, test cache | `eval_results.json`, `m2a_eval_results.json`, `tissue_stratified.json` |
| [7](07_reporting.md) | Reporting and promotion | `m2/03_verify_evaluation_stats.py`, the project `settings.yaml` | result files | cross-checked numbers, `MANIFEST.yaml`, registry entry |
| [8](08_gpu_pods.md) | Optional: GPU pods | `ops_*.sh` runners | the same inputs | the same outputs, computed on a rented GPU |
| | **Novel-site branch** (after stages 1 to 3) | | | |
| [9](09_m3_label_curation.md) | Label curation for M3 | `data_preparation/m3/*.py` | junction reads, long-read transcripts, disease catalogs | `data/mane/GRCh38/m3_labels/*.parquet` |
| [10](10_training_m3.md) | Training M3 | `shared/01_train_sequence_model.py --mode m3`, `m3/03_train_candidate_refiner.py` | M3 labels, candidate table | `output/meta_layer/{m3_v1, m3r_candidate_refiner}/` |
| [11](11_m3_evaluation.md) | Evaluating M3 | `m3/01_evaluate_m3_novel.py`, `m3/04_evaluate_candidate_classifier.py` | trained model, two independent truth sets | `m3_eval_metrics.json` |

All script paths are relative to `examples/` unless they start with `scripts/`.

## Three things to know before you start

### 1. M2-S is M1-S trained on a different label file

M1-S and M2-S share the base model, the evidence, the network and the training script. They differ in one input, the annotation that supplies the labels.

- **M1-S** learns from MANE, which keeps one transcript per gene.
- **M2-S** learns from Ensembl, which lists many transcripts per gene. The "alternative sites" it is judged on are the ones Ensembl lists and MANE does not.

So the extra preparation for M2-S is small: build the label table a second time from Ensembl (Stage 1), and score the base model over the Ensembl gene regions (Stage 2). After that, training is the same script with `--mode m2`.

### 2. Two kinds of model use the evidence in two different forms

The project has two lines of meta model, and they read the evidence differently. Mixing them up is the most common source of confusion at stages 3 and 4.

| Line | Example | What it reads |
|---|---|---|
| **Position-level** (`-P`) | M1-P, a gradient-boosted tree model | the **feature tables** from Stage 3: one row per sampled position, about a hundred columns |
| **Sequence-level** (`-S`) | M1-S, M2-S, M3-S | the **evidence sources themselves**, read as nine values at every nucleotide of a gene and stored per gene in a training cache |

This series is about the sequence-level line. For those models, what Stage 3 has to leave behind is the evidence on local disk: the conservation, histone and accessibility tracks, the junction table and the RNA-binding-protein peak table. The training script reads those directly. The feature tables are still worth building, because the position-level models train on them, the M3 candidate model at Stage 10 draws its candidates from them, and the completeness checks at Stage 3 inspect them.

### 3. Three settings identify a model

No architecture detail lives in a configuration file. A model is identified by two flags at training time and one registry entry afterwards.

| Setting | Where | What it controls |
|---|---|---|
| `--mode {m1,m2,m3}` | training script | which question, and therefore which labels: `m1` uses MANE, `m2` uses Ensembl, `m3` uses the curated novel-site labels |
| `--arch {concat_fusion,xattn_fusion}` | training script | which network: `concat_fusion` is the default and the one behind every reported result |
| `meta_models:` block | the project `settings.yaml` | which output directory the system treats as the current M1-S, M2-S and so on |

The three are independent, which is why a model's full name spells out all three: `m1s.concat_fusion.cleanannot` is the M1-S question, the `concat_fusion` network, and the `cleanannot` training data.

!!! note "Directory names are older than the naming scheme"
    Output directories keep the names they were created with, so the M1-S directory on disk is `output/meta_layer/m1s_v4_cleanannot`. The "v4" there refers to the generation of the training data, not to a network version. The [naming convention](../../meta_layer/methods/naming_convention.md) has a table that decodes every directory name, and `python scripts/check_meta_model_registry.py` checks each registry entry against the model actually stored in its directory.

## What you need before Stage 1

- The `agentic-spliceai` environment. See the [setup guide](../../SETUP.md).
- A reference genome (FASTA) and an annotation: the MANE GFF for M1-S, and also the Ensembl GTF for M2-S. Place them under `data/<source>/<build>/` so the resource registry can find them. [Resource management](../../system_design/resource_management.md) and the [configuration system](../../system_design/configuration_system.md) explain the layout.
- For Stage 3, network access to download the public evidence tracks once (about 17 GB for the track cache).

**What runs where.** Every stage runs on a laptop for a handful of genes, which is the right way to learn the pipeline and to test a change. Genome-wide runs are a different matter: building the training cache and training need a GPU and tens of gigabytes of local evidence files. [Stage 8](08_gpu_pods.md) shows how to run those stages on a rented GPU.

## Where to read more

| If you want | Read |
|---|---|
| What the four models are and why they differ | [M1 to M4: four questions about a splice site](../../meta_layer/methods/00_model_variants_m1_m4.md) |
| How the network combines sequence, base scores and evidence | [How the meta layer works](../../system_design/meta_layer_architecture.md) |
| The whole system on one page | [System architecture](../../meta_layer/ARCHITECTURE.md) |
| What the trained models scored | [Results](../../results/meta_layer/README.md) |
| How a model, a data set or an evaluation is named | [Naming convention](../../meta_layer/methods/naming_convention.md) |
| Every feature column, by evidence type | [Feature catalog](../../multimodal_feature_engineering/feature_catalog.md) |
| How to test which evidence a model relies on | [Ablation workflow](../ablation/README.md) |

Start with **[Stage 1: Labels](01_data_preparation.md)**.
