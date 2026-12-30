# Agentic-SpliceAI

Agentic-SpliceAI finds RNA isoforms that gene annotations do not contain. The splice sites annotations leave out, those specific to a disease, induced by a variant, or used in only one tissue, are a large and under-explored space of candidate drug targets. Finding them takes more than a better sequence model. It takes evidence from many sources, and a judgment about what that evidence supports.

![An iceberg-style picture of one gene. Above a waterline sit the two isoforms a gene annotation contains. Below it, in deepening blue, lie many more isoforms the annotation leaves out; three are lit: a disease-specific one with a cryptic exon, a variant-induced one with a shifted splice site, and a tissue-specific one with an alternative exon. On the right, six sources of evidence converge on a single point of judgment, which casts light across the hidden isoforms and lifts one above the waterline as a candidate drug target.](images/agentic-spliceai-hidden-isoforms.svg)

***Figure 1.** Most of a gene lies below the waterline. Annotations chart the few isoforms above it; the disease-specific, variant-induced and tissue-specific ones stay submerged until evidence from many sources is weighed together and one of them is brought to the surface as a candidate drug target.*

![A five-band architecture stack read bottom to top: RNA sequence and evidence tracks, a pluggable base layer of splice-site predictors, a shared multimodal representation carrying four heads (M1 canonical, M2 alternative, M3 novel, M4 perturbation-induced), an agentic layer of literature, expression, clinical and structure agents that sends evidence back down, and validated novel isoforms as the output.](images/agentic-spliceai-architecture.svg)

***Figure 2.** The system, read from the bottom up. Foundation models score the sequence; one shared representation combines those scores with conservation, chromatin and RNA-seq evidence; four heads sit on it, one per question asked about a site; and agents check each candidate against evidence published and measured since the model was trained.*

| Start with | |
| --- | --- |
| [Vision](vision.md) | What novel isoform discovery is for, and why incomplete annotations are a drug-discovery problem |
| [Capabilities](capabilities.md) | What runs today, component by component |
| [Architecture](architecture/README.md) | The layers in detail, with the [five-band workflow](architecture/workflow.md) |
| [Results](results/README.md) | Every measured result, by layer, with what it was measured against |
| [Quick start](QUICKSTART.md) | First predictions, the Bioinformatics Lab UI, the research agent |

---

## Topic index

### Getting Started

| Document | Description |
| --- | --- |
| [QUICKSTART.md](QUICKSTART.md) | Get running in 5 minutes |
| [SETUP.md](SETUP.md) | Full environment setup |
| [getting_started/RUNPODS_SETUP.md](getting_started/RUNPODS_SETUP.md) | Cloud GPU (RunPods) workflow |
| [getting_started/LATEX_SETUP.md](getting_started/LATEX_SETUP.md) | LaTeX / PDF generation setup |

### Architecture

| Document | Description |
| --- | --- |
| [architecture/README.md](architecture/README.md) | System architecture overview |
| [architecture/workflow.md](architecture/workflow.md) | The five-band workflow, from genomic resources to validated output |
| [architecture/STRUCTURE.md](architecture/STRUCTURE.md) | Full project directory structure |
| [architecture/PACKAGE_ORGANIZATION.md](architecture/PACKAGE_ORGANIZATION.md) | Package organization guide |

### System Design

| Document | Description |
| --- | --- |
| [system_design/README.md](system_design/README.md) | System design overview |
| [system_design/resource_management.md](system_design/resource_management.md) | Genomic resource registry |
| [system_design/output_management.md](system_design/output_management.md) | Output & artifact management |
| [system_design/configuration_system.md](system_design/configuration_system.md) | Configuration (Pydantic) |
| [system_design/base_layer_architecture.md](system_design/base_layer_architecture.md) | Base layer architecture |
| [system_design/meta_layer_architecture.md](system_design/meta_layer_architecture.md) | Meta layer: M1–M4, data flow, network and design decisions |
| [system_design/agentic_layer_architecture.md](system_design/agentic_layer_architecture.md) | Agentic layer (work in progress): what exists, what is planned, open questions |

### Base Layer

| Document | Description |
| --- | --- |
| [base_layer/README.md](base_layer/README.md) | What the base layer is, the three registered base models, and a reading guide |
| [base_layer/01_running_a_base_model.md](base_layer/01_running_a_base_model.md) | Commands and Python calls, with one gene worked through |
| [base_layer/02_how_a_prediction_is_computed.md](base_layer/02_how_a_prediction_is_computed.md) | From a gene name to per-nucleotide scores, and how it scales to a genome |
| [base_layer/02a_gene_span_and_transcript_span.md](base_layer/02a_gene_span_and_transcript_span.md) | Which stretch of DNA a model is given: one transcript, or the whole gene |
| [base_layer/03_adding_a_base_model.md](base_layer/03_adding_a_base_model.md) | The contract a base model must meet, and how to register one |
| [base_layer/04_positions_and_coordinates.md](base_layer/04_positions_and_coordinates.md) | What a position means, strand handling, and how to check alignment |
| [base_layer/05_when_recall_is_low.md](base_layer/05_when_recall_is_low.md) | Telling a broader answer key apart from a coordinate shift |
| [base_layer/06_data_preparation_cli.md](base_layer/06_data_preparation_cli.md) | Reference for the data preparation command |

### Multimodal Feature Engineering

| Document | Description |
| --- | --- |
| [multimodal_feature_engineering/README.md](multimodal_feature_engineering/README.md) | What the evidence is, why it is needed, and a reading guide |
| [multimodal_feature_engineering/01_evidence_around_one_gene.md](multimodal_feature_engineering/01_evidence_around_one_gene.md) | Every kind of evidence drawn along one gene |
| [multimodal_feature_engineering/02_the_nine_modalities.md](multimodal_feature_engineering/02_the_nine_modalities.md) | The nine modalities one by one, and the optional tenth |
| [multimodal_feature_engineering/02a_score_derived_columns.md](multimodal_feature_engineering/02a_score_derived_columns.md) | How to read the columns computed from the base model's scores |
| [multimodal_feature_engineering/03_building_feature_tables.md](multimodal_feature_engineering/03_building_feature_tables.md) | From raw scores and tracks to per-position feature tables |
| [multimodal_feature_engineering/04_evidence_for_sequence_models.md](multimodal_feature_engineering/04_evidence_for_sequence_models.md) | The same evidence as channels along a sequence window |
| [multimodal_feature_engineering/feature_catalog.md](multimodal_feature_engineering/feature_catalog.md) | Complete multimodal feature reference (9 active modalities, 106 feature columns, 114 with foundation-model embeddings) |
| [Epigenetic marks notes](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/features/docs/epigenetic_marks/epigenetic-marks-tutorial.md) | H3K36me3/H3K4me3 ChIP-seq modality |
| [RBP eCLIP notes](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/features/docs/rbp_eclip/rbp-eclip-tutorial.md) | ENCODE RBP binding modality |
| [Chromatin accessibility notes](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/features/docs/chromatin_accessibility/chromatin-accessibility-tutorial.md) | ENCODE ATAC-seq modality |

### Results

| Document | Description |
| --- | --- |
| [results/README.md](results/README.md) | Index of all measured results, by layer, and how results are reported |
| [results/meta_layer/README.md](results/meta_layer/README.md) | Meta-layer results: M1 canonical, M2 alternative, M3 novel, against the base model |
| [results/meta_layer/m1p_tabular_baseline.md](results/meta_layer/m1p_tabular_baseline.md) | M1-P, a tabular baseline: which kinds of evidence matter, and by how much |
| [results/variant_analysis/README.md](results/variant_analysis/README.md) | Variant scoring on ClinVar and MutSpliceDB: base model, M1-S and M2-S |

### Meta Layer

| Document | Description |
| --- | --- |
| [Model Variants (M1–M4)](meta_layer/methods/00_model_variants_m1_m4.md) | What each model predicts: M1 canonical, M2 alternative, M3 novel, M4 perturbation-induced sites |
| [Results & Findings](results/meta_layer/README.md) | Evaluated results for M1–M4: [M1](results/meta_layer/m1_canonical.md), [M2](results/meta_layer/m2_alternative.md), [M2 modality attribution](results/meta_layer/m2_ablation.md), [M3](results/meta_layer/m3_novel.md) |
| [M4: perturbation response](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/README.md) | M4 research notes (RNA-binding-protein knockdown): the position-level direction, and the parked event-level baseline |
| [meta_layer/README.md](meta_layer/README.md) | Meta layer overview and reading guide |
| [MLOps Workflow (M1-S/M2-S)](workflows/meta_layer/README.md) | End-to-end train → eval → report golden path |
| [Ablation studies](workflows/ablation/README.md) | Measuring what each modality contributes |
| [Naming convention](meta_layer/methods/naming_convention.md) | How models, artifacts and evaluation protocols are named |
| Methods | [what each model asks](meta_layer/methods/00_model_variants_m1_m4.md), [the annotation as a modelling decision](meta_layer/methods/02_annotation_driven_splice_prediction.md), [M2 formulations](meta_layer/methods/05_m2_variant_formulations.md), [M3 formulation](meta_layer/methods/06_m3_novel_site_formulation.md), [M4K-S](meta_layer/methods/07_m4_perturbation_response.md) |
| [Design discussions](meta_layer/discussion/README.md) | Three essays on the thinking behind the design: the label gap for variant effects, pairing sites into junctions, and where labels for induced splicing come from |
| [meta_layer/ARCHITECTURE.md](meta_layer/ARCHITECTURE.md) | The meta layer as a system: inputs, what is computed once, the four models, how results are judged, where they are used |
| [Archive (Meta-SpliceAI predecessor)](meta_layer/meta-spliceai-archive/experiments/README.md) | The predecessor's four variant-effect experiments and method notes, kept as the source for the first design discussion |

### Compute Resources

| Document | Description |
| --- | --- |
| [compute/README.md](compute/README.md) | Compute resource management overview |
| [`ops/` package](https://github.com/pleiadian53/agentic-spliceai/blob/main/ops/README.md) | GPU cluster tools (SkyPilot on RunPod): check hardware, provision a cluster, stage data, run a script on a GPU |
| [GPU pods workflow](workflows/meta_layer/08_gpu_pods.md) | Running meta-layer training and evaluation on a pod |
| [compute/remote_training_options.md](compute/remote_training_options.md) | Modal vs SkyPilot vs RunPods comparison |
| [getting_started/RUNPODS_SETUP.md](getting_started/RUNPODS_SETUP.md) | RunPods first-time setup guide |

### Foundation Models

| Document | Description |
| --- | --- |
| [foundation_models/README.md](foundation_models/README.md) | Foundation models overview |
| [foundation_models/evo2/junction_support_labels.md](foundation_models/evo2/junction_support_labels.md) | Evo2 junction support labels |
| [foundation_models/training/deepspeed_training.md](foundation_models/training/deepspeed_training.md) | DeepSpeed training guide |

### Variant Analysis & M4 (work in progress)

M4 covers splicing changes induced by a perturbation. Work started with sequence variants; the current research direction is RNA-binding-protein knockdown. The variant arm is paused because measured, position-level labels are scarce.

| Document | Description |
| --- | --- |
| [M4 research notes](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/README.md) | **Current direction:** knockdown response at the position level; the event-level benchmark is kept as a parked baseline |
| [M4 variant arm: status](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/variant_analysis/results/m4_variant_arm_status.md) | **Paused:** what was built and measured, corrections pending, and why labels are the limit |
| [Variant effect analysis](applications/variant_analysis/README.md) | Reference-versus-alternate scoring with M1-S / M2-S (April 2026 snapshot, v2 models) |
| [Variant scoring scripts](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/variant_analysis/README.md) | Delta scores, splice consequences, ClinVar and MutSpliceDB benchmarks |
| [Earlier validation results (M1-S v2)](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/variant_analysis/results/variant_effect_validation.md) | 13 disease-gene variants + RNA-seq validated cases |
| [Saturation mutagenesis plan](applications/variant_analysis/saturation_mutagenesis_and_validation.md) | Planned: gene-wide vulnerability mapping + SpliceVarDB validation |
| [variant_analysis/README.md](variant_analysis/README.md) | Variant analysis notes |
| [variant_analysis/negative_strand_and_variant_effects.md](variant_analysis/negative_strand_and_variant_effects.md) | Negative strand handling, delta scores, compensatory signals |

### Bioinformatics Lab UI

| Document | Description |
| --- | --- |
| [bio_lab/README.md](bio_lab/README.md) | User guide: five pages and the question each one answers |
| [bio_lab/00_getting_started.md](bio_lab/00_getting_started.md) | Start the server and open the first page |
| [bio_lab/01_gene_browser.md](bio_lab/01_gene_browser.md) | Find a gene and see which annotation you are looking at |
| [bio_lab/02_genome_view.md](bio_lab/02_genome_view.md) | A model's scores along a gene, meta model beside base model |
| [bio_lab/03_novel_sites.md](bio_lab/03_novel_sites.md) | Rank the positions that no annotation lists |
| [bio_lab/06_variant_effect.md](bio_lab/06_variant_effect.md) | What one changed nucleotide does to the scores around it |
| [bio_lab/04_metrics.md](bio_lab/04_metrics.md) | Compare models over all held-out genes |
| [bio_lab/05_reading_the_numbers.md](bio_lab/05_reading_the_numbers.md) | Which truth set each number is measured against |

### Applications & Use Cases

| Document | Description |
| --- | --- |
| [applications/README.md](applications/README.md) | Application ledger: what exists and how mature it is |
| [applications/use_cases.md](applications/use_cases.md) | Biology and translational motivation |
| [isoform_discovery/README.md](isoform_discovery/README.md) | Novel isoform discovery overview |

### Agentic Layer (work in progress)

| Document | Description |
| --- | --- |
| [applications/agentic_validation/README.md](applications/agentic_validation/README.md) | Status: what exists today and what is planned |
| [Nexus research agent](https://github.com/pleiadian53/agentic-spliceai/blob/main/src/nexus/agents/research/README.md) | Literature research and report writing (`nexus` command) |
| [Agentic examples](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/agentic_layer/quick_start.py) | LLM-driven analysis of splice-site tables |
| [agency/README.md](agency/README.md) | Design vision; the agent classes and commands it shows are not implemented |
| [agency/AGENTIC_MEMORY_DESIGN_NOTES.md](agency/AGENTIC_MEMORY_DESIGN_NOTES.md), [agency/MEMORY_PATTERNS.md](agency/MEMORY_PATTERNS.md) | Design notes on agent memory |

### Guides & Workflows

| Document | Description |
| --- | --- |
| [base_layer/01_running_a_base_model.md](base_layer/01_running_a_base_model.md) | Running a base model |
| [workflows/README.md](workflows/README.md) | Analysis workflows |
| [Meta-Layer MLOps Workflow](workflows/meta_layer/README.md) | End-to-end M1-S/M2-S golden path (data → train → eval → report) |

### ML Engineering

| Document | Description |
| --- | --- |
| [ml_engineering/data_pipeline/io_bottlenecks_dataloader.md](ml_engineering/data_pipeline/io_bottlenecks_dataloader.md) | I/O bottlenecks and DataLoader tuning |
| [ml_engineering/data_pipeline/sharding_and_io_efficiency.md](ml_engineering/data_pipeline/sharding_and_io_efficiency.md) | HDF5 sharding for genomic training data |
| [ml_engineering/data_pipeline/stochastic_training_data.md](ml_engineering/data_pipeline/stochastic_training_data.md) | Stochastic vs fixed-dataset training |
| [ml_engineering/optimization/batch_size_and_learning_rate.md](ml_engineering/optimization/batch_size_and_learning_rate.md) | Batch size, LR scaling, sparse signals |
| [ml_engineering/probability_calibration/temperature_scaling.md](ml_engineering/probability_calibration/temperature_scaling.md) | Post-hoc vs learned temperature scaling |

### Domain Knowledge

| Document | Description |
| --- | --- |
| [biology/README.md](biology/README.md) | Splice site biology background |
| [bioinformatics/README.md](bioinformatics/README.md) | Bioinformatics methods |
| [bioinformatics/reference_genome_foundations.md](bioinformatics/reference_genome_foundations.md) | What is in a FASTA and a GTF |

### API Reference

| Document | Description |
| --- | --- |
| [api/README.md](api/README.md) | REST & Python API reference |
| [api/ENDPOINTS.md](api/ENDPOINTS.md) | API endpoints, configuration, and data format |

### Project

| Document | Description |
| --- | --- |
| [ROADMAP.md](ROADMAP.md) | What each phase delivers and where it stands |
| [`examples/`](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/README.md) | The working scripts behind the data, models and results, by topic |

---

## Documentation conventions

- **`docs/`**: the official documentation (this site). Guides and reference pages that are ready to share go here.
- **Topic-level `docs/`** (for example `examples/meta_layer/docs/` or `src/agentic_spliceai/docs/`): working notes kept beside the scripts and code they describe. A note is promoted to `docs/<topic>/` when it is mature.
- **Results** are stated once, on the results pages, and linked from everywhere else.

---

## Find what you need

| I want to... | Go to |
|---|---|
| Get running fast | [QUICKSTART.md](QUICKSTART.md) |
| Understand the pipeline | [architecture/README.md](architecture/README.md) |
| Learn about the base layer | [base_layer/README.md](base_layer/README.md) |
| Understand M1–M4 | [meta_layer/methods/00_model_variants_m1_m4.md](meta_layer/methods/00_model_variants_m1_m4.md) |
| See the results | [results/README.md](results/README.md) |
| Work with foundation models | [foundation_models/README.md](foundation_models/README.md) |
| Analyze variant effects | [variant_analysis/README.md](variant_analysis/README.md) |
| Discover novel isoforms | [isoform_discovery/README.md](isoform_discovery/README.md) |
| Learn ML engineering | [I/O bottlenecks and the DataLoader](ml_engineering/data_pipeline/io_bottlenecks_dataloader.md) |
| Check the agentic layer's status | [applications/agentic_validation/README.md](applications/agentic_validation/README.md) |
| Use the Lab UI | [bio_lab/README.md](bio_lab/README.md) |
| Run a first prediction | [base_layer/01_running_a_base_model.md](base_layer/01_running_a_base_model.md) |
| Read splice biology | [biology/README.md](biology/README.md) |
| Use the API | [api/ENDPOINTS.md](api/ENDPOINTS.md) |
| Explore multimodal features | [multimodal_feature_engineering/README.md](multimodal_feature_engineering/README.md) |
| See the roadmap | [ROADMAP.md](ROADMAP.md) |
| Find application workflows | [applications/README.md](applications/README.md) |

---

**Last Updated:** December 2026
