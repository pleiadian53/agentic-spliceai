# Development roadmap

**Where this is going:** novel isoform discovery for drug target identification. The system is built in layers so that it can go beyond the splice sites an annotation lists and bring up the isoforms that are specific to a disease, a tissue or a variant.

This page says what each phase delivers and where it stands. It does not repeat measurements, which change as models are re-run. Those are kept in one place each:

- [Results and findings](meta_layer/results/README.md) for the meta layer
- [Application ledger](applications/README.md) for what runs today and how mature it is
- [Capabilities](capabilities.md) for a component-by-component summary

## Phase overview

| Phase | Description | Status |
|-------|-------------|--------|
| 1 | Base layer | Done |
| 2 | Data preparation | Done |
| 2.5 | Bioinformatics Lab UI | Done |
| 3 | Workflow orchestration | Done |
| 4 | Feature engineering and multimodal evidence | Done |
| 5 | Foundation models | Experimental |
| 6 | Meta layer | Active research |
| 7 | Agentic validation layer | Planned |
| 8 | Variant analysis | Scoring and benchmarks done; paused |
| 9 | Isoform discovery | Ultimate goal |
| 10+ | Drug target validation and deployment | Future |

The roadmap answers "what comes next". The [application ledger](applications/README.md) answers a different question: which user-facing applications exist, how mature each one is, and which `examples/` scripts drive it.

## Phase details

### Phase 1: Base layer (done)

- A base model is any predictor that returns a donor, acceptor and neither probability for every nucleotide. Three are registered: OpenSpliceAI, SpliceAI and a classifier built on SpliceBERT embeddings.
- A new model is added by registering it; nothing downstream changes.
- Genomic resources (reference genome, annotation, model weights) are resolved through one registry, per model and genome build.
- **Delivers:** per-nucleotide splice-site scores from the chosen base model.
- **Read:** [Base layer](base_layer/README.md)

### Phase 2: Data preparation (done)

- A data preparation module with a command line (`agentic-spliceai-prepare`) and an ingest application for new genome builds.
- Annotation sources: MANE, Ensembl and GENCODE.
- **Delivers:** gene sequences, annotated splice sites and ground truth for any gene set.
- **Read:** [Data preparation CLI](base_layer/06_data_preparation_cli.md)

### Phase 2.5: Bioinformatics Lab UI (done)

- Five pages: a gene browser, a genome view that compares a meta model with its base model, a novel site explorer, a variant effect page and a metrics dashboard.
- Predictions run on demand and are cached; long genes are drawn with peak-preserving downsampling.
- **Delivers:** a FastAPI, Jinja2 and Plotly.js web service at `server/bio/` (port 8005).
- **Read:** [Bioinformatics Lab](bio_lab/README.md)

### Phase 3: Workflow orchestration (done)

- Chunking and checkpointing for genome-scale runs (`PredictionWorkflow`), so an interrupted run resumes where it stopped.
- Artifact management with atomic writes (`ArtifactManager`) and a registry of what each output folder holds.
- **Delivers:** genome-wide base-model scores, saved per nucleotide for the meta layer.
- **Read:** [How a prediction is computed](base_layer/02_how_a_prediction_is_computed.md), [output management](system_design/output_management.md)

### Phase 4: Feature engineering and multimodal evidence (done)

- Nine evidence modalities behind one protocol: the base scores and columns derived from them, annotation, sequence, genomic position, conservation, histone marks, junction reads, RBP binding and chromatin accessibility. A tenth, foundation-model embeddings, is implemented and switched off.
- The same evidence in two forms: per-position feature tables for tabular models, and dense channels along a sequence window for the sequence models.
- A feature workflow for the whole genome that can build tables, add a modality to existing tables, or recompute one.
- Settings in YAML profiles, and a check that every column lines up with its position.
- **Delivers:** feature tables for all 24 chromosomes, and the evidence channels the meta models read.
- **Read:** [Multimodal evidence](multimodal_feature_engineering/README.md), [feature catalog](multimodal_feature_engineering/feature_catalog.md)

### Phase 5: Foundation models (experimental)

- An independent sub-project at `foundation_models/`: embedding extraction from genomic foundation models (Evo2, SpliceBERT and others), with classifiers for exons and splice sites trained on the embeddings.
- One of its models, the SpliceBERT-derived splice-site classifier, is registered as a base model.
- Remote GPU workflows through SkyPilot and RunPod.
- **Read:** [Foundation models](foundation_models/README.md)

### Phase 6: Meta layer (active research)

The meta layer refines the base model's scores with measured evidence. It holds four model families, one for each question asked about a site, and they share the same evidence channels.

| Model | Question | Status |
|-------|----------|--------|
| M1-S | Is this a splice site of the reference transcript? | Trained and evaluated |
| M2-S | Is this a splice site of any annotated transcript, including the alternative ones a base model was not trained on? | Trained and evaluated; evidence channels ablated one group at a time |
| M3-S | Is this a splice site that no annotation lists? | Trained and evaluated against independent long-read and disease truth. Two follow-up studies (cleaner labels, a candidate refiner) are recorded as negative results |
| M4 | How does the use of a site change when something disturbs the cell? | In development. The first member, M4K-S, predicts the response to the loss of a splicing regulator at each position: labels are built and the model is designed |
| M1-P | The M1 question, per position, with a tabular model | Done; used to study which evidence matters |

What the work so far has established, and how it shapes the next steps:

- **Evidence helps most where the question is about the locus.** The evidence channels are what let M2-S recognise alternative sites that the base model scores low.
- **Evidence does not rank positions inside a gene.** Conservation, chromatin and binding tracks vary slowly compared with the spacing of candidate sites, so they say which locus is worth searching and not which nucleotide is the site. This is why M3 gains little from them, and it is the reason M4 is built on measured change and not on static tracks alone.
- **A meta model blends with its base model in logit space.** Where the meta model is unsure, the base model's score dominates, so the base model's signal is kept wherever the evidence has nothing to add.

Next: train M4K-S, then extend the M4 design to other causes of splicing change (variants, treatments, cell state).

- **Read:** [what each model asks](meta_layer/methods/00_model_variants_m1_m4.md), [results and findings](meta_layer/results/README.md), [M4K-S method](meta_layer/methods/07_m4_perturbation_response.md), [meta-layer workflow](workflows/meta_layer/README.md)

### Phase 7: Agentic validation layer (planned)

- Literature agent (PubMed, arXiv, splice databases)
- Expression agent (GTEx, TCGA, ENCODE)
- Clinical agent (ClinVar, COSMIC, disease associations)
- Conservation agent (cross-species comparison)
- Orchestration by the Nexus research agent, which exists today as a literature research and report-writing tool
- A feedback loop in which validation results and new experimental data are used to retrain the meta layer
- **Delivers:** predictions checked against published and measured evidence, with the reasoning attached.
- **Read:** [agentic layer status](applications/agentic_validation/README.md)

### Phase 8: Variant analysis (scoring and benchmarks done; paused)

| Step | Description | Status |
|------|-------------|--------|
| 1A | `VariantRunner`: score a variant as reference against alternate | Done |
| 1B | `SpliceEventDetector`: name the splicing consequence | Done |
| 2 | Benchmarks on ClinVar and MutSpliceDB | Done |
| 3 | Clinical pathogenicity head | Designed, not started |
| 4 | Saturation mutagenesis and SpliceVarDB validation | Planned |
| 5 | Agentic variant interpretation | Planned |

Variant scoring works and is used by the Lab UI's variant effect page. Two findings from the benchmarks decide what comes next:

- **Locus-level evidence cancels for a single-nucleotide variant.** Conservation, chromatin and binding are the same for the reference and the alternate allele, so they drop out of the difference. The meta layer's advantage shows in naming the kind of splicing change, not in ranking variants by pathogenicity.
- **The limit is labels.** Almost no variants come with a measured, per-position change in splicing, which is what a position-level model needs to learn from. The variant arm is paused for that reason, and M4 development moved to regulator knockdowns, where splicing has been measured at scale in both states.

The planned clinical pathogenicity head (step 3) sits downstream of the splice scores. It is a small classifier that combines the splice difference with information that does differ between variants:

| Feature | Source | Why |
|---|---|---|
| Allele frequency | gnomAD | The strongest single non-splice signal for pathogenicity |
| Gene constraint (LOEUF, pLI) | gnomAD constraint | Adjusts the prior by how essential the gene is |
| Motif disruption, variant-aware | Splicing enhancer and silencer motif sets | Captures regulatory disruption the splice difference misses |
| Protein-level effect | Missense effect predictors | For splice-proximal variants that also change the coding sequence |
| Splice difference and consequence type | This pipeline | The splice-specific signal |

- **Read:** [variant arm status](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/variant_analysis/results/m4_variant_arm_status.md), [why a yes-or-no label cannot teach where splicing changes](meta_layer/discussion/01_variant_effects_and_the_label_gap.md), [variant effect analysis](applications/variant_analysis/README.md), [saturation mutagenesis plan](applications/variant_analysis/saturation_mutagenesis_and_validation.md)

### Phase 9: Isoform discovery (ultimate goal)

- Novel splice site detection beyond the annotation
- Isoform reconstruction: candidate transcripts assembled from predicted sites
- Validation against RNA-seq junctions across tissues
- Confidence scoring from several sources of evidence
- A path from isoform to drug target: druggability assessment, then lead candidates
- **Read:** [isoform discovery](isoform_discovery/README.md), [vision](vision.md)

### Phase 10+: Drug target validation and deployment (future)

- Druggability assessment for novel isoform targets
- Biomarker development (liquid biopsy, companion diagnostics)
- Production deployment, cloud scaling and API services

## Targets

These are goals to be measured against, not results.

**Discovery (phase 9)**

- 100 or more novel isoforms discovered with high confidence
- More than 70% of them validated by RNA-seq junctions across GTEx tissues
- More than 50% of the top candidates confirmed in the literature

**Clinical (phases 8 and 9)**

- More than 30% of variants of uncertain significance reclassified through splice impact analysis
- More than 90% diagnostic accuracy for splice-affecting variants

**Foundation models (phase 5)**

- AUROC above 0.9 for exon boundary classification
- 10,000 or more base pairs per second at inference on a single GPU

---

Last updated: December 2026
