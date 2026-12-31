# Capabilities

> What the system does today, component by component. For the aim see [Vision](vision.md); for measured performance see [Results and findings](results/meta_layer/README.md).

## 1. A pluggable base layer
**Model-agnostic splice prediction**: any predictor can plug into the
base layer, whether classical (SpliceAI, OpenSpliceAI), foundation-model-derived
(SpliceBERT + trained classifier head), or a future model, as long as
its output satisfies the **per-nucleotide 3-class scoring protocol**
(neither / acceptor / donor).
- `BasePredictor` protocol + plugin registry: decorator for built-ins, YAML manifest for external/foundation-model-derived predictors
- Same CLI (`agentic-spliceai-base`), same downstream consumers. Swapping a predictor is a registration concern, not an integration one
- Three predictors currently registered; the set is open-ended. Adding a new predictor requires no changes to meta layer, variant analysis, or any other downstream application
- See [`src/agentic_spliceai/applications/base_layer/protocol.py`](https://github.com/pleiadian53/agentic-spliceai/blob/main/src/agentic_spliceai/applications/base_layer/protocol.py) for the protocol and [`examples/foundation_models/`](https://github.com/pleiadian53/agentic-spliceai/tree/main/examples/foundation_models/) for prototype trainers (SpliceBERT, Evo2)


## 2. Adaptive meta-learning
**Multimodal deep learning**: Refine predictions using context-aware meta-models
- **Foundation**: Base model predictions (canonical knowledge)
- **Adaptor**: Multimodal feature fusion (base scores, conservation, epigenetic marks, chromatin accessibility, RNA-seq junction evidence, RBP eCLIP binding, DNA sequence, genomic context, gene annotations). See [Feature Catalog](multimodal_feature_engineering/feature_catalog.md) and [`examples/features/`](https://github.com/pleiadian53/agentic-spliceai/tree/main/examples/features/)
- **Context embedding**: Patient variants, disease state, tissue type


## 3. Context-aware prediction
**Beyond static annotations**: Discover isoforms specific to:
- Patient genetic backgrounds (variant-induced splicing)
- Disease states (cancer, neurological, cardiac)
- Tissue/cell types (brain, immune, developmental)
- Environmental conditions (stress, treatment response)


## 4. Validation against current evidence

What is known about splicing changes with the experiments. A site no dataset supported last year may be supported by one published since, and a variant's clinical standing is revised as submissions accumulate. A prediction scored once and filed is out of date by construction.

The agentic layer exists to stop that. Specialist agents gather what has been published and measured since the model was trained, weigh it, and state what it supports: **literature**, for published reports of the site or isoform; **expression**, for RNA-seq evidence in the relevant tissue or condition; **clinical**, for variant interpretations and disease associations; and **structure**, for what the altered transcript does to the protein.

A candidate's standing is then a function of the evidence available now, re-scored as more arrives, rather than a number fixed at training time.

---

**See**:
- [Applications](applications/README.md): public ledger of matured application bundles (maturity dashboard, driving examples, evaluation)
- [Use cases: from discovery to therapeutics](applications/use_cases.md), covering the translational pathway, clinical scenarios, and drug discovery impact

---


## Component reference


## Base layer

| Component | Description |
|-----------|-------------|
| **`BasePredictor` Protocol** | Single contract that makes the base layer model-agnostic: per-nucleotide 3-class scores (neither / acceptor / donor) aligned to genomic positions. Any predictor satisfying this protocol can be registered and served. |
| **Plugin Registry** | Decorator-based in-process registration for built-ins + YAML manifest (`configs/predictors.yaml`) for foundation-model-derived checkpoints and external models. Adding a predictor requires no downstream code changes. |
| **Classical Models** | SpliceAI (TF, GRCh37/Ensembl) and OpenSpliceAI (PyTorch, GRCh38/MANE), wrapped as thin adapters over the existing `BaseModelRunner`. |
| **Foundation-Model-Derived Predictors** | SpliceBERT + dilated-CNN classifier head (trained via [`examples/foundation_models/07a`](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/foundation_models/07a_direct_shard_splice_predictor.py)) registered in the same catalog as classical models. Frozen-head and end-to-end fine-tuning pipelines for SpliceBERT, Evo2, HyenaDNA under [`foundation_models/`](https://github.com/pleiadian53/agentic-spliceai/tree/main/foundation_models/). |
| **Multimodal Feature Fusion** | 106 feature columns across 9 active modalities (base scores, conservation, epigenetics, chromatin accessibility via ATAC-seq + DNase-seq, junction reads, RBP binding, DNA sequence, genomic context, annotations), rising to 114 with optional foundation-model embeddings (Evo2, SpliceBERT). See [Feature Catalog](multimodal_feature_engineering/feature_catalog.md) |
| **YAML-Driven Configs** | 4 profiles (default, full_stack, isoform_discovery, meta_m3_novel); add or drop modalities per modeling objective |


## Meta layer

| Component | Description |
|-----------|-------------|
| **M1-M4 Model Variants** | Four questions about a site, each with its own head on the shared representation: canonical (M1-S), alternative (M2-S), novel discovery (M3-S), perturbation-induced (the M4 family, starting with M4K-S). See [Model Variants](meta_layer/methods/00_model_variants_m1_m4.md) and [Naming Convention](meta_layer/methods/naming_convention.md) |
| **Position-Level (M*-P)** | XGBoost baseline with Tree SHAP with Tree SHAP attribution. See [Results: M1](results/meta_layer/m1_canonical.md) |
| **Sequence-Level (M*-S)** | Dilated-CNN meta model (~367K params) with logit-space residual blend. The promoted checkpoint is `m1s_v4_cleanannot`; see [Results: M1](results/meta_layer/m1_canonical.md). Same I/O protocol as base models |
| **M2 Series** | Alternative splice site detection. The promoted checkpoint is `m2s_v4_cleanannot`. See [Results: M2](results/meta_layer/m2_alternative.md) |
| **M3 Series** | Novel-site discovery (junction-supported). M3-S (`m3_v1`) is the best novel-site ranker — the only meta model to beat base on anti-circular D1/D2 truth; the M3-R candidate refiner is an instructive negative. See [Results: M3](results/meta_layer/m3_novel.md) |
| **Variant Effect (M4)** | Per-variant delta scoring with splice consequence prediction, validated on 13 disease-gene variants; cryptic site positions match RNA-seq within 2bp. See [`examples/variant_analysis/`](https://github.com/pleiadian53/agentic-spliceai/tree/main/examples/variant_analysis/) |
| **Smart Checkpointing** | Per-chromosome parquet saves, disk-backed gene cache, HDF5 shard packing, `--resume` support |


## Agentic layer

| Feature | Description |
|---------|-------------|
| **Literature Validation Agent** | Cross-reference predictions with PubMed, arXiv, and splicing databases |
| **Expression Evidence Agent** | Query GTEx, ENCODE, and tissue-specific expression data |
| **Clinical Annotation Agent** | Check ClinVar, SpliceVarDB, and disease associations |
| **Research Report Generator** | Comprehensive PDF reports with citations and biological context |



## Splice analysis tools

- **🧬 Domain-Specific Analysis** - Predefined templates for common splice site analyses
- **🤖 AI-Powered Insights** - LLM-generated visualizations with biological context
- **📊 Publication-Ready Charts** - High-quality plots using matplotlib/seaborn
- **🔬 Exploratory Research** - Ask custom questions about your splice site data
- **🚀 REST API** - FastAPI service for integration with other tools


## Nexus research agent

- **Literature Search** - Automated research on splicing mechanisms
- **Research Reports** - Comprehensive reports with LaTeX equations and citations
- **Multi-Source Integration** - arXiv, PubMed, Europe PMC, Wikipedia
- **Publication-Quality Output** - PDF generation with proper formatting
- **Iterative Refinement** - Multi-agent pipeline (Planner → Researcher → Writer → Editor)
