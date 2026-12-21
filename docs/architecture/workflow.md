> The five bands of the pipeline, from genomic resources to validated output. The layer-by-layer design is in [Architecture overview](README.md); the entry point is the [repository README](https://github.com/pleiadian53/agentic-spliceai#readme).

# Workflow: prediction to discovery

<p align="center">
  <img src="../images/agentic-spliceai-level-1-workflow-v2.png" alt="Agentic-SpliceAI Workflow: Prediction to Discovery" width="800"/>
</p>

<p align="center"><em>Conceptual workflow schematic</em></p>

## The five bands in detail

```mermaid
graph TD
    %% Color scheme matching the 5-layer workflow bands in the schematic above
    classDef input fill:#e1f5fe,stroke:#0288d1,stroke-width:2px,color:#1a1a1a
    classDef base fill:#f3e5f5,stroke:#8e24aa,stroke-width:2px,color:#1a1a1a
    classDef meta fill:#fff3e0,stroke:#f57c00,stroke-width:2px,color:#1a1a1a
    classDef discovery fill:#e0f2f1,stroke:#00897b,stroke-width:2px,color:#1a1a1a
    classDef agents fill:#e8f5e9,stroke:#388e3c,stroke-width:2px,color:#1a1a1a
    classDef output fill:#ffebee,stroke:#d32f2f,stroke-width:2px,color:#1a1a1a

    %% Layer 1: Input & Preparation
    subgraph L1 ["① GENOMIC RESOURCES & INPUT"]
        direction LR
        A1[(Genomic Data<br/>GTF, FASTA, MANE)]:::input
        A2[(Variant Data<br/>VCF)]:::input
        B["Data Preparation Pipeline (CLI)"]:::input
        A1 --> B
        A2 --> B
    end

    %% Layer 2: Base Prediction Layer (pluggable per-nt 3-class protocol)
    subgraph L2 ["② BASE PREDICTION LAYER"]
        direction LR
        D[Pluggable Splice-Site<br/>Predictor Protocol]:::base
        D1[SpliceAI /<br/>OpenSpliceAI]:::base
        D2[SpliceBERT<br/>classifier]:::base
        D3[Future<br/>Predictors]:::base
        D --> D1
        D --> D2
        D --> D3
    end

    %% Layer 3: Meta-Learning Layer with M1-M4 hierarchy
    subgraph L3 ["③ META-LEARNING LAYER (M1–M4)"]
        direction LR
        F["Multimodal Feature Fusion<br/>9 modalities"]:::meta
        M1[M1: Canonical<br/>MANE]:::meta
        M2[M2: Alternative<br/>Ensembl / GENCODE]:::meta
        M3[M3: Novel<br/>junction = target]:::meta
        M4[M4: Perturbation<br/>variant effects]:::meta
        F --> M1
        F --> M2
        F --> M3
        F --> M4
    end

    %% Layer 4: Discovery & Variant Analysis (two parallel sub-branches)
    subgraph L4 ["④ DISCOVERY & VARIANT ANALYSIS"]
        direction LR
        P1[Novel Splice-Site<br/>Detector]:::discovery
        P2[Isoform<br/>Reconstruction]:::discovery
        P3[ORF / Functional<br/>Annotation]:::discovery
        Q1[Variant Δ Scoring]:::discovery
        Q2[Splice Consequence<br/>Detection]:::discovery
        Q3[Clinical Pathogenicity Head<br/>gnomAD AF + AlphaMissense]:::discovery
        P1 --> P2 --> P3
        Q1 --> Q2 --> Q3
    end

    %% Layer 5: Agentic Layer (orchestrator + specialist agents)
    subgraph L5 ["⑤ AGENTIC LAYER"]
        direction LR
        H{Nexus Research Agent<br/>Orchestrator}:::agents
        I[Literature Agent<br/>PubMed, arXiv]:::agents
        J[Expression Agent<br/>GTEx, TCGA, ENCODE]:::agents
        K[Clinical Agent<br/>ClinVar, COSMIC, SpliceVarDB]:::agents
        L[Conservation Agent<br/>PhyloP]:::agents
        N[Structural Agent<br/>AlphaFold, Foldseek]:::agents
        H -->|Evidence Mining| I
        H -->|RNA-seq Validation| J
        H -->|Disease Mapping| K
        H -->|Cross-species| L
        H -->|Structure Prediction| N
    end

    %% Outputs (endpoints, not a layer)
    O1[Validated<br/>Novel Isoforms]:::output
    O2[Drug-Target<br/>Prioritization]:::output
    O3[VUS<br/>Reclassification]:::output
    O4[Tissue-Specific<br/>Biomarkers]:::output

    %% Inter-layer flow
    B -->|prepared windows| D
    D1 --> F
    D2 --> F
    D3 --> F
    M3 --> P1
    M1 --> P1
    M2 --> P1
    M4 --> Q1
    P3 --> H
    Q3 --> H

    %% Outputs from Nexus
    H --> O1
    H --> O2
    H --> O3
    H --> O4

    %% Self-improvement feedback loop (Agentic → Meta-Learning)
    H -.->|Self-Improvement Feedback| F
```
