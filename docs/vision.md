# Vision: from splice prediction to drug discovery

> Where the project is heading, and why. For what runs today see [Capabilities](capabilities.md); for measured results see [Results and findings](meta_layer/results/README.md).

## The goal: novel isoform discovery

**The challenge.** Gene annotations are incomplete, and what they leave out is where much of the therapeutic opportunity sits:
- **Disease-specific isoforms** (cancer, neurological, cardiac)
- **Variant-induced splicing** (pathogenic mutations, VUS)
- **Tissue-specific isoforms** (brain, immune, developmental)
- **Druggable novel targets** (oncogenes, splice modulators)

**Our Solution**: **Context-aware adaptive prediction** through multimodal meta-learning discovers novel isoforms:

```mermaid
%%{init: {'theme':'base', 'themeVariables': { 'primaryColor':'#1e3a8a','primaryTextColor':'#fff','lineColor':'#3b82f6','fontSize':'15px','fontFamily':'ui-sans-serif, system-ui, sans-serif'}}}%%

graph LR
    A["<b>📊 Annotations</b><br/>MANE/RefSeq<br/><i>incomplete</i>"]:::canonical
    B["<b>🧬 Base Layer</b><br/>SpliceAI • OpenSpliceAI<br/>SpliceBERT classifier"]:::foundation
    C["<b>🎯 Meta Layer</b><br/>Multimodal Fusion<br/>M1-M4 Models"]:::metalayer
    D["<b>🔍 Discovery</b><br/>Delta Scoring<br/>Isoform Assembly"]:::discovery
    E["<b>🤖 Agentic Layer</b><br/>Literature • RNA-seq<br/>Clinical Validation"]:::agentic
    F["<b>💊 Novel Isoform<br/>Catalog</b><br/>Drug Targets<br/>Precision Medicine"]:::output

    A --> B --> C --> D --> E --> F

    classDef canonical fill:#1e3a8a,stroke:#1e40af,stroke-width:2px,color:#ffffff
    classDef foundation fill:#0891b2,stroke:#0e7490,stroke-width:2px,color:#ffffff
    classDef metalayer fill:#7c3aed,stroke:#6d28d9,stroke-width:2px,color:#ffffff
    classDef discovery fill:#059669,stroke:#047857,stroke-width:2px,color:#ffffff
    classDef agentic fill:#dc2626,stroke:#b91c1c,stroke-width:2px,color:#ffffff
    classDef output fill:#d97706,stroke:#b45309,stroke-width:3px,color:#ffffff
```

**Key Innovation**: The **Foundation-Adaptor Framework** uses multimodal deep learning to refine foundation-model predictions with context — aimed at the splice sites that lie beyond canonical annotations.


## Why this matters for drug discovery

**The usual approach:**
- Target canonical proteins
- Miss disease-specific isoforms
- Limited therapeutic options

**This project's approach:**
- Discover disease-specific isoforms
- Identify druggable splice variants
- Enable isoform-selective therapeutics
- **Broaden the search for druggable targets beyond canonical annotations**

---
