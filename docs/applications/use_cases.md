# Use Cases — From Discovery to Therapeutics

This page is the biology- and translational-impact narrative for
Agentic-SpliceAI. For the application ledger (what currently exists,
maturity, driving examples), see [README.md](README.md).

The content below was the original `docs/applications/README.md` (April 2026), kept here as the translational-pathway reference. The splice-site counts and the target claim were corrected in December 2026.

---

This directory (`docs/applications/`) contains domain-specific workflows and use cases for Agentic-SpliceAI. Each application demonstrates how the multi-layer pipeline translates computational predictions into biological and clinical insights. As applications mature, they graduate to `docs/products/` for production deployment guides.

---

## The Translational Pathway

### Current State: Limited by Canonical Annotations

Drug discovery today is constrained by incomplete gene annotations:

```
Known Genes (20,000)
    |
Canonical Isoforms (~20,000 in MANE)
    |
Druggable Targets (~3,000)
    |
Approved Drugs (~1,500 targets)
```

**Bottleneck**: MANE describes one representative transcript for most protein-coding genes, so it leaves out many annotated splice sites. Of the 619,007 distinct splice sites in the Ensembl GRCh38 annotation used here, 365,411 (59%) are also in MANE; the other 41% are alternative sites and sites in genes outside MANE. Neither annotation is complete for sites that appear only in a particular tissue, disease or perturbation.

### Beyond One Transcript per Gene

Agentic-SpliceAI aims to find context-specific isoforms that a single representative transcript misses. Consider **BRCA1** as a concrete example:

| Annotation | Distinct splice sites | Transcripts |
|------------|----------------------:|------------:|
| MANE | 44 | 1 |
| Ensembl | 71 (1.6x) | 41 |

Each site is counted once, even when many transcripts share it. The extra sites combine into many more transcripts than sites, which is why the isoform is the more useful unit.

A splice site or isoform is not a drug target by itself. A candidate becomes a target only with further evidence: that the transcript is present in the disease, that it changes the protein or its amount, that the gene matters to the disease, and that the site can be modulated safely. Today the pipeline predicts splice sites; gathering this further evidence is planned or needs experiments.

---

## Application Domains

> **Note**: CLI commands shown in the workflows below reflect planned Phase 7-9 functionality. Current capabilities cover base layer prediction, feature engineering, meta layer training (Phases 1-6), and variant effect prediction (M4 Phase 1A+1B).

### 0. Variant Analysis: Splice Effect Prediction and Validation

**Status**: Active development (M4 Phase 1A+1B complete, Phase 2-3 planned)

Predict how genetic variants disrupt splicing, identify cryptic splice site locations, and validate against experimental evidence.

- [Saturation Mutagenesis & SpliceVarDB Validation](variant_analysis/saturation_mutagenesis_and_validation.md) — Phase 3 plan for gene-wide splice vulnerability mapping with SpliceVarDB cross-validation and GTEx junction verification
- [Current validation results](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/variant_analysis/results/variant_effect_validation.md) — 13 disease-gene variants, 4 RNA-seq validated cases from SpliceAI paper

### 1. Oncology: Cancer-Specific Isoform Targets

**Challenge**: Tumors express aberrant splice isoforms that drive proliferation, evade apoptosis, and resist therapy. These cancer-specific isoforms are invisible to standard genomic pipelines.

**Workflow**:

```bash
# Predict splice sites for BRCA1 with cancer context
agentic-spliceai-predict --genes BRCA1 --base-model openspliceai

# Discover cancer-specific isoforms (Phase 9)
agentic-spliceai discover --genes BRCA1 \
  --context cancer:breast \
  --evidence-sources gtex,tcga,clinvar

# Validate with agentic layer (Phase 7)
agentic-spliceai validate --isoforms output/brca1_novel.parquet \
  --agents literature,expression,clinical
```

**Impact**: Identify tumor-specific BRCA1 isoforms for isoform-selective inhibitors that spare normal tissue function.

### 2. Clinical Genetics: VUS Interpretation

**Challenge**: Thousands of variants of uncertain significance (VUS) in clinical sequencing may affect splicing but lack functional evidence for classification.

**Workflow**:

```bash
# Analyze splice impact of TP53 variants (Phase 8)
agentic-spliceai variant --vcf patient_variants.vcf \
  --genes TP53 \
  --clinvar-cross-reference

# Generate clinical report (Phase 7)
agentic-spliceai report --variants output/tp53_splice_impact.parquet \
  --format clinical \
  --evidence-level acmg
```

**Impact**: Reclassify VUS variants by quantifying their splice-disrupting potential with multi-source evidence, enabling actionable clinical decisions.

### 3. Neurology: Brain-Specific Isoforms

**Challenge**: The brain has the highest rate of alternative splicing of any tissue, with many neurological disorders linked to isoform dysregulation. Autism risk genes alone have hundreds of brain-specific splice variants.

**Workflow**:

```bash
# Discover brain-specific isoforms for autism risk genes (Phase 9)
agentic-spliceai discover \
  --genes SHANK3 NRXN1 SYNGAP1 CHD8 \
  --context tissue:brain \
  --evidence-sources gtex,brainspan

# Cross-reference with known autism associations (Phase 7)
agentic-spliceai validate --isoforms output/asd_novel.parquet \
  --agents literature,expression,conservation
```

**Impact**: Map the brain-specific isoform landscape of autism risk genes to identify therapeutic targets for splice-modulating interventions.

### 4. Drug Development: Isoform-Selective Therapeutics

**Challenge**: Most drugs target proteins without distinguishing between isoforms, leading to off-target effects when disease-relevant and normal isoforms are both inhibited.

**Workflow**:

```bash
# Identify druggable isoform-specific regions (Phase 9)
agentic-spliceai druggability --genes BCL2 MCL1 \
  --isoform-catalog output/novel_isoforms.parquet \
  --assess-selectivity

# Generate drug target report (Phase 7)
agentic-spliceai report --targets output/druggable_isoforms.parquet \
  --format pharma \
  --include-structure-prediction
```

**Impact**: Enable isoform-selective drug design that targets disease-specific variants while sparing normal protein function, reducing toxicity and improving therapeutic windows.

### 5. Biomarker Discovery: Liquid Biopsy

**Challenge**: Current liquid biopsy approaches rely on known mutations and methylation patterns. Disease-specific splice isoforms detectable in circulating RNA represent an untapped biomarker source.

**Workflow**:

```bash
# Discover tissue-specific isoform biomarkers (Phase 9)
agentic-spliceai discover --gene-list data/cancer_panel.txt \
  --context cancer:lung \
  --biomarker-mode \
  --min-tissue-specificity 0.8

# Validate biomarker candidates (Phase 7)
agentic-spliceai validate --isoforms output/biomarker_candidates.parquet \
  --agents expression,clinical \
  --cross-tissue-comparison
```

**Impact**: Identify cancer-specific splice isoforms as novel liquid biopsy biomarkers for early detection, treatment monitoring, and companion diagnostics.

---

Last Updated: December 2026
