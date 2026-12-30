# Where labels for induced splicing can come from

The [first](01_variant_effects_and_the_label_gap.md) and [second](02_from_sites_to_junctions.md) pages of this series reach the same conclusion from two directions: predicting how splicing *changes* is held back by data, not by modelling. What is needed is a record of which junctions appear or disappear under a stated cause.

This page surveys where such records exist, how much work each takes to use, and which ones this project went on to use. It ends with a snapshot of related tools.

To follow it you need one term from the earlier pages: a **junction** is one donor splice site joined to one acceptor, and a sequencing read that spans a junction is direct evidence that it was used.

*Part of the [design discussions](README.md). Previous: [from splice sites to junctions](02_from_sites_to_junctions.md).*

---

## 1. What a useful record looks like

Whatever the cause, a variant, the loss of a regulatory protein, a drug, a tissue, the useful record has the same shape:

> under this cause, in this gene, these junctions were used more and these were used less.

That shared shape is the reason one model family can hope to cover several kinds of cause. The cause becomes an input; the output is always a change in junction or site usage.

## 2. The sources, and what became of them

Ordered by how much work each takes to turn into labels.

### Usable more or less as published

| Source | What it records | Used here? |
|---|---|---|
| **GTEx junction reads** | junction usage across healthy human tissues | **yes**: the two junction-read channels of M1-S and M2-S |
| **SpliceVault** | rare and hidden junctions seen across hundreds of thousands of public RNA-seq samples | **yes**: the main source of training positives for M3 |
| **ENCODE long-read sequencing** | whole transcripts read end to end, including junctions in no annotation | **yes**: the independent truth set that M3 is scored against |
| **GTEx splice QTLs** | common variants statistically tied to a change in junction usage, per tissue | not yet. The natural first source for a variant model, biased towards common variants |
| **SpliceVarDB, ClinVar** | variants with a verdict on whether they affect splicing, without junction positions | SpliceVarDB in the predecessor's experiments; ClinVar for the variant-ranking benchmark |
| **MutSpliceDB** | variants with the observed kind of splicing consequence | for the variant-consequence benchmark |

### Need processing

| Source | What it records | Used here? |
|---|---|---|
| **ENCODE knockdown RNA-seq** | RNA sequencing after a splicing regulator is knocked down, with matched controls | **yes**: the basis of M4, starting with one collection of knockdowns in one cell line ([current counts](../methods/07_m4_perturbation_response.md)) |
| **TCGA tumour RNA-seq** | tumour mutations alongside junction usage in the same tumour | not directly |

### Heavy to assemble

| Source | What it records | Used here? |
|---|---|---|
| **Uniform reprocessing of large cohorts** (or the pre-computed junction tables of recount3) | junction counts per individual, which would allow rare variants to be tied to junction changes | no |
| **Drug and antisense-oligonucleotide studies** | junction changes after a splicing-modifying treatment | no. The cleanest signal for a treatment model, and it has to be collected study by study |

**Reading the pattern.** The sources the project used are the ones where reads can be counted directly: tissues, long reads, knockdowns. The variant sources, where the cause is known but the junction-level outcome is not recorded, remain the unsolved part, as the [first page](01_variant_effects_and_the_label_gap.md) explains.

## 3. Why knockdowns came first

Among the sources that record a *change*, knockdown experiments have three properties the others lack together.

- **The cause is controlled.** One protein is removed, and a matched control is sequenced alongside.
- **The outcome is measured at every position.** Treated and control reads give a before and an after for each junction, with no inference needed.
- **There are many of them in one consistent format.**

Their limits are equally clear: one or two cell lines, so nothing about neurons or other tissues, and effects that are often indirect.

## 4. Related tools: a snapshot from March 2026

This section records what the field looked like when the analysis was written. **It has not been kept up to date**, and it lists what each tool sets out to do, not how well it does it; see the papers for performance.

**Per-position splice-site prediction.** The mature category.

| Tool | Notes |
|---|---|
| SpliceAI | the reference model; trained on canonical transcripts |
| OpenSpliceAI | an open reimplementation, retrained on MANE |
| Pangolin | adds tissue-specific outputs for a small set of tissues |
| SpTransformer | transformer-based, with tissue-specific outputs |

**Variant effect on splicing.**

| Tool | Predicts |
|---|---|
| AbSplice, AbSplice2 | whether a variant causes aberrant splicing in a given tissue |
| MMSplice, MTSplice | change in inclusion of an exon |
| SpliceVault | the likely kind of mis-splicing, by lookup of events seen before |

**Junction level.**

| Tool | Predicts |
|---|---|
| Splam | whether a given donor-acceptor pair is a real junction |
| AlphaGenome | junction strength for donor-acceptor pairs, from very long sequence input |

**Conditioned on a perturbation.** The youngest category at the time.

| Tool | Cause considered |
|---|---|
| ChemSplice | drug treatment |
| KATMAP | knockdown of a splicing factor |
| TrASPr | experimental condition, including sequence design |

**Genomic foundation models** such as Evo 2, Borzoi and SpliceBERT can be turned into splice predictors, or supply features to one.

**The gap as it appeared then.** No open tool combined three things: prediction at the junction level, conditioning on an external cause, and awareness of tissue. That gap is the reason M4 exists. Whether it is still open should be checked against current literature before it is repeated.

## 5. Why combine evidence instead of training one large model

An end-to-end model that reads a very long stretch of sequence and predicts junctions directly is possible, and takes training at a scale few groups have.

The meta layer makes a different trade.

- A base model supplies the sequence grammar of splicing.
- Conservation says which positions are under selection.
- Chromatin tracks say what is active.
- Junction reads say what is used, and by which pairs.
- A small network learns to combine them.

This needs far less data and compute, and each ingredient can be replaced as better data arrives. What it gives up is the ability to learn interactions the separate ingredients do not expose. How the trade has worked out is on the [results pages](../../results/meta_layer/README.md): strongly for annotated sites, weakly for sites in no annotation.

## References

**Data**

- GTEx: [gtexportal.org](https://gtexportal.org/home/downloads)
- SpliceVault: [Nature Genetics 2023](https://www.nature.com/articles/s41588-022-01293-8), [code](https://github.com/kidsneuro-lab/SpliceVault)
- recount3: [recount.bio](https://recount.bio/)
- ENCODE: [encodeproject.org](https://www.encodeproject.org/)

**Tools**

- SpliceAI: [Cell 2019](https://doi.org/10.1016/j.cell.2018.12.015)
- OpenSpliceAI: [eLife 2025](https://elifesciences.org/articles/107454)
- Pangolin: [Genome Biology 2022](https://doi.org/10.1186/s13059-022-02664-4)
- AbSplice: [Nature Genetics 2023](https://doi.org/10.1038/s41588-023-01373-3); AbSplice2: [bioRxiv 2025](https://www.biorxiv.org/content/10.1101/2025.07.16.665183v2)
- MMSplice: [Nature Methods 2019](https://doi.org/10.1038/s41592-019-0339-6); MTSplice: [Genome Biology 2021](https://doi.org/10.1186/s13059-021-02273-7)
- Splam: [Genome Biology 2024](https://doi.org/10.1186/s13059-024-03379-4)
- AlphaGenome: [Nature 2025](https://doi.org/10.1038/s41586-025-10014-0)
- Evo 2: [bioRxiv 2025](https://doi.org/10.1101/2025.02.18.638918)
- Borzoi: [Nature Genetics 2025](https://doi.org/10.1038/s41588-024-02053-6)
- ChemSplice: [bioRxiv 2024](https://doi.org/10.1101/2024.03.20.585793)
- KATMAP: [Nature Biotechnology 2025](https://doi.org/10.1038/s41587-025-02881-9)
- SpTransformer: [Nature Communications 2024](https://doi.org/10.1038/s41467-024-53088-6)
- SpliceBERT: [Briefings in Bioinformatics 2024](https://doi.org/10.1093/bib/bbae163)
- TrASPr: [eLife 2025](https://elifesciences.org/reviewed-preprints/106043)
