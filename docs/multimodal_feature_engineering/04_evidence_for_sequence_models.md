# 4. Evidence for the sequence models

The meta layer's main models read a stretch of DNA letter by letter. For them, a table of chosen positions is the wrong shape. They need the evidence in the same form as the sequence: a value at every nucleotide. This page describes that second form.

**Before this page:** [the nine modalities](02_the_nine_modalities.md).

## From a table to channels

![Left: a feature table with one row per chosen position and about a hundred summary columns. Right: dense channels with nine numbers at every nucleotide of a gene.](../images/feature-two-forms.svg)

***Figure 1.** The two forms. The sequence models read the form on the right: for a gene of L nucleotides, an array of L rows and nine columns, lined up with the letters.*

Think of the rows of [the figure on page 1](01_evidence_around_one_gene.md) stacked into one array. Each row of that figure is a **channel**. The network slides along the gene reading the letters, the base model's scores and the nine channels together.

Two differences from the feature table follow from this:

- **Nothing is sampled.** Every position of the gene is present.
- **Nothing is summarised over a neighbourhood.** A table column such as "average conservation within ten letters" is not needed, because a network that reads neighbouring positions can form that average itself, and others that nobody thought to define.

## The nine channels

| Channel | From modality | One number per position, meaning |
|---|---|---|
| `phylop_score` | conservation | how strongly this letter is preserved across species |
| `phastcons_score` | conservation | probability the letter lies in a conserved stretch |
| `h3k36me3_max` | epigenetic | the mark of transcribed gene bodies, highest across cell types |
| `h3k4me3_max` | epigenetic | the mark of active promoters, highest across cell types |
| `atac_max` | chrom_access | open chromatin by ATAC-seq, highest across cell lines |
| `dnase_max` | chrom_access | open chromatin by DNase-seq, highest across tissues |
| `junction_log1p` | junction | RNA-seq reads spliced at this position, on a log scale |
| `junction_has_support` | junction | 1 if any reads are spliced here, otherwise 0 |
| `rbp_n_bound` | rbp_eclip | how many RNA-binding proteins are observed bound here |

Each measured modality contributes its simplest reading. Where a table has four cross-tissue summaries for a mark, the channel keeps one, the maximum.

Three of the channels are **sparse**: junction reads and protein binding are zero almost everywhere and non-zero at a few positions. The others vary smoothly.

!!! note "The novel-site model reads seven"
    For M3, junction reads define what counts as a positive example, so the two junction channels are left out of its input.

## Getting the channels for a stretch of DNA

```python
from agentic_spliceai.splice_engine.features.dense_feature_extractor import (
    DenseFeatureConfig, DenseFeatureExtractor,
)

extractor = DenseFeatureExtractor(DenseFeatureConfig(build="GRCh38"))
channels = extractor.extract_window("chr1", 11012654, 11025492)   # TARDBP
print(channels.shape)              # (12838, 9): one row per position, nine columns
print(extractor.channel_names)
extractor.close()
```

With the track files stored locally this takes under a minute for a gene of this size.

The extractor reads the same public data as the feature tables: the conservation, histone and accessibility tracks, the table of junction reads and the table of protein-binding sites. [Stage 3 of the meta-layer workflow](../workflows/meta_layer/03_feature_engineering.md) lists the files and how to fetch them.

!!! warning "A failed read is an error, not a zero"
    If a track cannot be read, the extractor stops and reports it. It does not fill the channel with zeros, because a zero is a real measurement ("no reads here") and the two must not be confused.

## Telling "no data" from "measured zero"

A channel is a number at every position, so it cannot be left blank. Where a track holds no value for a position, the channel stores 0. That is also the number for a real measurement of zero.

For junction reads the two mean the same thing: no reads is the measurement. For conservation they do not. A position that is missing from the cross-species alignment and a position that is free to change both read as 0, although only the second says anything about selection.

One pair of channels already keeps the two apart. `junction_has_support` says *whether* there is anything to read, and `junction_log1p` says *how much*. The first is an indicator: it marks where the second carries information.

**The design choice.** The same pattern can be given to every group of evidence: one indicator channel each for conservation, histone marks, accessibility, junction reads and protein binding, set to 1 where the group has data and 0 where it does not. The indicator acts as a mask. Wherever it is 0, the network learns to disregard that group's values and rely on the rest.

| Without indicators | With one indicator per group |
|---|---|
| a missing value and a measured zero are the same number | the two are distinguishable |
| every group of evidence must be present to run the model | a group can be absent, and the model is told so |
| asking what a group contributes means retraining without it | the group can be switched off at prediction time |

An indicator only works if it varies during training. On the reference genome each group is present almost everywhere, so a network would see 1 throughout and learn nothing from it. Training therefore has to blank a randomly chosen group now and then, with its indicator set to 0 (often called modality dropout), so that the network practises predicting without each kind of evidence.

This matters most for evidence that will not always exist: a cell type with no accessibility data, a new assay, or an optional group such as [foundation-model embeddings](02_the_nine_modalities.md#fm-embeddings). The current models read the nine channels above and do not yet carry these indicators.

## Computed once per gene

Reading the tracks is the slow part, so it is done once. For each gene the sequence, the base scores, the nine channels and the labels are saved together in one file, and training reads those files. The [training stage](../workflows/meta_layer/04_training_m1s.md) describes the file, and the [meta-layer architecture](../system_design/meta_layer_architecture.md) shows how the network combines the channels with the sequence.

**Back to: [the overview](README.md)**
