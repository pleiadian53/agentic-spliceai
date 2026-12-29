# 2. The nine modalities

A modality is one kind of evidence about a position. This page goes through them in three groups: what the model itself says, what the annotation and sequence say, and what has been measured in cells.

**Before this page:** [evidence around one gene](01_evidence_around_one_gene.md).

![The base model's output table on the left, one row per position. Nine coloured blocks each add columns to it: base scores 43, annotation 3, sequence 3, genomic 4, conservation 9, epigenetic 12, junction 12, RNA-binding proteins 8, chromatin accessibility 12. On the right: 106 feature columns, 116 on disk, and 8 optional.](../images/feature-modalities-add-columns.svg)

***Figure 1.** One table, nine groups of columns. Every modality starts from the same table of positions and adds its own columns to it, without changing anyone else's.*

## Group 1: what the base model says

### `base_scores` (43 columns)

The base model gives three probabilities per position. This modality describes the *shape* of those scores around the position: how high the score is, how sharply it rises above its neighbours, whether the donor or the acceptor score dominates, and how uncertain the model is.

**Why it helps.** A true site is usually a single sharp spike. A broad low bump, or a position where donor and acceptor scores compete, behaves differently. These columns let a model tell the cases apart.

## Group 2: what the annotation and the sequence say

### `annotation` (3 columns)

Whether the position is an annotated splice site, and of which transcript. **The first of these columns is the label a model is trained to predict.** It is carried in the table and must never be used as an input.

### `sequence` (3 columns)

The DNA letters in a window around the position, with the window's coordinates. A tabular model does not read letters directly, so this is carried mainly for the next modality and for inspection.

### `genomic` (4 columns)

Where the position lies within its gene (as a fraction, and as distances to each end), and the share of G and C letters nearby.

## Group 3: what has been measured

These five come from public experiments. They are what "measured evidence" refers to elsewhere in the documentation.

### `conservation` (9 columns)

**What it measures.** How much a position has been preserved across species. Two scores are used: phyloP, a per-letter score that is high where change has been resisted, and phastCons, the probability that the letter sits inside a conserved stretch.

**Why it bears on splicing.** Exons and the signals that define them are under selection, so conservation rises at real exon boundaries. A motif that looks like a splice site but is not conserved is less likely to be one.

**Source.** Alignments of 100 vertebrate genomes, from the UCSC Genome Browser. The columns hold the score at the position and summaries of a small window around it.

### `epigenetic` (12 columns)

**What it measures.** Two chemical marks on the histone proteins that package DNA. H3K36me3 is deposited along a gene as it is transcribed, and is denser over exons than introns. H3K4me3 marks active promoters.

**Why it bears on splicing.** Splicing happens while the gene is being transcribed, and H3K36me3 follows exon structure. H3K4me3 mostly says where transcription starts, which helps place a position within the gene.

**Source.** ENCODE ChIP-seq in five cell types. The columns summarise across them: the highest and average signal, in how many cell types the mark is present, how much it varies, and the contrast between the exon side and the intron side.

### `junction` (12 columns)

**What it measures.** RNA-sequencing reads that span a splice junction. Each one is a direct observation that splicing joined two positions.

**Why it bears on splicing.** It is the closest thing to seeing the event. It also shows *how often* and *in which tissues* a site is used, and how many partner sites it joins to.

**Source.** GTEx, across 54 tissues. The columns hold the read count (on a log scale), the number of partners, in how many tissues the junction appears, and how usage is shared among competing junctions.

!!! warning "Junction reads can be the answer, not a clue"
    For the novel-site model (M3), junction reads are what defines a positive example. That model is therefore trained without the junction columns. Giving a model its own answer as an input is called leakage, and the [catalog](feature_catalog.md#data-leakage-reference) lists the columns to keep out.

### `rbp_eclip` (8 columns)

**What it measures.** Where RNA-binding proteins have been observed bound to RNA. These proteins recruit or block the splicing machinery.

**Why it bears on splicing.** Whether a site is used often depends on which proteins bind near it. Two families matter most and are counted separately: SR proteins, which usually promote the use of a site, and hnRNPs, which often suppress it.

**Source.** ENCODE eCLIP experiments in two cell lines. The columns hold how many proteins are bound, the strongest signal, and whether a known splicing regulator is among them.

### `chrom_access` (12 columns)

**What it measures.** How open the DNA is, by two methods: ATAC-seq and DNase-seq.

**Why it bears on splicing.** Open chromatin marks active regulatory regions and transcribed genes. On its own it says little about an individual splice site, but it tells a model whether the surrounding region is active at all.

**Source.** ENCODE: ATAC-seq in five cell lines and DNase-seq in five tissues. Six columns for each method, summarised across samples in the same way as the histone marks.

## The optional tenth: `fm_embeddings` (8 columns)

A foundation model trained on DNA produces an internal vector for each position. This modality reduces that vector to eight numbers. It is switched off by default, because producing the vectors needs a GPU run of its own.

## What "summarised across tissues" means

Most measured modalities come from several cell types, and a model that should work in general cannot depend on one of them. So each is reduced to a few numbers that describe the set:

| Summary | Question it answers |
|---|---|
| maximum | is the signal strong anywhere? |
| mean | is it strong on average? |
| breadth | in how many cell types or tissues is it present? |
| variance | does it differ between them? |

A site used everywhere and a site used in one tissue can have the same maximum. Breadth and variance are what separate them.

For longer notes on each data source, see the working notes on [conservation](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/features/docs/conservation_scores/conservation-scores-tutorial.md), [histone marks](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/features/docs/epigenetic_marks/epigenetic-marks-tutorial.md), [junction reads](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/features/docs/junction_reads/junction-reads-tutorial.md), [RNA-binding proteins](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/features/docs/rbp_eclip/rbp-eclip-tutorial.md) and [chromatin accessibility](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/features/docs/chromatin_accessibility/chromatin-accessibility-tutorial.md).

**Next: [Building feature tables](03_building_feature_tables.md)**
