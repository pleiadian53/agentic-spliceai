# 2. The nine modalities

A modality is one kind of evidence about a position. This page goes through them in three groups: what the model itself says, what the annotation and sequence say, and what has been measured in cells.

The first two groups need no experiment: they come from the base model's output, the annotation and the DNA letters. The third group is **measured**: it comes from experiments in cells. Within the first two, the columns built from the model's scores and from the letters around a position are called context-derived on this page, because each describes a position by its surroundings.

**Before this page:** [evidence around one gene](01_evidence_around_one_gene.md).

![The base model's output table on the left, one row per position. Nine coloured blocks each add columns to it: base scores 43, annotation 3, sequence 3, genomic 4, conservation 9, epigenetic 12, junction 12, RNA-binding proteins 8, chromatin accessibility 12. On the right: 106 feature columns, 116 on disk, and 8 optional.](../images/feature-modalities-add-columns.svg)

***Figure 1.** One table, nine groups of columns. Every modality starts from the same table of positions and adds its own columns to it, without changing anyone else's.*

## Group 1: what the base model says

### `base_scores` (43 columns) { #base-scores }

The base model gives three probabilities per position: donor, acceptor and neither. This modality turns them into 43 columns that describe a position's score **in its neighbourhood**: how high it is, how far it stands above the positions next to it, whether the donor or the acceptor reading dominates, and how sure the model is.

None of this is a new measurement. On the [figure of evidence along a gene](01_evidence_around_one_gene.md), all 43 columns come from the top row. Figure 2 enlarges that row at two positions.

![Top: the base model's score along the gene TARDBP, with ten tall spikes. Two positions are enlarged. Panel a, a strong donor at chr1:11,013,965, scores 0.999 while the two positions on each side score below 0.001. Panel b, a weak look-alike at chr1:11,013,012, scores 0.055, also with neighbours below 0.001. Below: seven groups of columns computed from these numbers, 43 in total.](../images/base-score-zoom.svg)

***Figure 2.** Zooming in on the base model's row. Each panel shows one position and the two positions on either side of it, with the DNA letters underneath. Both positions sit on a `GT`, the two letters that begin almost every intron. The 43 columns are different ways of describing the five bars in a panel.*

**The seven groups.**

| Group | Columns | The question it answers | Examples |
|---|---|---|---|
| The three scores | 3 | what did the model say here? | `donor_score`, `acceptor_score`, `neither_score` |
| Scores of the neighbours | 4 | what did it say one and two positions away, on each side? | `context_score_m1`, `context_score_p2` |
| The three scores compared | 7 | which reading dominates, and how sure is the model? | `splice_neither_logodds`, `probability_entropy` |
| The neighbourhood summarised | 3 | how high are the neighbours taken together? | `context_neighbor_mean`, `context_max` |
| Shape of the donor peak | 11 | does the donor score stand out from its surroundings? | `donor_is_local_peak`, `donor_signal_strength` |
| Shape of the acceptor peak | 11 | the same for the acceptor score | `acceptor_is_local_peak`, `acceptor_signal_strength` |
| Donor against acceptor | 4 | is this a donor-like or an acceptor-like position? | `type_signal_difference`, `score_difference_ratio` |

In the column names, `m` means minus (the position before, in genomic coordinates) and `p` means plus (the position after). The [catalog](feature_catalog.md#base-scores) gives the formula for every column.

**The two positions of Figure 2, as numbers.** These are computed with every position of the gene in the table, so the neighbours are the adjacent letters.

| Column | Meaning | Strong donor | Weak look-alike |
|---|---|---|---|
| `donor_score` | the model's donor probability | 0.999 | 0.055 |
| `context_neighbor_mean` | average score of the four neighbours | 0.00002 | 0.000003 |
| `donor_is_local_peak` | 1 if higher than both immediate neighbours and above 0.001 | 1 | 1 |
| `donor_signal_strength` | score minus the neighbours' average | 0.999 | 0.055 |
| `splice_neither_logodds` | log of (donor + acceptor) over neither | 6.6 | −2.9 |
| `probability_entropy` | uncertainty across the three classes | 0.010 | 0.212 |

**What the example shows.** Both positions are peaks. A base model of this kind puts its score on single letters, so even a weak candidate is a one-letter spike: across the 12,838 positions of this gene, only 13 are donor peaks by this definition, and the five reference donors are among them. Being a peak therefore narrows the field from thousands of positions to a handful. What separates the two panels is the height of the peak and how the three probabilities are shared: at the strong donor nearly all the probability is on "donor", while at the look-alike 95% of it is on "neither".

**Why it helps.** A tabular model sees one row at a time. Without these columns it would know a position's score and nothing about its surroundings. With them, one row carries the local picture.

!!! note "Which positions count as neighbours"
    A neighbour is the row just before or after a position in the table, within the same gene, in order of genomic coordinate. In a table that holds every position, as in Figure 2, those are the adjacent letters. The genome-wide tables keep only the positions chosen by sampling ([page 3](03_building_feature_tables.md)), and there the neighbours are the nearest kept positions, typically around a hundred letters away. In those tables the shape columns compare a position with the nearest other candidates, not with the letters next to it.

!!! info "The sequence models do not read these columns"
    A network that reads the base model's three scores at every position can see the shape of a peak for itself. The 43 columns exist for models that read a table.

## Group 2: what the annotation and the sequence say

The `sequence` and `genomic` modalities describe the DNA around a position, as `base_scores` describes the model's output around it. These are the two families of context-derived columns: one built from scores, one from letters.

### `annotation` (3 columns)

Whether the position is an annotated splice site, and of which transcript. **The first of these columns is the label a model is trained to predict.** It is carried in the table and must never be used as an input.

### `sequence` (3 columns)

The DNA letters in a window around the position, with the window's coordinates. A tabular model does not read letters directly, so this is carried mainly for the next modality and for inspection.

Hand-built summaries of the letters, such as counts of short words (k-mers), motif scores or measures of sequence complexity, are not computed here. The sequence models read the letters themselves and learn such patterns from the data, and a learned description of the sequence is what the [optional tenth modality](#fm-embeddings) provides.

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

## The optional tenth: `fm_embeddings` (8 columns) { #fm-embeddings }

**What it is.** A foundation model for DNA, such as Evo2, is trained on very large amounts of sequence to predict letters from their context. Along the way it builds an internal description of every position: a vector of several thousand numbers called an embedding. That description is learned from sequence alone, without splice-site labels, and the model can draw on far more context than a base model's window.

**How it becomes columns.** Several thousand numbers per position are too many to store or to feed to a small model. They are reduced by principal component analysis (PCA), which finds the few directions along which the embeddings differ most and keeps a position's coordinate on each. The modality keeps six such components, plus two summaries: the length of the vector, and how much it differs from its neighbours'. The reduction is fitted on the training chromosomes only.

**Why it would help.** The other computed columns describe a narrow neighbourhood. An embedding can carry what lies further away: the kind of region a position sits in, and sequence patterns that nobody defined by hand.

**Where it stands.** The modality is implemented and switched off. Producing embeddings at every position of a genome with a model of this size is a large GPU job, beyond what has been run so far, so no model in this project reads these columns yet. The intended use is as a tenth group of evidence: eight more columns in the feature table, and the same reduced embedding as extra channels for the [sequence models](04_evidence_for_sequence_models.md).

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
