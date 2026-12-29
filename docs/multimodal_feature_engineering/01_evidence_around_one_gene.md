# 1. Evidence around one gene

Before any pipeline, it helps to look at the evidence itself. This page takes one gene, TARDBP, and reads the measurements along it, then compares two positions side by side.

![Nine rows on a shared genomic axis for the gene TARDBP: the base model's scores, two conservation scores, two histone marks, two measures of open chromatin, RNA-seq junction reads and bound RNA-binding proteins. Dashed lines mark the annotated splice sites.](../images/evidence-along-a-gene.svg)

***Figure 1.** Measured evidence along TARDBP. The top row shows the six exons of the reference transcript. Every other row is one measurement at each of the gene's 12,838 positions, scaled to its own maximum.*

## Reading the rows

**The base model** gives ten sharp spikes, one at each annotated splice site: blue for donors, red for acceptors. Everywhere else it is near zero. This is the starting point the other rows add to. The feature table also carries 43 columns that describe the shape of these scores around a position. They are computed from this row and add no new measurement, so they have no row of their own here; [page 2 enlarges this row](02_the_nine_modalities.md#base-scores) to show them.

**Conservation** measures how little a position has changed across species. Both rows rise over the exons and fall in the introns. Exons code for protein, so changes there are usually harmful and are removed by selection.

**H3K36me3** is a chemical mark on the proteins DNA is wound around. It is laid down along a gene as the gene is transcribed, so it covers the whole gene body. **H3K4me3** marks active promoters, and here it sits at the very start of the gene.

**Open chromatin** (ATAC-seq and DNase-seq) shows where DNA is unpacked and accessible. Like H3K4me3, it peaks at the promoter.

**Junction reads** are the most direct evidence. When a cell's RNA is sequenced, some reads span a splice junction: they start in one exon and continue in the next. Each such read is an observation that the two ends were joined. The row is empty except for thin bars at the positions where that happened.

**RNA-binding proteins** are the molecules that help decide where splicing happens. The row counts how many have been observed bound at each position. Binding clusters around the exons.

## What the rows say that the base model does not

Look again at the junction row. It has bars at all ten annotated sites, and at other positions too. Counting them:

| | Positions |
|---|---|
| Positions in TARDBP with junction reads | 35 |
| Of these, splice sites of the reference transcript | 10 |
| Of these, splice sites that the broader Ensembl annotation lists | 32 |

The base model scores ten sites. The sequencing data shows splicing at 35 positions, and nearly all the extra ones are sites of other transcripts of the same gene. That is information the base model was never given, and it is why a model that also reads this row can find sites the base model misses.

## Two positions, side by side

The same evidence, as numbers, for two positions in the gene. One is a real donor site. The other is an ordinary position about 950 letters away, in the first intron.

| Measurement | A donor site (11,013,965) | An intron position (11,013,012) |
|---|---|---|
| Base model's donor score | 0.999 | 0.055 |
| Conservation, phyloP | 9.70 | 1.41 |
| Conservation, phastCons | 1.000 | 0.004 |
| H3K36me3 (highest of five cell types) | 11.5 | 0.9 |
| H3K4me3 (highest of five cell types) | 14.7 | 43.9 |
| Open chromatin, ATAC-seq | 0.31 | 6.79 |
| Junction reads (log scale) | 15.5 | 0 |
| Tissues in which the junction is seen | 54 | 0 |

Three things to notice:

- **Several independent measurements agree about the donor.** It is strongly conserved, it lies in the transcribed body of the gene, and reads are spliced there in all 54 tissues that were sequenced.
- **A high value is not always a vote for a splice site.** The intron position has the *higher* H3K4me3 and open-chromatin values, because it is close to the promoter. Those two measurements say where the gene starts, not where it is spliced.
- **No single measurement would do.** Each one is informative about something slightly different, which is the reason to combine them, and the reason to let a model learn how.

The next page takes the measurements one at a time.

**Next: [The nine modalities](02_the_nine_modalities.md)**
