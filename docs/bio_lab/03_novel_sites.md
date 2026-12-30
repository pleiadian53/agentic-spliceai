# 3. Novel Site Explorer

The Genome View asks whether a model found a gene's *annotated* sites. This page asks the discovery question: **in this gene, which positions that no annotation lists look most like splice sites?**

The answer is a ranked list. That is also how the novel-site model (M3) is evaluated, by how many true sites appear near the top of each gene's list, so the page has the same shape as the evaluation.

![The Novel Site Explorer for DHX29: a gene selector, six summary tiles, and a ranked table of candidates with the meta model's score, the base model's score and rank, the dinucleotide, and independent evidence.](../images/bio_lab/novel-sites.png)

***Figure 1.** The Novel Site Explorer for DHX29. Annotated sites are removed before ranking, so every row is a position no annotation lists. The first row is a known disease site that the base model ranks 284th.*

## What a row shows

| Column | Meaning |
|---|---|
| **#** and **M3** | the candidate's rank and score from the novel-site model |
| **Base** and **Base rank** | the base model's score for the same position, and where that would place it |
| **Type** | donor or acceptor |
| **Dinuc** | the two letters at the splice site: `GT` for a donor, `AG` for an acceptor |
| **Independent evidence** | whether long-read sequencing found this site, and whether it is a known disease site |

The **Dinuc** column is worth a glance. Nearly all real splice sites carry `GT` or `AG`, read on the gene's strand. A list where every row shows the right pair for its type is a list whose coordinates are right.

## The evidence is independent of the model

The badges come from two sources the model was not trained on:

- **Long-read transcripts** from ENCODE, which sequence whole RNA molecules and so observe splice junctions directly. The badge gives the number of biological samples the site was seen in.
- **Disease sites** held out from training: positions known to be used in a disease state.

The collection the model *was* trained on is not shown as evidence. Showing it would only say that the model found what it was taught.

## Which genes can be opened here

Only the 4,956 genes on chromosomes 1, 3, 5, 7 and 9. These chromosomes were held out, so the model never saw any of these genes in training, and nothing shown here is a recalled answer. A star in the gene list marks the 165 genes that contain a known disease site.

A gene from another chromosome, such as BRCA1 or TP53, opens the page with a message naming this set.

## A good first gene: DHX29

| M3 rank | Type | M3 score | Base score | Base rank | Dinuc | Long-read |
|---|---|---|---|---|---|---|
| 1 | acceptor | 1.000 | 0.000 | 284 | AG | 8 samples, and a disease site |
| 2 | donor | 1.000 | 0.001 | 13 | GT | none |
| 3 | donor | 1.000 | 0.040 | 2 | GT | 1 sample |

The first row is an acceptor that appears when the splicing factor SF3B1 is mutated. Long reads confirm it in eight samples. The base model gives it a score near zero and ranks it 284th in the gene. The novel-site model ranks it first.

`ATP6V1A` is a good second gene.

## How to read the list

**A low base score is expected.** These are sites the reference annotation does not have, and a base model trained on that annotation has no reason to score them. What the page shows is a change in ranking.

**A top candidate is still a candidate.** In DHX29, ten of the top twenty are confirmed by long reads, and the other ten are not. Treat the list as a way to decide what to look at first. The measured performance over all held-out genes is on the [M3 results page](../results/meta_layer/m3_novel.md).

The novel-site model appears only on this page. It is judged by ranking within a gene, which the Genome View and the Metrics Dashboard are not built to show.

**Next: [Metrics Dashboard](04_metrics.md)**
