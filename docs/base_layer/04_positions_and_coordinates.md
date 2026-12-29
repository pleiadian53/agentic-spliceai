# 4. Positions and coordinates

Every table in the base layer has a column called `position`. This page says exactly what that number means, how the two strands are handled, and how to check that a model's scores sit on the base they belong to.

It earns a page of its own because mistakes here are silent. A score placed one base off, or on the mirror-image position of a reverse-strand gene, raises no error. The model simply appears to miss every site.

**Before this page:** [how a prediction is computed](02_how_a_prediction_is_computed.md), step 4.

## What `position` means

**A position is a 1-based coordinate on the reference genome.** The first base of a chromosome is 1. This matches the annotation files (GTF and GFF), so a position in a score table and a position in an annotation can be compared directly.

**The position of a splice site is the edge base of the exon.** For a donor that is the last base of the exon, and for an acceptor it is the first base of the exon. The intron's own letters lie just outside.

Take the first intron of DGCR6, on the forward strand of chromosome 22:

Where exon 1 ends:

| Coordinate | 18,906,482 | 18,906,483 | 18,906,484 | 18,906,485 | 18,906,486 |
|---|:---:|:---:|:---:|:---:|:---:|
| Base | C | A | **G** | G | T |
| Part of | exon 1 | exon 1 | exon 1, its last base | intron | intron |

Where exon 2 begins:

| Coordinate | 18,906,562 | 18,906,563 | 18,906,564 | 18,906,565 | 18,906,566 |
|---|:---:|:---:|:---:|:---:|:---:|
| Base | C | A | G | **C** | T |
| Part of | intron | intron | intron | exon 2, its first base | exon 2 |

The intron begins with `GT` and ends with `AG`, as nearly all introns do. The splice-site positions are the bold bases on the exon side:

| Site | Position | The base there | The intron letters next to it |
|---|---:|---|---|
| Donor of exon 1 | 18,906,484 | `G`, the last base of the exon | `GT` at 18,906,485 and 18,906,486 |
| Acceptor of exon 2 | 18,906,565 | `C`, the first base of the exon | `AG` at 18,906,563 and 18,906,564 |

The label tables use this convention, and so do the scores: a model's donor score for this site is highest at 18,906,484, not at the `G` of `GT`.

Other tools draw the line elsewhere. Some databases record a splice site as the first or last base of the intron, which differs by one. When bringing in sites from another source, check which convention it uses before comparing.

## Strand

A gene on the reverse strand is transcribed from its higher coordinate to its lower one. Two things follow.

**"First" and "last" swap.** On the reverse strand, an exon's donor is at its *lower* coordinate and its acceptor at its *higher* one, because the transcript runs the other way.

**The model's output runs backwards along the genome.** The sequence is reverse-complemented before the model sees it, so the first score returned belongs to the gene's highest coordinate.

![Two panels for a five-nucleotide gene at coordinates 100 to 104. On the forward strand, output index 0 maps to coordinate 100. On the reverse strand the order is mirrored and index 0 maps to 104.](../images/base-layer-strand-map.svg)

***Figure 1.** Putting scores back on the genome. A reverse-strand gene is handed to the model already reverse-complemented, so the first score returned belongs to the gene's highest coordinate. One function, `genomic_positions_for_indices`, holds this rule for the whole base layer.*

One function holds this rule for the whole base layer, so that no predictor has to work it out again:

```python
from agentic_spliceai.splice_engine.base_layer.prediction.core import genomic_positions_for_indices

genomic_positions_for_indices(gene_start=100, gene_end=104, strand="+", n=5).tolist()
# [100, 101, 102, 103, 104]

genomic_positions_for_indices(gene_start=100, gene_end=104, strand="-", n=5).tolist()
# [104, 103, 102, 101, 100]
```

It also takes a `transcript_offset`, for a model whose output is known to sit a fixed number of bases from the annotated one. The offset is counted in the direction of transcription, so the same value is right on both strands.

## Chromosome names and genome builds

Two more things have to match before positions can be compared.

**The build.** A coordinate is only meaningful together with the genome build it refers to. Position 18,906,484 on chromosome 22 is a different base in GRCh37 than in GRCh38. Each base model declares the build it was trained on, and nothing in the base layer assumes one.

**The chromosome name.** Some files write `chr22` and others write `22`. In this project the MANE files use the prefix and the Ensembl files do not. Joining two tables on a chromosome column that disagrees in this way returns nothing, with no error. A helper puts names into the form a build uses:

```python
from agentic_spliceai.splice_engine.base_layer.data.preparation import normalize_chromosomes_for_build

normalize_chromosomes_for_build(["21", "chrX"], "GRCh38")   # ['chr21', 'chrX']
normalize_chromosomes_for_build(["chr21"], "GRCh37")        # ['21']
```

The column itself is always called `chrom`. Older files that call it `seqname` are renamed on loading.

## Check that scores land on the right base

This check answers one question: when the model gives a high score, is it at the annotated site, or next to it?

The idea is to look up the score at each annotated site, and then again one and two bases to either side. If the positions are right, the high scores are at the sites themselves and nowhere else.

```python
import polars as pl

scores = pl.read_parquet("data/mane/GRCh38/openspliceai_eval/precomputed/predictions_chr21.parquet",
                         columns=["gene_name", "position", "strand", "donor_prob", "acceptor_prob"])
sites = (pl.read_csv("data/mane/GRCh38/splice_sites_enhanced.tsv", separator="\t", schema_overrides={"chrom": pl.Utf8})
         .filter(pl.col("chrom") == "chr21")
         .unique(["gene_name", "position", "strand", "splice_type"])
         .select(["gene_name", "position", "strand", "splice_type"]))

print("shift  strand  sites  score above 0.5")
for shift in [-2, -1, 0, 1, 2]:
    # move each site by `shift` bases in the direction the gene is transcribed
    moved = sites.with_columns(
        pl.when(pl.col("strand") == "+").then(pl.col("position") + shift)
          .otherwise(pl.col("position") - shift).alias("position"))
    at = moved.join(scores, on=["gene_name", "position", "strand"]).with_columns(
        pl.when(pl.col("splice_type") == "donor").then(pl.col("donor_prob"))
          .otherwise(pl.col("acceptor_prob")).alias("score"))
    for strand in ["+", "-"]:
        g = at.filter(pl.col("strand") == strand)
        print(f"{shift:+d}     {strand}       {g.height:5,d}  {(g['score'] > 0.5).mean():.1%}")
```

For OpenSpliceAI on chromosome 21:

| Shift from the annotated base | Forward strand (1,921 sites) | Reverse strand (1,640 sites) |
|---:|---:|---:|
| −2 | 0.0% | 0.0% |
| −1 | 0.0% | 0.0% |
| **0** | **95.9%** | **96.0%** |
| +1 | 0.0% | 0.0% |
| +2 | 0.0% | 0.0% |

This is what a healthy result looks like: a single sharp row at zero, the same on both strands.

How to read other outcomes:

| What you see | What it means |
|---|---|
| the high row is at +1 or −1 on both strands | the model's output is offset by one base in the direction of transcription; correct it with `transcript_offset` |
| the forward strand is right and the reverse strand is near zero everywhere | the reverse-strand positions are mirrored or not flipped |
| the high row is at +1 on one strand and −1 on the other | a shift was applied in genome direction when it should follow the direction of transcription |
| no row is high | the wrong build, or chromosome names that do not match, so the join finds little |

The same idea checks a *label* table without any model: count how often the two letters beside each site are `GT` and `AG`, separately for each strand. [Stage 1 of the workflow](../workflows/meta_layer/01_data_preparation.md#check-the-result-before-moving-on) has that check.

## Positions counted from the start of the gene

Occasionally it is more convenient to number positions within a gene: 1 for the first base transcribed, 2 for the next, and so on. On the forward strand, position 1 is the gene's lowest coordinate. On the reverse strand it is the highest.

Helpers convert in both directions:

```python
from agentic_spliceai.splice_engine.base_layer.data import absolute_to_relative, relative_to_absolute

# a reverse-strand gene from 41,196,312 to 41,277,500
absolute_to_relative(41277500, gene_start=41196312, gene_end=41277500, strand="-")   # 1
relative_to_absolute(1, gene_start=41196312, gene_end=41277500, strand="-")          # 41277500
```

The base layer's own tables always use genome coordinates. Within-gene numbering appears in one place, the per-nucleotide file written by the earlier `agentic-spliceai-predict` command, which carries both: `position` counted within the gene and `genomic_position` on the genome. If a `position` column holds small numbers starting near 1, it is the within-gene kind.

**Next: [When recall is low](05_when_recall_is_low.md)**
