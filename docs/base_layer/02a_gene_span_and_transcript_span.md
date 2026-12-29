# 2a. Gene span, transcript span and pre-mRNA

[Page 2](02_how_a_prediction_is_computed.md) says the model is given "the gene's sequence", and that the papers behind these models call the same thing a pre-mRNA. For a gene with one transcript, that is the whole story. This page is about genes with several transcripts, where "the gene's sequence" and "one pre-mRNA" stop being the same stretch, and about what that does to the scores.

**Before this page:** [how a prediction is computed](02_how_a_prediction_is_computed.md), Step 1 and Step 2.

!!! abstract "The short version"
    - A pre-mRNA is one transcript, unspliced. A gene span covers all of a gene's transcripts together.
    - With one transcript per gene the two are identical. With several, the gene span can be longer at either end.
    - The extra letters change the score of a site only if the site is within 5,000 letters of them. In practice that means a transcript's first donor, and to a smaller degree its last acceptor.
    - A longer span also lets the model score positions the reference transcript does not cover.

## Three names for a stretch of letters

| Name | What it covers | Introns included? |
|---|---|---|
| **Transcript span** | from where one transcript starts to where it ends | yes |
| **Pre-mRNA** | the unspliced RNA copy of one transcript, so the same letters as its transcript span (with `U` for `T`) | yes |
| **Gene span** | from the earliest start to the latest end of *all* the gene's transcripts | yes |
| **Mature mRNA** | one transcript after splicing: its exons joined together | no |

The first two are the same letters. The last one is not an input to these models at all, because the splice sites are gone from it. The one that needs care is the third.

![Three transcripts of one gene drawn on the same stretch of DNA. The reference transcript covers the middle. A second transcript starts further upstream and a third ends further downstream. The transcript span covers the reference transcript only; the gene span covers all three.](../images/gene-span-and-transcript-span.svg)

***Figure 1.** One gene, several transcripts, two spans. The transcript span is the extent of one transcript, which is one pre-mRNA. The gene span runs from the earliest start to the latest end of all the gene's transcripts, so it can include a stretch on either side that the reference transcript does not.*

## When the two are the same, and when they are not

It depends on the annotation the gene is looked up in.

**A curated set with one transcript per gene.** MANE lists 19,288 genes, and 19,225 of them have exactly one transcript. For those genes the gene span *is* the transcript span, and the model is given exactly one pre-mRNA. OpenSpliceAI was trained on this set, so a prediction by gene name repeats the conditions of training.

**A broad annotation.** Ensembl records a median of six transcripts for a protein-coding gene. Take the genes that have a MANE Select transcript and compare that transcript's span with the Ensembl gene span:

- In about three of these genes out of five, the gene span is longer.
- The extra is usually small. In half of the genes where it is longer, the difference is about 500 letters or fewer.
- It is not always small. In about one of these genes in five, the gene span is longer by 5,000 letters or more.

So the question is a practical one: when the model is given the longer span, do the scores change?

## Where the extra letters can reach

One fact from [Step 2](02_how_a_prediction_is_computed.md#step-2-cut-the-sequence-into-blocks-each-with-its-surroundings) settles most of it. The model scores a position from the 5,000 letters on either side of it and nothing else. A site deep inside a transcript has the same 5,000 letters around it whichever span was cut, so its score cannot change.

Only a site within 5,000 letters of a transcript's end can be affected. There, one span supplies blanks beyond the end and the other supplies real letters.

![Two rows show the input around a transcript's first donor. Given the transcript span, everything before the transcript start is blank and the first-donor score averages 0.86. Given the gene span, real letters precede the transcript and the score averages 0.70.](../images/first-donor-context.svg)

***Figure 2.** The same first donor, with and without letters before the transcript. Given the transcript span, the model sees blanks before the first exon, as it did in training. Given the gene span, it sees the genome there. The bars show the mean first-donor score over the 38 genes measured below.*

## What was measured

Forty genes on chromosome 22 whose Ensembl gene span is longer than their MANE Select transcript (by at least 200 letters) were scored twice with OpenSpliceAI: once on the transcript span and once on the gene span. The table compares the two runs at the 772 splice sites of the MANE transcripts.

Each row is a group of sites. For each group the table gives two things, once per run: the average score of its sites, and how many of them score above 0.5.

| Sites | How many | Mean score, transcript span | Mean score, gene span | Above 0.5, transcript span | Above 0.5, gene span |
|---|---|---|---|---|---|
| First donor, where the gene span extends upstream | 38 | 0.857 | 0.701 | 36 | 30 |
| Last acceptor, where the gene span extends downstream | 19 | 0.953 | 0.918 | 18 | 18 |
| Every other site | 715 | 0.951 | 0.951 | 692 | 692 |

The first donor is the donor at the end of the first exon, the site nearest the start of the transcript. The last acceptor opens the final exon, so it is the site nearest the end. The 0.5 is only a convenient marker for "clearly called", not a recommended cutoff.

Three things to read from it:

1. **Almost every site is untouched.** The 407 sites further than 5,000 letters from both ends of their transcript have identical scores in the two runs, as the rule above predicts. The rest move little: five of them by more than 0.05, and none across 0.5.
2. **The first donor loses signal.** It sits close to the start of the transcript (a median of 174 letters in), so the letters before the transcript are well inside its 5,000. Its score fell in 34 of the 38 genes, and in 13 of them by more than 0.1.
3. **The last acceptor is affected less**, because it usually sits further from the end of the transcript, behind a long final exon.

??? info "Why the first donor in particular"
    A likely explanation is in how these models were trained. Each training example was one transcript with blanks on either side, so every first donor the model ever saw came shortly after a run of blanks. The blanks became part of the evidence: "a transcript starts here, so the next good donor motif is the first donor". Elsewhere a donor is supported by the acceptor that opens its exon. A first exon has no such acceptor, so when real letters replace the blanks the model sees an exon that nothing opens.

    The authors of OpenSpliceAI report the same behaviour for the first donor of *CFTR*: found when the gene is flanked with blanks, nearly gone when the blanks are replaced with the genome upstream ([Chao et al., 2025](https://doi.org/10.1101/2025.03.20.644351)).

### The longer span also finds more

The gene span is not only a risk to one site. It adds positions that the reference transcript does not cover at all. In the same forty genes the extra stretches held about 224,000 positions. Fourteen of them scored above 0.5, and thirteen of those fourteen are splice sites that Ensembl annotates in another transcript of the gene.

### One gene, to try

*UPB1* is on the forward strand of chromosome 22. Its MANE transcript starts at 24,495,332, and the Ensembl gene span starts 1,225 letters earlier. The first donor is at 24,495,507.

```python
import polars as pl
from agentic_spliceai.splice_engine.base_layer.models.runner import BaseModelRunner

spans = pl.DataFrame({
    "gene_id": ["UPB1_transcript", "UPB1_gene"],
    "chrom": ["chr22", "chr22"],
    "start": [24495332, 24494107],     # the gene span starts 1,225 letters earlier
    "end": [24528390, 24528390],
    "strand": ["+", "+"],
})
scores = BaseModelRunner().predict_spans("openspliceai", spans, verbosity=0)
print(scores.filter(pl.col("position") == 24495507).select("gene_id", "position", "donor_prob"))
```

```text
shape: (2, 3)
┌─────────────────┬──────────┬────────────┐
│ gene_id         ┆ position ┆ donor_prob │
│ ---             ┆ ---      ┆ ---        │
│ str             ┆ i64      ┆ f64        │
╞═════════════════╪══════════╪════════════╡
│ UPB1_transcript ┆ 24495507 ┆ 0.915456   │
│ UPB1_gene       ┆ 24495507 ┆ 0.569707   │
└─────────────────┴──────────┴────────────┘
```

## Which span to give the model

| What you want | Give the model | Why |
|---|---|---|
| The sites of one known transcript, scored as the model was trained | that transcript's span | its first donor and last acceptor keep the signal training gave them |
| Every site a gene might use, across its transcripts | the gene span | positions outside the reference transcript are scored too |
| A region with no annotated gene | the region | there is no transcript to respect; expect a first donor to score lower than it would with blanks before it |
| Two sets of scores to compare | the same kind of span for both | otherwise the two differ near transcript ends for a reason that has nothing to do with the sequence |

How the routes on [page 1](01_running_a_base_model.md) map onto this:

- **By gene name** (`--genes`), the span is the one recorded in the model's own annotation. For OpenSpliceAI that is the MANE gene, which is a single transcript for nearly every gene.
- **By coordinates** (`predict_spans`), the span is whatever you pass, as in the example above.
- **A genome-wide run against a broad annotation** uses that annotation's gene spans. This is how genes and transcripts outside the curated set get scored at all.

The meta layer is trained and evaluated on scores computed the same way, so it meets the same behaviour at transcript ends in both, and learns from it along with everything else in the scores.

**Next: [Adding a base model](03_adding_a_base_model.md)**
