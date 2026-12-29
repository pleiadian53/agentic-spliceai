# 5. When recall is low

You score a gene, compare the calls with a list of known splice sites, and the model appears to have missed a large share of them. Before concluding that the model is poor, check two other explanations. Both are common, they look alike in a summary number, and they call for opposite responses.

**Before this page:** [positions and coordinates](04_positions_and_coordinates.md).

![Left: the answer key lists more sites than the model was trained on. The model's peaks sit exactly on the sites it learned, and the extra sites get no score. Right: a coordinate shift. Every peak is displaced from its site by the same small distance.](../images/base-layer-low-recall.svg)

***Figure 1.** Two reasons a base model can seem to miss sites. Left: the answer key lists sites from transcripts the model was not trained on, while its peaks sit exactly on the sites it learned. Right: a coordinate shift, where every peak misses its site by the same small distance.*

## Reason 1: the answer key has more transcripts than the model learned

A gene is usually spliced in more than one way, and annotations differ in how many of those ways they record. MANE records about one transcript per gene. Ensembl records many.

A base model trained on MANE learns the sites of that one transcript. Ask it about the same gene with Ensembl as the answer key, and the key now includes sites that only the gene's other transcripts use. The model gives those almost no score. It was never shown them.

Here is the same set of OpenSpliceAI scores on chromosome 21, compared with three answer keys. Nothing about the model or the scores changes between rows.

| Answer key | Transcripts per gene (median) | Sites | Sites with a score above 0.5 within two bases |
|---|---:|---:|---:|
| MANE, the annotation the model was trained with | 1 | 3,560 | 96.0% |
| Ensembl, one transcript per gene | 1 | 3,826 | 87.5% |
| Ensembl, all transcripts | 8 | 4,763 | 72.3% |

The drop from the first row to the last is not the model getting worse. The denominator grew by a third, and nearly all of the added sites are ones the model had no way to learn.

**How to recognise it**

- The scores at the missed sites are near zero, and there is no high score one or two bases away.
- The sites that are missed belong to few transcripts; the sites shared by most of a gene's transcripts are found.
- Both strands are affected equally.

**What to do**

To judge the base model itself, score it against the annotation it was trained with. To see what it leaves on the table, score it against a broader one, and read the difference as a measure of what is still to be found, not as an error rate.

That remaining gap is the reason the meta layer exists. M2-S keeps the base model fixed and learns the alternative sites from a broader annotation and from measured evidence. The [M2 results](../meta_layer/results/m2_alternative.md) report how much of the gap it closes.

Two functions and one script help separate the cases:

```python
from agentic_spliceai.splice_engine.base_layer.prediction.evaluation import (
    filter_annotations_by_transcript,
    splice_site_gap_analysis,
)

# keep one transcript per gene: the one with the most splice sites
one_per_gene = filter_annotations_by_transcript(annotations_df, mode="canonical")

# for each missed site: how many transcripts use it, and is there any signal nearby?
gap = splice_site_gap_analysis(predictions, annotations_df)
```

```bash
# both views at once for a gene, with the breakdown of what was missed
python examples/base_layer/03_prediction_with_evaluation.py --gene TP53 --gap-analysis
```

!!! warning "Reduce the answer key only to match the model's training"
    Keeping one transcript per gene is right for a model trained on one transcript per gene. It is wrong for a model trained on a broad annotation. M2-S exists to find the sites MANE leaves out, so scoring it against a one-transcript key would count each of its correct alternative-site calls as a false alarm.

## Reason 2: the scores are on the wrong base

The second explanation has nothing to do with biology. The model found the sites, and its scores were written down next to them: one base to the side, or at the mirror-image position on a reverse-strand gene.

This happens at the seams between tools. One counts positions from 0 and another from 1. One marks a splice site as the last base of the exon and another as the first base of the intron. One flips reverse-strand genes and another does not.

**How to recognise it**

- At a missed site the score is near zero, but there is a high score a fixed, small distance away, and it is the same distance for every site.
- Often only one strand is affected. That alone is strong evidence, since no biological effect respects strand in that way.
- The loss is large and uniform. A model that finds 96% of sites on one strand and almost none on the other has a coordinate problem.

**How to confirm it**

Run the check on [page 4](04_positions_and_coordinates.md#check-that-scores-land-on-the-right-base). It looks up the score at each annotated site and at one and two bases to either side. A correct pipeline gives one sharp row at zero shift, the same on both strands. A shifted one gives the same sharp row at a different shift.

**What to do**

Fix it where the scores are given their coordinates, not afterwards. For a predictor, that is the `transcript_offset` passed to `genomic_positions_for_indices` in its adapter ([page 3](03_adding_a_base_model.md#a-checklist-for-a-new-predictor)). OpenSpliceAI and SpliceAI need no offset in this pipeline. The SpliceBERT-derived predictor needs one base, and its adapter applies it.

!!! note "Move the scores, not the calls"
    It is tempting to leave the scores where they are and nudge the positions of the final calls. That repairs one use of the scores and leaves every other use wrong. The meta layer reads the score *at* each position, and so do the feature tables and any per-site lookup. Correct the positions of the score array itself, once, before anything is computed from it.

For a model whose shift differs by site type and by strand, the base layer has utilities that take a table of four shifts and apply them to the score arrays (`apply_custom_adjustments`), and that can estimate the table from a sample of genes and save it (`get_or_detect_adjustments`). They are in [`base_layer/utils/coordinate_adjustment.py`](https://github.com/pleiadian53/agentic-spliceai/blob/main/src/agentic_spliceai/splice_engine/base_layer/utils/coordinate_adjustment.py). None of the registered models needs them.

## Telling the two apart

| | More transcripts in the key | Scores on the wrong base |
|---|---|---|
| Score at a missed site | near zero | near zero |
| Score one or two bases away | also near zero | high, at the same distance every time |
| Which sites are missed | those used by few transcripts | all kinds alike |
| Strands | both the same | often one strand only |
| Changes when the key is the training annotation | yes, recall returns to its usual level | no |
| What to do | nothing to fix in the base model; this is the meta layer's job | fix the coordinate mapping |

A sensible order: run the shift check first, since it takes seconds and settles the second explanation outright. If it is clean, the first explanation is the one to look at.

## A third, smaller reason: the cutoff

A site can also be missed because its score is real but below the cutoff. Each model has its own scale, as the two columns on [page 1](01_running_a_base_model.md#the-same-gene-with-another-model) show, so a cutoff of 0.5 suits some models better than others. For a fair comparison between models, let each use the cutoff that serves it best, and compare ranking measures that do not depend on a cutoff. [Stage 6 of the workflow](../workflows/meta_layer/06_evaluation.md#how-the-numbers-are-computed) explains both.

**Next: [Preparing data from the command line](06_data_preparation_cli.md)**
