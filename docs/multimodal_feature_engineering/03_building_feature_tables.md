# 3. Building feature tables

This page shows how the modalities are combined into a table: the idea, a small example in Python, the command that builds tables for whole chromosomes, and how to check the result.

**Before this page:** [the nine modalities](02_the_nine_modalities.md).

!!! abstract "What this step reads and writes"
    - **Reads:** the base model's per-position scores, the annotation and genome, and the public data files of each measured modality.
    - **Writes:** one table per chromosome, `analysis_sequences_{chrom}.parquet`, with 116 columns.

## The idea: each modality adds columns

A modality is a small class with one job. It checks that the columns it needs are present, and returns the table with its own columns added. It never changes existing columns. Because of that, modalities can be switched on and off freely and run in any order that satisfies their needs.

```python
from agentic_spliceai.splice_engine.features import FeaturePipeline, FeaturePipelineConfig

config = FeaturePipelineConfig(modalities=["base_scores", "genomic"])
pipeline = FeaturePipeline(config)
enriched = pipeline.transform(predictions)      # predictions: the base model's table
```

`predictions` is the table the base layer produces, with one row per position ([what it contains](../base_layer/02_how_a_prediction_is_computed.md#step-5-the-table)). To see which modalities exist:

```python
FeaturePipeline.available_modalities()
```

A modality of your own is added the same way the built-in ones are, with `FeaturePipeline.register`.

## Which positions get a row

A genome has three billion positions and almost none are splice sites. Computing a hundred columns for each would be slow and mostly wasted. So positions are chosen *before* the modalities run:

- **every position the base model gives a score above 0.01**, which keeps the sites and the near-misses;
- **a random half of one percent of the rest**, as a sample of ordinary background.

For TARDBP that is 79 rows out of 12,838 positions: the ten splice sites and 69 others (near-misses and sampled background).

One modality is the exception to "before". The `base_scores` columns describe a position by the scores of the nucleotides next to it, and those neighbours are mostly not among the chosen rows. So `base_scores` runs first, on every position of each gene, and only the chosen rows are carried on to the other modalities ([page 2a](02a_score_derived_columns.md#where-the-neighbours-come-from)).

## Build tables for whole chromosomes

Which modalities run, and with what settings, is written in a small configuration file called a profile.

| Profile | Modalities | Use |
|---|---|---|
| `default` | 3 | base scores, annotation and genomic context: no external data needed |
| `full_stack` | 9 | everything on the previous page |
| `isoform_discovery` | 8 | for alternative and unannotated sites: it also keeps weakly scored positions and the letters around each site |
| `meta_m3_novel` | 6 | for the novel-site model, without junction reads |

Check a profile without running anything:

```bash
python examples/features/06_multimodal_genome_workflow.py \
    --config-name full_stack --chromosomes chr22 --dry-run
```

The dry run prints the modalities, the columns each will add, and the total (106 for `full_stack`). Remove `--dry-run` to build. Add `--resume` to continue a run that stopped.

The measured modalities read large public files. The first run fetches what it needs; see [Stage 3 of the meta-layer workflow](../workflows/meta_layer/03_feature_engineering.md) for how to download them once and keep a local copy.

!!! tip "When disk space is short"
    `06a_ephemeral_genome_workflow.py` takes the same options and works one chromosome at a time: it computes the base scores, builds the table, and deletes the scores before moving on.

## Check the result before using it

Two scripts check a finished table.

```bash
# do every modality's values sit on the right positions?
python examples/features/verify_feature_alignment.py --chromosomes chr22

# is every expected column present, and filled?
python examples/features/check_modality_completeness.py --chromosomes chr22
```

The first matters most. Each modality looks its values up by chromosome and position, and a table can be full of plausible numbers attached to the wrong rows. The check looks for shuffled rows, values joined to the wrong positions, missing or extra columns, values outside their valid range, and data from the wrong genome build.

## Three things that go wrong

| What happens | Why | What to do |
|---|---|---|
| A model scores almost perfectly | a label or a near-label was used as an input | keep `splice_type` and the other columns in the [leakage list](feature_catalog.md#data-leakage-reference) out of the inputs |
| The same position appears twice | two genes overlap, and each gene contributes its own row | expected: see the [note on overlapping genes](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/features/docs/overlapping-genes-duplicate-positions.md) |
| A measured column is all zero | the modality's data file was missing or unreachable | re-run after fetching the files; the completeness check reports it |

## The three numbers you will see

| Number | What it counts |
|---|---|
| **106** | feature columns from the nine modalities |
| **100** | the columns a tabular model reads: the 106 without the annotation and sequence columns, which are a label and raw text |
| **116** | columns in the file on disk: the 106, plus keys such as chromosome and position, and the three raw base scores |

**Next: [Evidence for the sequence models](04_evidence_for_sequence_models.md)**
