# 1. Running a base model

The base layer is the first of the system's three layers, and the only one that reads raw DNA. Its job is narrow: given a stretch of sequence, say for every nucleotide how likely it is to be a donor site, an acceptor site, or neither. It uses nothing but the sequence itself.

Everything else starts from that answer. The meta layer takes the base layer's scores and improves them with measured evidence, such as conservation and RNA-seq reads. The agentic layer then checks the most interesting candidates against literature and data. Variant analysis and the Lab UI read the base scores directly.

![DNA enters the base layer, which scores every nucleotide as donor, acceptor or neither. The meta layer improves those scores with measured evidence, and the agentic layer checks candidate sites. Variant analysis and the Lab UI also read the base scores directly.](../images/base-layer-in-the-system.svg)

***Figure 1.** Where the base layer sits. It is the only layer that reads raw DNA. The meta layer improves its scores, the agentic layer checks candidates, and variant analysis and the Lab UI read the scores directly.*

So the base layer matters in two ways. On its own, it is a splice-site predictor you can run on any gene. Within the system, it is the starting point whose strengths and blind spots every later layer inherits. A base model trained on one transcript per gene finds canonical sites very well and alternative ones poorly, and that gap is what the meta layer is built to close.

This page shows how to run it: how to get scores for a gene, a chromosome or any region, with any registered base model. It follows one small gene from the command to the table of scores, so you can see exactly what comes back.

**Before this page:** the [overview](README.md), for what a base model is and what it promises to return.

## Before you start

- The `agentic-spliceai` environment is active. See the [setup guide](../SETUP.md).
- The reference genome and the annotation for the model you want are in place. Each model works on the genome build it was trained on: `openspliceai` and `splicebert_classifier` use GRCh38 with the MANE annotation, and `spliceai` uses GRCh37 with Ensembl. [Resource management](../system_design/resource_management.md) explains where these files go.

The commands on this page check that these files exist before they run, and tell you which one is missing if not.

## See which models are available

```bash
agentic-spliceai-base list-predictors
```

```
Predictor             Build   Annotation  Notes
openspliceai          GRCh38  mane        Ensemble of 5 models, PyTorch backend (MPS-capable).
spliceai              GRCh37  ensembl     Ensemble of 5 models, TensorFlow backend.
splicebert_classifier GRCh38  mane        SpliceBERT embeddings + dilated-CNN head; requires foundation_models
```

The name in the first column is what you pass to `--predictor`.

## Score one gene

DGCR6 is a convenient first gene. It is short (5,769 nucleotides), sits on the forward strand of chromosome 22, and has five exons, so it has exactly eight splice sites: four donors and four acceptors.

```bash
agentic-spliceai-base predict \
    --predictor openspliceai \
    --genes DGCR6 \
    --output-dir output/base_layer/dgcr6_openspliceai
```

This takes a few seconds on a laptop. It writes two files:

| File | What it holds |
|---|---|
| `predictions.parquet` | one row for every nucleotide of the gene, with its scores |
| `run_manifest.json` | which model ran, which genes were processed, which could not be found, how long it took |

Without `--output-dir` the command runs and prints a one-line summary, and nothing is saved.

### What the table looks like

```python
import polars as pl

scores = pl.read_parquet("output/base_layer/dgcr6_openspliceai/predictions.parquet")
print(scores.height)        # 5769: one row per nucleotide
print(scores.head(3))
```

| chrom | position | strand | donor_prob | acceptor_prob | neither_prob |
|---|---:|---|---:|---:|---:|
| chr22 | 18906320 | + | 0.000 | 0.000 | 1.000 |
| chr22 | 18906321 | + | 0.000 | 0.000 | 1.000 |
| chr22 | 18906322 | + | 0.000 | 0.000 | 1.000 |

Almost every row looks like these three: the model is sure the nucleotide is not a splice site. The interesting rows are the few where a score is high.

```python
called = scores.filter((pl.col("donor_prob") > 0.5) | (pl.col("acceptor_prob") > 0.5))
print(called.select(["position", "donor_prob", "acceptor_prob"]))
```

There are exactly eight, and they are the gene's eight annotated splice sites.

### The same gene with another model

Change one word to use the predictor built on SpliceBERT:

```bash
agentic-spliceai-base predict \
    --predictor splicebert_classifier \
    --genes DGCR6 \
    --output-dir output/base_layer/dgcr6_splicebert
```

Side by side, at the eight annotated sites:

| Position | Site | Exon | OpenSpliceAI | SpliceBERT-derived |
|---:|---|---:|---:|---:|
| 18,906,484 | donor | 1 | 0.998 | 0.902 |
| 18,906,565 | acceptor | 2 | 0.987 | 0.665 |
| 18,906,725 | donor | 2 | 0.980 | 0.988 |
| 18,910,172 | acceptor | 3 | 0.993 | 0.970 |
| 18,910,272 | donor | 3 | 0.983 | 0.915 |
| 18,910,888 | acceptor | 4 | 0.994 | 0.959 |
| 18,911,028 | donor | 4 | 0.994 | 0.949 |
| 18,911,540 | acceptor | 5 | 0.965 | 0.912 |

![The gene DGCR6 with its five exons. Two panels show the scores OpenSpliceAI and the SpliceBERT-derived predictor give at the gene's eight annotated splice sites. All eight score well above 0.5 in both, and no other position does.](../images/base-layer-one-gene-two-models.svg)

***Figure 2.** The gene DGCR6 scored by two base models. Each stem is the score at one of the gene's eight annotated splice sites. Both models find all eight, and neither gives any other position in the gene a score above 0.5.*

Both models find all eight sites and call nothing else in the gene. Their scores differ in size, which is normal: each model has its own sense of how confident a 0.9 is. That is why a threshold chosen for one model should not be reused for another.

The two tables share the columns that matter (`chrom`, `position`, `donor_prob`, `acceptor_prob`). Each model may add a few of its own, such as gene boundaries, and code that reads the table should rely only on the shared ones.

## From Python

The command is a thin layer over a small Python interface.

```python
import polars as pl
from agentic_spliceai.applications.base_layer import get_predictor, list_predictors

print([p["name"] for p in list_predictors()])
# ['openspliceai', 'spliceai', 'splicebert_classifier']

predictor = get_predictor("openspliceai")
result = predictor.predict_genes(["DGCR6"])

print(result)
# PredictionResult(predictor=openspliceai, positions=5769, genes=1, runtime=2.26s, ok)

scores = result.positions          # the same table as predictions.parquet
```

`result.processed_genes` and `result.missing_genes` say which of the genes you asked for were found, and `result.error` is set if the run failed. Every registered model returns this same kind of object, so the lines above work unchanged with `get_predictor("splicebert_classifier")`.

## A whole chromosome

```bash
agentic-spliceai-base predict --predictor openspliceai --chromosomes 21 \
    --output-dir output/base_layer/chr21_openspliceai
```

Chromosome names are accepted with or without the `chr` prefix. This scores every gene on the chromosome that the model's annotation lists, and holds the whole result in memory before writing it. That is fine for a small chromosome. For several chromosomes or the whole genome, use the chunked route below.

## A region that is not a gene in the model's annotation

The commands above look genes up in the annotation the model was trained with. A gene that annotation does not list, or an arbitrary stretch of genome, can still be scored, because the model only needs sequence. Give the coordinates directly:

```python
import polars as pl
from agentic_spliceai.splice_engine.base_layer import BaseModelRunner

spans = pl.DataFrame({
    "gene_id": ["region_1"],
    "chrom": ["chr22"],
    "start": [18906320],      # 1-based, inclusive
    "end": [18912088],
    "strand": ["+"],
})
scores = BaseModelRunner().predict_spans("openspliceai", spans)
```

The table that comes back has the same columns and the same coordinate convention as the gene-based route. This is how the system scores genes that only a broader annotation lists, without ever dropping them for lack of scores.

## Check the scores against the annotation

`evaluate` runs the same prediction and then compares the calls with the annotated splice sites.

```bash
agentic-spliceai-base evaluate --predictor openspliceai --genes DGCR6 \
    --output-dir output/base_layer/dgcr6_eval
```

It reports two kinds of number and saves both to `eval_metrics.json`.

**Counts at a cutoff.** How many annotated sites were found, how many were missed, and how many calls were false. A call counts as correct when it is within two nucleotides of an annotated site of the same type and its score is above `--threshold` (0.5 unless you change it). For DGCR6: 8 found, none missed, no false calls.

**Ranking measures that need no cutoff.** These are computed over every position that was scored, with nothing sampled:

| Field | What it measures |
|---|---|
| `donor_pr_auc`, `acceptor_pr_auc`, `macro_pr_auc` | PR-AUC for each site type, and their mean |
| `top_k_accuracy` | of a gene's top-scoring positions, as many as it has true sites, the share that are true sites |
| `f1_optimal_threshold`, `f1_optimal_macro_f1` | the cutoff that serves this model best on these genes, and the F1 it reaches there |
| `n_scored_positions`, `n_donor_sites`, `n_acceptor_sites` | the size of the pool the measures were computed over |

For the donor score, the positives are the annotated donor sites and the negatives are every other scored position. That is the same definition the meta-layer evaluation uses, so the numbers can be compared. [Stage 6 of the workflow](../workflows/meta_layer/06_evaluation.md#how-the-numbers-are-computed) explains why the whole background has to be counted.

Two cautions when reading the result. On a handful of well-studied genes from the model's own training annotation, any working model scores close to perfectly, so a small run tells you the model is wired up correctly and little more. And a model should be judged on genes it was not trained on: for the registered models those are the genes on chromosomes 1, 3, 5, 7 and 9.

## The whole genome

Scoring every gene takes hours and produces hundreds of millions of rows, so it is done in pieces: a few hundred genes at a time, each piece saved as it finishes, with the ability to pick up where it stopped.

```bash
python examples/base_layer/05_genome_precomputation.py --all
python examples/base_layer/05_genome_precomputation.py --all --resume     # continue after a stop
```

This writes one file per chromosome to the place the meta layer reads from. [Stage 2 of the workflow](../workflows/meta_layer/02_base_scoring.md) describes the options, and [the next page](02_how_a_prediction_is_computed.md#scaling-to-a-genome) explains how the pieces work.

## Two earlier entry points

Two older ways in are still installed and still work:

- the command `agentic-spliceai-predict`
- the function `quick_predict` in `agentic_spliceai.splice_engine.api`

They run OpenSpliceAI or SpliceAI only. Without `--chunk-size`, they return a short table of candidate sites with their scores and not a row for every nucleotide. With `--chunk-size`, `agentic-spliceai-predict` runs the same chunked workflow as the genome script above. New code should use `agentic-spliceai-base` or `get_predictor`, which work for every registered model.

## If something goes wrong

| What you see | Likely cause | What to do |
|---|---|---|
| `Unknown predictor` | a typo in the name | run `list-predictors` and copy the name |
| a gene listed under missing genes | the model's annotation does not include that gene, or the symbol differs | check the symbol, or score it by coordinates with `predict_spans` |
| a warning about missing data before the run | the genome or annotation for that model's build is not in place | follow the command the warning prints; `--strict-preflight` turns the warning into a stop |
| `splicebert_classifier` fails to load | the foundation-model package or the classifier's weights are not installed | see [adding a base model](03_adding_a_base_model.md#the-worked-example-a-predictor-built-on-splicebert) |
| memory runs out on a chromosome | the whole result is held in memory | use the chunked route |

**Next: [How a prediction is computed](02_how_a_prediction_is_computed.md)**
