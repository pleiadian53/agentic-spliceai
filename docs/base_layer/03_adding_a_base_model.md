# 3. Adding a base model

The base layer does not care how a model works inside. This page states the one thing it does require, shows the two ways to register a model, and walks through the registered predictor that is least like the others: one built on the SpliceBERT foundation model.

**Before this page:** [how a prediction is computed](02_how_a_prediction_is_computed.md), for the steps a model sits in the middle of.

## The promise

A model can be a base model if, for a list of genes, it returns a table with one row per nucleotide and at least these four columns:

| Column | Meaning |
|---|---|
| `chrom` | the chromosome |
| `position` | the 1-based genome coordinate of the nucleotide |
| `donor_prob` | the probability that it is a donor site |
| `acceptor_prob` | the probability that it is an acceptor site |

The probability of "neither" is whatever is left, `1 - donor_prob - acceptor_prob`. A model may add other columns, and most add strand and gene.

Seen as an array, the output for a sequence of L nucleotides has L rows and three columns: one row per nucleotide, and in each row the probabilities of three classes (donor, acceptor, and neither, meaning the nucleotide is not a splice site). The three sum to 1.

That is the whole contract. It says nothing about the network, the framework, the size of the input window or the training data. A convolutional network and a transformer with a classifier on top both satisfy it.

## Swapping the model

Think of the base layer as a slot. One model sits in it at a time, and any model that keeps the promise can take its place.

![A DNA sequence of L nucleotides enters a slot. Four models are shown for the slot: OpenSpliceAI, which is in use, SpliceAI, a SpliceBERT model with a classifier, and a model you add. Whichever is in the slot, the output is L rows, one per nucleotide, each with a donor, acceptor and neither probability that sum to 1.](../images/base-model-swap.svg)

***Figure 1.** Swapping the base model. Any of these models can sit in the slot. Whichever does, the output has the same shape: one row per nucleotide, with a donor, acceptor and neither probability. Because of that, nothing downstream changes when the model does.*

The models in the slot can differ in almost every way. What they return cannot. Because the output has the same shape every time, everything downstream reads it without knowing which model produced it: the meta layer, the evaluation and the Lab UI need no change when the model does.

In practice, swapping is one word on the command line:

```bash
agentic-spliceai-base predict --predictor openspliceai          --genes DGCR6
agentic-spliceai-base predict --predictor splicebert_classifier --genes DGCR6
```

One thing does not carry over automatically. A meta model learns from one base model's scores, so a meta model trained on OpenSpliceAI's scores has to be retrained before it is used with another base model. The slot makes the base model replaceable. It does not make a trained meta model indifferent to which one it was trained with.

## What a predictor looks like in code

In code the promise is a small interface, `BasePredictor`, defined in [`applications/base_layer/protocol.py`](https://github.com/pleiadian53/agentic-spliceai/blob/main/src/agentic_spliceai/applications/base_layer/protocol.py). A predictor is any object with three facts about itself and three methods.

| Member | What it is |
|---|---|
| `name` | the name used on the command line |
| `training_build` | the genome build the model was trained on, such as `GRCh38` |
| `annotation_source` | the annotation it was trained with, such as `mane` |
| `predict_genes(genes)` | scores a list of genes and returns a `PredictionResult` |
| `predict_chromosomes(chromosomes)` | the same, for every gene on the named chromosomes |
| `describe()` | a short description, shown by `list-predictors` |

A `PredictionResult` carries the table (`positions`), the genes that were processed and the ones that were not found, the running time, and an error message if the run failed.

The build and the annotation are part of the interface for a reason. Coordinates mean nothing without a build, and the commands use these two facts to find the right genome and the right annotation for each model.

Every result is checked before anything uses it. If the four required columns are not all present, the run stops with a message naming the missing ones.

## Two ways to register a predictor

### In code, for a model that lives in this package

Write a class with the members above, and a small function that creates it, marked with `@register_predictor`:

```python
from agentic_spliceai.applications.base_layer import register_predictor

@register_predictor(
    "my_model",
    description={
        "training_build": "GRCh38",
        "annotation_source": "mane",
        "notes": "One line shown by list-predictors.",
    },
)
def _factory():
    return MyModelPredictor()
```

Put the file in `src/agentic_spliceai/applications/base_layer/predictors/` and import it from that folder's `__init__.py`. `openspliceai` and `spliceai` are registered this way.

### In a configuration file, for a model that lives elsewhere

A model trained in another package, or one that needs heavy extra dependencies, does not have to be imported by default. Add an entry to [`configs/predictors.yaml`](https://github.com/pleiadian53/agentic-spliceai/blob/main/src/agentic_spliceai/applications/base_layer/configs/predictors.yaml) that names the function which creates it:

```yaml
predictors:
  my_model:
    factory: "my_package.my_module:make_predictor"
    description:
      training_build: GRCh38
      annotation_source: mane
      notes: "One line shown by list-predictors."
```

The function is only imported when the registry is first used. If the import fails, for example because an optional package is not installed, that one predictor is skipped with a logged message and the others keep working. `splicebert_classifier` is registered this way.

Either way, the model then appears in `agentic-spliceai-base list-predictors` and works with `predict` and `evaluate`.

## The worked example: a predictor built on SpliceBERT

SpliceBERT is a genomic foundation model. It was trained on RNA sequences from many vertebrate species to fill in masked nucleotides, and it has never been told what a splice site is. What it offers is a rich description of each nucleotide in its context: a vector of 512 numbers.

The predictor adds a small classifier on top. The classifier was trained in this project to turn each of those vectors into donor, acceptor and neither probabilities, using MANE splice sites as labels, with a set of chromosomes held out for testing.

| | OpenSpliceAI | SpliceBERT-derived predictor |
|---|---|---|
| Reads | DNA letters, 15,000 at a time | DNA letters, in the windows SpliceBERT accepts |
| In the middle | one convolutional network, five copies averaged | SpliceBERT, then a small convolutional classifier |
| What was trained for splicing | the whole network | only the classifier |
| Returns | the four required columns, and more | the four required columns, and more |

The adapter that makes this a base model is [`predictors/from_checkpoint.py`](https://github.com/pleiadian53/agentic-spliceai/blob/main/src/agentic_spliceai/applications/base_layer/predictors/from_checkpoint.py). For each gene it does four things: gets the gene's sequence the same way every predictor does, runs SpliceBERT over it in overlapping windows and stitches the vectors together, runs the classifier, and maps the output back to genome coordinates with the shared function from [page 2](02_how_a_prediction_is_computed.md#step-4-put-the-scores-back-on-the-genome).

The adapter is written for the general case. It takes the name of a foundation model and the location of a trained classifier, so the same class can serve a classifier trained on another foundation model by registering one more entry.

### What it needs installed

- The `foundation_models` package from this repository, which loads SpliceBERT. It is installed separately because of its size.
- The trained classifier, at `data/models/splicebert_classifier/model/best_model.pt`. The training script is [`examples/foundation_models/07a_direct_shard_splice_predictor.py`](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/foundation_models/07a_direct_shard_splice_predictor.py).

With both in place:

```bash
agentic-spliceai-base predict --predictor splicebert_classifier --genes DGCR6
```

[Page 1](01_running_a_base_model.md#the-same-gene-with-another-model) shows its scores for that gene next to OpenSpliceAI's.

## A checklist for a new predictor

1. **Return the four columns, one row per nucleotide.** The built-in check will tell you if a column is missing.
2. **State the build and the annotation truthfully.** They decide which genome the sequences come from.
3. **Check that scores land on the right base.** This is the step most likely to go wrong, and nothing will warn you. Score a few hundred genes, then count how often the highest score sits exactly on an annotated site, one base before it, and one base after it. A correct predictor puts nearly all of them exactly on the site, on both strands. [Page 4](04_positions_and_coordinates.md#check-that-scores-land-on-the-right-base) has the check and what a healthy result looks like.
4. **Run `evaluate` on a handful of genes** from the model's own training annotation. Nearly every site should be found.
5. **Pair it with its own meta model.** A meta model learns from one base model's scores. Trained on OpenSpliceAI's scores, it should not be fed another model's. Using a new base model with the meta layer means recomputing the base scores and retraining ([the workflow](../workflows/meta_layer/README.md), from stage 2).

The SpliceBERT-derived predictor shows why step 3 matters. Its classifier was trained with labels one position away from where the annotation puts them, so its raw output peaks one base off. The adapter corrects for that with a fixed shift of one position when it maps scores to coordinates. The check in step 3 is how that was found, and how it was confirmed that the other models need no shift.

**Next: [Positions and coordinates](04_positions_and_coordinates.md)**
