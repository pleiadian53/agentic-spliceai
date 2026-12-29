# Base-layer architecture

This page is the map of the base layer's code: which module does what, and how a request travels through them. For how to use the base layer, start with the [base-layer overview](../base_layer/README.md).

## The base layer in one picture

![A request names a predictor. The registry finds it. Shared steps extract gene sequences, cut them into windows with context, run the model and map the output to genome coordinates. The result is one table that the meta layer, evaluation and the Lab UI read.](../images/base-layer-components.svg)

***Figure 1.** The base layer on one page. A request names a model, the registry finds it, shared steps turn a gene into scores, and everything downstream reads one table. For a whole genome, a chunked workflow repeats the shared steps a few hundred genes at a time and can resume after a stop.*

A request names a model. A registry turns the name into a predictor. The predictor uses shared code to fetch sequences, run the model and place the scores on the genome. What comes back is one table, the same shape whichever model produced it.

## Two packages

The code is in two packages with different jobs.

| Package | Job |
|---|---|
| `agentic_spliceai.applications.base_layer` | The front door. Defines what a predictor is, keeps the registry of predictors, and provides the `agentic-spliceai-base` command. |
| `agentic_spliceai.splice_engine.base_layer` | The machinery. Extracts sequences, runs the convolutional models, maps scores to coordinates, compares calls with annotations, and runs genome-scale jobs in chunks. |

The first depends on the second. Nothing in the second knows about the registry.

### The front door: `applications/base_layer/`

| Module | What it is responsible for |
|---|---|
| `protocol.py` | The contract. `BasePredictor` says what a predictor must offer, `PredictionResult` is what it returns, and `validate_prediction_result` checks the required columns. |
| `registry.py` | Finding predictors by name. `register_predictor` for models in this package, `configs/predictors.yaml` for models that live elsewhere. |
| `predictors/openspliceai.py`, `predictors/spliceai.py` | Thin adapters over the machinery for the two convolutional models. |
| `predictors/from_checkpoint.py` | The adapter for a foundation model plus a trained classifier. Registered as `splicebert_classifier`. |
| `runner.py` | Runs a predictor over genes or chromosomes, checks the result, and saves `predictions.parquet` with a run manifest. |
| `evaluator.py` | Runs a predictor and compares its calls with annotated sites. |
| `cli.py` | The `list-predictors`, `predict` and `evaluate` subcommands. |
| `tracking.py` | Optional logging of evaluation runs to an experiment tracker. |

### The machinery: `splice_engine/base_layer/`

| Module | What it is responsible for |
|---|---|
| `data/preparation.py`, `data/genomic_extraction.py`, `data/sequence_extraction.py` | Reading an annotation, finding genes, cutting their sequences from the genome, deriving splice sites from exon edges. |
| `prediction/core.py` | The steps of a prediction: cutting a sequence into blocks with context, running a model, and `genomic_positions_for_indices`, the one place that maps output order to genome coordinates. |
| `prediction/evaluation.py` | Comparing calls with annotated sites, filtering an annotation by transcript, and analysing which sites were missed. |
| `models/runner.py` | `BaseModelRunner`: runs OpenSpliceAI or SpliceAI on named genes or on explicit regions. |
| `models/config.py` | Settings for a run, including where genome-scale output goes. |
| `workflows/prediction.py` | `PredictionWorkflow`: the chunked, resumable run for many genes. |
| `io/artifacts.py` | Writing each chunk safely and finding finished chunks on resume. |
| `data/position_types.py`, `utils/coordinate_adjustment.py` | Helpers for within-gene numbering and for models whose output needs a positional shift. |

Genome files, annotation files and model weights are located by `splice_engine/resources/`, from the entries in the project's `settings.yaml`. Each base model has an entry there stating its build and annotation.

## How a request travels

Take `agentic-spliceai-base predict --predictor openspliceai --genes DGCR6 --output-dir out/`.

1. `cli.py` checks that the genome and annotation for the model's build are in place.
2. `registry.py` looks up `openspliceai` and creates its predictor.
3. The predictor calls `BaseModelRunner`, which finds the gene in the model's annotation and extracts its sequence.
4. `prediction/core.py` cuts the sequence into blocks, runs the five models and averages them, and maps each score to its coordinate.
5. `runner.py` checks that the table has the required columns and writes it.

For `splicebert_classifier`, steps 3 and 4 are carried out by its own adapter: the same sequence extraction, then the foundation model and the classifier, then the same coordinate function.

For a whole genome, `PredictionWorkflow` repeats steps 3 and 4 for one chunk of genes at a time and saves each chunk before starting the next.

## Five decisions that shape it

**One contract.** A base model is anything that returns a donor and an acceptor probability for every nucleotide. Because everything downstream reads only that, adding a model changes nothing downstream.

**One place for coordinates.** Mapping a model's output order to genome positions is done by a single function that every predictor calls. A mistake there is silent and severe, so it is not left to each adapter.

**A model declares its build and annotation.** Coordinates are only meaningful with a build, and the right gene list depends on the annotation. Both are part of the predictor's interface, and nothing assumes a default.

**Heavy dependencies are optional.** A predictor registered through the configuration file is imported only when first used. If its package is missing, that predictor is skipped and the others still work.

**Genome-scale output is a set of files, one per chromosome.** The base model runs once. The meta layer, the feature tables and the evaluations then read the saved scores, so nothing downstream has to run the base model again.

## Earlier entry points

The command `agentic-spliceai-predict` and the function `quick_predict` in `splice_engine/api.py` predate the registry. They remain installed, cover OpenSpliceAI and SpliceAI, and are described briefly on [the first base-layer page](../base_layer/01_running_a_base_model.md#two-earlier-entry-points).

## Read next

- [Running a base model](../base_layer/01_running_a_base_model.md)
- [How a prediction is computed](../base_layer/02_how_a_prediction_is_computed.md)
- [Adding a base model](../base_layer/03_adding_a_base_model.md)
- [Positions and coordinates](../base_layer/04_positions_and_coordinates.md)
