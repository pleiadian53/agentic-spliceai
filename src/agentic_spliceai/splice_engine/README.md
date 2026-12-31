# Splice engine

The splice engine is the part of the package that predicts splice sites. It holds the base layer, the evidence pipeline, the meta layer and the evaluation code they share.

It is self-contained. Predicting needs this package, a reference genome, an annotation and the weights of a base model, and nothing else has to be installed. The [setup page](../../../docs/SETUP.md) lists the data.

## What is in it

| Folder | Holds |
|---|---|
| `base_layer/` | Loading a base model, scoring a gene, the chunked workflow for whole chromosomes, and the tables a run writes |
| `features/` | The evidence modalities, the pipeline that adds their columns to a table, and the channels read by the sequence models |
| `meta_layer/` | The meta models, their training and inference, and variant scoring |
| `eval/` | Metrics, operating points, gene splits and novel-site ranking, shared by the layers |
| `resources/` | The registry that resolves a model's genome build, annotation and file paths |
| `config/` | The settings file (`settings.yaml`) and its loader |
| `cli/` | The `agentic-spliceai-predict` and `agentic-spliceai-prepare` commands |
| `meta_models/` | The prediction workflow behind `agentic-spliceai-predict` when it is run without chunking |
| `agentic_layer/` | Agents that read the engine's outputs and apply splice-specific analysis |
| `data/`, `utils/` | Sampling and homology helpers; data-frame, device and file utilities |
| `docs/` | Working notes on the engine's entry points |

## A first prediction

From the command line:

```bash
# One or more genes, with the default base model (OpenSpliceAI on GRCh38)
agentic-spliceai-predict --genes BRCA1 TP53

# A whole chromosome, in chunks that can be resumed
agentic-spliceai-predict --chromosomes 21 --chunk-size 500

# The original SpliceAI, on GRCh37
agentic-spliceai-predict --base-model spliceai --genes BRCA1
```

From Python:

```python
from agentic_spliceai.splice_engine.api import quick_predict

results = quick_predict(genes=["BRCA1", "TP53"])
positions = results["positions"]   # one row per position scored above 0.1
```

Each base model is paired with the genome build and annotation it was trained on, and the engine resolves those for you: OpenSpliceAI with GRCh38 and MANE, SpliceAI with GRCh37 and Ensembl.

## Entry points

| Entry point | Use it for |
|---|---|
| `agentic-spliceai-predict` | predictions from the command line, for genes or chromosomes |
| `agentic-spliceai-prepare` | extracting gene sequences and annotated splice sites |
| `quick_predict()` in `api.py` | a prediction in one call |
| `SplicePredictionAPI` in `api.py` | the same, as an object that keeps its configuration |
| `run_base_model_predictions()` | full control over a run |
| `agentic-spliceai-base` | running any registered base model, including ones that are not SpliceAI or OpenSpliceAI |

New code that needs a base model should go through the predictor registry behind `agentic-spliceai-base`, which is how a third model is added without changing anything else. [Running a base model](../../../docs/base_layer/01_running_a_base_model.md) describes both routes.

## Further reading

- [Base layer](../../../docs/base_layer/README.md): what a base model is and how a prediction is computed
- [Multimodal evidence](../../../docs/multimodal_feature_engineering/README.md): the evidence the meta layer reads
- [Meta layer](../../../docs/meta_layer/README.md): the four model families and their results
