# Stage 7: Reporting and promotion

**Where this sits:** evaluation → **reporting and promotion**, the last stage of the main path

Evaluation leaves a few result files in a directory. That is not yet something another person can rely on. This stage turns the files into four durable things: numbers that have been cross-checked, a write-up, a record of how the model was made, and a registry entry that lets the rest of the system load the model by name.

!!! abstract "What this stage reads and writes"
    **Reads:** the result files from [Stage 6](06_evaluation.md) and the model directory from [Stage 4](04_training_m1s.md) or [Stage 5](05_training_m2s.md).

    **Writes:** a results page, a `MANIFEST.yaml` in the model directory, an updated `output/REGISTRY.md`, and an entry in the `meta_models:` block of the project settings.

The steps below are in the order to do them. Promotion comes last, because it is the step other code depends on.

## Step 1: know which file holds which number

| File | Written by | What it holds |
|---|---|---|
| `best_metrics.json` | training (Stage 4) | validation numbers at the best epoch, for choosing an epoch only |
| `eval_results.json` | `shared/02_evaluate_sequence_model.py` | the meta model against the base model on held-out genes |
| `m2a_eval_results.json` | `m2/01_evaluate_alternative_sites.py` | M2-S on all Ensembl sites and on the alternative sites |
| `tissue_stratified.json` | `m2/02_evaluate_tissue_stratified.py` | alternative sites found, per tissue |
| `eval_ablation_*.json` | `shared/02_evaluate_sequence_model.py --zero-channels …` | the same evaluation with some evidence removed |

These files are the source. Every number in a write-up should be traceable to one of them.

## Step 2: cross-check before quoting anything

[`examples/meta_layer/m2/03_verify_evaluation_stats.py`](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/m2/03_verify_evaluation_stats.py) recomputes the facts a write-up leans on and prints them next to the numbers in the result files.

```bash
python examples/meta_layer/m2/03_verify_evaluation_stats.py --section all
```

| `--section` | What it prints |
|---|---|
| `data` | genes and sites in each annotation, and how many sites are in Ensembl or GENCODE but not in MANE |
| `metrics` | the scores, read straight from the result files |
| `comparison` | the models side by side |
| `all` | all three |

It writes nothing. Its job is to stop a table in a write-up from drifting away from the files it was copied from. Run it again whenever a result file is regenerated.

## Step 3: write the results up

A results page should let a reader who has never seen the model understand what was measured. The pages under [results/meta_layer/](../../results/meta_layer/README.md) follow one pattern, and a new model's page should too:

1. Say what the model predicts, in a sentence or two, before showing any number.
2. Say what it was scored on: which genes, how many positions, what counts as a positive.
3. Give the comparison with the base model in terms a reader can picture, such as how many sites each one finds, with each model at its own best threshold. Then give PR-AUC and top-k.
4. Name the result file each number came from.

[Stage 6](06_evaluation.md) explains why those are the right measures for a task where true sites are one position in several thousand. Working notes and intermediate analyses belong with the scripts, under [`examples/meta_layer/docs/`](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/).

## Step 4: record how the model was made

Each model directory carries a `MANIFEST.yaml`. A directory with a manifest is a tracked artifact; one without is scratch.

```yaml
status: active                # active | baseline | experimental | archived | placeholder
produced_by:
  - examples/meta_layer/shared/01_train_sequence_model.py --mode m1
superseded_by: null
notes: >
  M1-S on the strand-corrected MANE labels. Held-out results in eval_results.json.
tags:
  - arch:concat_fusion
  - corpus:cleanannot
referenced_by:
  - settings.yaml meta_models."m1s.concat_fusion.cleanannot"
```

The registry tool writes a starter manifest and rebuilds the index of everything under `output/`:

```bash
# starter manifest for a new model directory
python -m agentic_spliceai.registry add output/meta_layer/my_new_run \
    --status experimental \
    --produced-by "examples/meta_layer/shared/01_train_sequence_model.py --mode m1" \
    --tag arch:concat_fusion --tag corpus:cleanannot

# rebuild output/REGISTRY.md, then check every manifest
python -m agentic_spliceai.registry build
python -m agentic_spliceai.registry validate
```

A model that has been replaced is not deleted. Its manifest is marked `archived` and names its replacement in `superseded_by`, so an old comparison can still be reproduced. [Output and artifact management](../../system_design/output_management.md) has the full convention.

## Step 5: promote the model

A trained model in `output/meta_layer/` is only a directory until the settings file points at it. The `meta_models:` block in [`settings.yaml`](https://github.com/pleiadian53/agentic-spliceai/blob/main/src/agentic_spliceai/splice_engine/config/settings.yaml) is that pointer.

```yaml
meta_models:
  m1s.concat_fusion.cleanannot:      # <question>.<network>.<training data>
    name: "M1-S (canonical)"
    variant: "M1-S"
    arch: "concat_fusion"
    corpus: "cleanannot"
    dir: "output/meta_layer/m1s_v4_cleanannot"
    base_model: "openspliceai"
  m2s.concat_fusion.cleanannot:
    name: "M2-S (alternative)"
    variant: "M2-S"
    arch: "concat_fusion"
    corpus: "cleanannot"
    dir: "output/meta_layer/m2s_v4_cleanannot"
    base_model: "openspliceai"
```

Three points about this block:

- **The key is the model's name.** It states the question, the network and the training data. Code asks for a model by this key.
- **`dir` is only a location.** Directories keep whatever name they were created with, so replacing M1-S with a better one means changing this one line.
- **`base_model` records the pairing.** A meta model was trained on one base model's scores and must be run with the same one.

The `arch` and `corpus` fields are labels for people. The settings the network was actually built with are in the model's own `config.pt`, and a check compares the two:

```bash
python scripts/check_meta_model_registry.py
```

It fails if a registry entry disagrees with what is stored in the model directory.

Code finds a promoted model through two functions in `model_resources.py`: `list_available_meta_models()` and `get_meta_model_config()`. The inference path and the Lab UI both go through them. Older names such as `m1s_v4_cleanannot` still resolve to the current keys, so existing scripts and saved links keep working.

## See the result in the Lab UI

Once a model is promoted, the Lab UI shows its evaluation without any extra step.

```bash
conda run -n agentic-spliceai python -m server.bio.app   # then open http://localhost:8005/metrics
```

The "Meta-Layer vs Base" section lists the promoted models. Choosing one shows the meta model beside the base model: sites found and missed, PR-AUC per site type, and top-k. For M2-S the headline is the alternative sites. If the model's evaluation directory holds a `tissue_stratified.json`, a per-tissue panel is added.

## Check the result

- `python -m agentic_spliceai.registry validate` passes.
- `python scripts/check_meta_model_registry.py` passes.
- The model appears on the `/metrics` page, with the numbers you wrote up.

## Where to go next

- To run the pipeline genome-wide on a GPU: [Stage 8](08_gpu_pods.md).
- To build the novel-site model: [Stage 9](09_m3_label_curation.md).
- To test which evidence a model relies on: the [ablation workflow](../ablation/README.md).
