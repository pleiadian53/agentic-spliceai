# Examples

The scripts in this directory are the project's working scripts: the ones that prepared the data, trained and evaluated the models, and produced the results described in the [documentation](../docs/README.md). They are organised by topic, one folder per layer or line of work.

## How the folders are laid out

- **Scripts are numbered from 01 inside each folder**, in the order you would normally run them. A letter marks a variation of the step before it (`06a` belongs with `06`). Because every folder starts at 01, a script is always named with its folder: `m3/01_evaluate_m3_novel.py`, never "script 01".
- **`ops_*.sh` and `ops_*.py`** run a step on a remote GPU machine. Everything else runs locally unless its docstring says otherwise.
- **Files starting with `_`** are helpers shared by the scripts beside them.
- **`docs/`** inside a topic folder holds working notes and results for that topic. **`configs/`** holds YAML settings.

## What each folder holds

| Folder | What it does | Read alongside |
|---|---|---|
| [base_layer/](base_layer/README.md) | Runs a base model on one gene, a chromosome or the whole genome, scores it against the annotation, and writes the per-nucleotide scores the meta layer reads | [Base layer](../docs/base_layer/README.md) |
| [data_preparation/](data_preparation/README.md) | Extracts gene sequences and annotated splice sites, builds ground truth and annotation tracks. Subfolders: [m3/](data_preparation/m3/README.md) curates labels for novel-site discovery, [m4/](data_preparation/m4/README.md) builds knockdown labels, `variants/` resolves variant notation to genomic coordinates | [Data preparation CLI](../docs/base_layer/06_data_preparation_cli.md) |
| [features/](features/README.md) | Computes the evidence modalities (conservation, histone marks, accessibility, junction reads, RBP binding and the score-derived columns) and builds the per-position feature tables | [Multimodal evidence](../docs/multimodal_feature_engineering/README.md) |
| [meta_layer/](meta_layer/README.md) | Trains and evaluates the meta models. `shared/` holds the trainer and evaluator used by several models; `m1/` to `m4/` hold what is specific to each | [Meta layer](../docs/meta_layer/README.md), [workflow](../docs/workflows/meta_layer/README.md) |
| [variant_analysis/](variant_analysis/README.md) | Scores a variant as reference against alternate, names the splicing consequence, and benchmarks on ClinVar and MutSpliceDB | [Variant analysis](../docs/variant_analysis/README.md) |
| [foundation_models/](foundation_models/README.md) | Extracts embeddings from genomic foundation models and trains splice and exon classifiers on them. Needs the `foundation_models/` sub-project installed | [Foundation models](../docs/foundation_models/README.md) |
| [UI_integration/](UI_integration/README.md) | Connects the meta models to the Bioinformatics Lab UI: caches, use cases, attribution | [Bioinformatics Lab](../docs/bio_lab/README.md) |
| `agentic_layer/` | Language-model analysis of splice-site tables: a dual-API client, a charting pipeline, data loaders | [Agentic layer status](../docs/applications/agentic_validation/README.md) |
| `nexus/` | Checks of the research agent: a full report run, verification, provenance, tool restrictions | the `nexus` command in the [quick start](../docs/QUICKSTART.md) |
| [diagnostics/](diagnostics/README.md) | Checks that a model's predicted positions line up with the annotation's coordinates | [Positions and coordinates](../docs/base_layer/04_positions_and_coordinates.md) |

## Running a script

Activate the environment and run from the repository root. Every script prints its options with `--help`.

```bash
mamba activate agentic-spliceai

# One gene through the default base model
python examples/base_layer/01_phase1_prediction.py --gene BRCA1

# Is a model's output aligned with the annotation?
python examples/diagnostics/check_coordinate_consistency.py --model openspliceai --sample 20

# What building feature tables for two chromosomes with the full evidence profile would do
python examples/features/06_multimodal_genome_workflow.py --config-name full_stack --chromosomes chr21 chr22 --dry-run
```

A first run needs the reference genome, an annotation and the model weights in place; the [setup page](../docs/SETUP.md) lists them. Steps that take hours or a GPU (genome-wide scoring, training, genome-wide evaluation) have an `ops_` runner; [ops/README.md](../ops/README.md) describes how a remote machine is provisioned.

## Importing from `src/`

Scripts call `setup_example_environment()` from [_example_utils.py](_example_utils.py) before importing the package. It finds the repository root from marker files and puts `src/` on the import path, so a script keeps working when it is moved to another folder. [README_PATH_RESOLUTION.md](README_PATH_RESOLUTION.md) explains the mechanism.

## Adding a script

1. Put it in the folder of its topic and give it the next number in that folder.
2. Start it with a docstring that says what it does, what it reads and writes, and one or two real command lines.
3. Take inputs and outputs as arguments. Resolve data paths through the resource registry (`get_model_resources()`), not hardcoded paths, and never hardcode a genome build.
4. Write results to a new folder under `output/<topic>/` and give it a `MANIFEST.yaml` ([output management](../docs/system_design/output_management.md)). Do not write into a folder that holds earlier results.
5. Add a row for the script to the folder's README.

## Related directories

- [docs/](../docs/README.md): the documentation site
- `notebooks/`: worked analyses with figures
- `scripts/`: utilities (data downloads, documentation figures, validation tools)
- `ops/`: provisioning and running jobs on remote GPU machines
