# Setup

How to install Agentic-SpliceAI, give it the reference data it needs, and check that it runs. For a first prediction once this is done, see the [quick start](QUICKSTART.md).

## What you need

| | |
|---|---|
| **Python** | 3.12 in a dedicated conda environment (the package requires 3.11 or later). `mamba` is preferred; `conda` works |
| **Platform** | macOS on Apple Silicon or Linux. A GPU is optional for prediction and expected for training |
| **Memory** | 16 GB is enough for prediction and for the examples; genome-scale work is written to run in chunks |
| **Disk** | A few GB for the reference genome, annotation and model weights; tens of GB if you build full-genome features |

## Install

```bash
git clone https://github.com/pleiadian53/agentic-spliceai.git
cd agentic-spliceai

mamba env create -f environment.yml     # or: conda env create -f environment.yml
mamba activate agentic-spliceai

pip install -e ".[dev]"
```

The environment file installs both deep-learning frameworks, because the base models use both: SpliceAI runs on TensorFlow and OpenSpliceAI on PyTorch. PyTorch comes from pip, not conda-forge, whose builds are broken on Apple Silicon.

The package also defines optional extras for installs that do not use the environment file: `spliceai`, `openspliceai`, `bio`, `conservation`, `docs`, `test`, and `all`.

## Check the install

```bash
agentic-spliceai --help
agentic-spliceai-predict --help
python -c "import agentic_spliceai, torch; print('ok, torch', torch.__version__)"
```

Once the reference data below is in place, `python scripts/setup/verify_setup.py` checks the whole chain (libraries, commands, genome, annotation, weights) and names anything missing.

If a command is reported as not found after you change `pyproject.toml`, run `pip install -e ".[dev]"` again. Entry points are written at install time and go stale.

## Reference data

Predictions need a reference genome, a gene annotation, and base-model weights. None of these are in the repository. They live under `data/`, which is ignored by git, and the usual arrangement is to keep the large files elsewhere and symlink them in.

**Genome and annotation.** Files sit in `data/<annotation source>/<build>/`. For the default base model, OpenSpliceAI on GRCh38 with the MANE annotation:

```bash
mkdir -p data/mane/GRCh38 && cd data/mane/GRCh38

curl -O https://ftp.ensembl.org/pub/release-112/fasta/homo_sapiens/dna/Homo_sapiens.GRCh38.dna.primary_assembly.fa.gz
curl -O https://ftp.ncbi.nlm.nih.gov/refseq/MANE/MANE_human/release_1.3/MANE.GRCh38.v1.3.refseq_genomic.gtf.gz
gunzip *.gz
```

SpliceAI follows the same layout under `data/ensembl/GRCh37/`, with `Homo_sapiens.GRCh37.dna.primary_assembly.fa` and `Homo_sapiens.GRCh37.87.gtf` from Ensembl release 87.

Always pair a base model with the genome build and annotation it was trained on. SpliceAI was trained on GRCh37 and is evaluated against GRCh37 Ensembl annotation; OpenSpliceAI was trained on GRCh38 with MANE. Mixing them gives misleading scores, not an error.

**Model weights.** Weights are looked up in `data/models/<base model>/`. `agentic-spliceai-base list-predictors` shows the registered base models with the build and annotation each one expects.

| Base model | Expected files | Source |
|---|---|---|
| OpenSpliceAI | `data/models/openspliceai/model_10000nt_rs10.pt` to `rs14.pt` (an ensemble of five) | the [OpenSpliceAI](https://github.com/Kuanhao-Chao/OpenSpliceAI) project |
| SpliceAI | `data/models/spliceai/spliceai1.h5` to `spliceai5.h5` | bundled with the `spliceai` pip package, which the environment installs |
| SpliceBERT-derived classifier | `data/models/splicebert_classifier/model/best_model.pt` and `temperature.pt` | trained with the `foundation_models/` sub-project, which must be installed to run it |

**Derived tables.** Splice-site tables, gene features and per-gene sequences are built from the genome and annotation by the preparation command:

```bash
agentic-spliceai-prepare --genes BRCA1 TP53 --annotation-source mane --output data/prepared/
```

Evidence tracks for the meta layer (conservation, chromatin, RNA-seq junctions, RBP binding) are larger and are handled by the feature pipeline. [Building feature tables](multimodal_feature_engineering/03_building_feature_tables.md) describes what is fetched and where it is kept.

**Meta models.** Trained meta models are not part of the repository. They are produced by the [meta-layer workflow](workflows/meta_layer/README.md), stored under `output/meta_layer/`, and found through the `meta_models:` block of `src/agentic_spliceai/splice_engine/config/settings.yaml`. Everything in the quick start runs without them.

## API keys

Splice-site prediction needs no keys. The agent and report features call hosted language models and do.

```bash
cp .env.example .env
```

| Key | Needed for |
|---|---|
| `OPENAI_API_KEY` | the analysis agents and the Nexus research agent |
| `ANTHROPIC_API_KEY` | optional, to use Claude models |
| `TAVILY_API_KEY` | optional, web search in the research agent |

`.env` is ignored by git. Keep keys out of notebooks and committed files.

## Services

Three local services can be started once the package is installed. All bind to `127.0.0.1` by default.

| Service | Start with | Port |
|---|---|---|
| Bioinformatics Lab UI | `python -m server.bio.app` | 8005 |
| Splice analysis API | `agentic-spliceai-server` | 8004 |
| Nexus research agent | `nexus-server` | 8006 |

## Beyond a laptop

| For | See |
|---|---|
| Training and full-genome runs on a rented GPU | [RunPods setup](getting_started/RUNPODS_SETUP.md), the [`ops/` tools](https://github.com/pleiadian53/agentic-spliceai/blob/main/ops/README.md) and the [GPU pods workflow](workflows/meta_layer/08_gpu_pods.md) |
| PDF research reports with equations | [LaTeX setup](getting_started/LATEX_SETUP.md) |
| Building this documentation site | `pip install -r requirements-docs.txt`, then `mkdocs serve` |

## Troubleshooting

**`import torch` fails on macOS with a library-loading error.** Check whether `DYLD_LIBRARY_PATH` is set in your shell profile. Setting it globally makes PyTorch load mismatched system libraries. Remove it from the profile and open a new shell.

**A command runs with the wrong Python.** Confirm the environment is active (`which python` should point inside `agentic-spliceai`). Mixing a base conda Python with this environment's packages produces confusing import errors.

**A genome or annotation file is not found.** Check that the file is in `data/<annotation source>/<build>/` and that its name matches the download above. The annotation source and build passed on the command line select the directory.

**Out of memory on a whole chromosome.** Use the chunked workflow, which saves progress and can resume: `agentic-spliceai-predict --chromosomes 21 --chunk-size 500`, and add `--resume --output-dir <previous run>` to continue.

**System libraries for genomics tools are missing.** `pysam` and `pybedtools` need htslib and bedtools: `brew install htslib bedtools` on macOS, `sudo apt-get install libhts-dev bedtools` on Debian or Ubuntu.
