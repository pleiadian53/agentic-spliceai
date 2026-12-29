# Stage 4: Training M1-S

**Where this sits:** evidence → **training** → evaluation → reporting

This is where a meta model is trained. M1-S answers the first of the four questions: where are the canonical splice sites? It takes the base model's three scores at each nucleotide, looks at the DNA sequence and the evidence around that nucleotide, and returns three improved scores.

One script trains every sequence-level meta model. This page describes it in full using M1-S as the example. [Stage 5](05_training_m2s.md) and [Stage 10](10_training_m3.md) then cover only what changes for M2-S and M3-S.

!!! abstract "What this stage reads and writes"
    **Reads:** the MANE label table ([Stage 1](01_data_preparation.md)), the base scores ([Stage 2](02_base_scoring.md)), the reference genome, and the evidence files ([Stage 3](03_feature_engineering.md), part A).

    **Writes:** a model directory, `output/meta_layer/m1s_v4_cleanannot/`, holding `best.pt`, `final.pt`, `config.pt`, `best_metrics.json`, `train.log` and a training cache.

## The command

The script is [`examples/meta_layer/shared/01_train_sequence_model.py`](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/shared/01_train_sequence_model.py).

```bash
python examples/meta_layer/shared/01_train_sequence_model.py \
    --mode m1 \
    --use-shards \
    --bigwig-cache <track-cache-dir> \
    --output-dir output/meta_layer/m1s_v4_cleanannot
```

`--mode m1` selects the M1 question and, with it, the MANE labels.

Before a full run, add `--smoke`. It trains a tiny model on three genes for one epoch and finishes in seconds, which is enough to confirm that every input is found and every step runs. A full run needs a GPU; see [Stage 8](08_gpu_pods.md).

## What the script does

It works in three steps: divide the genes, build a cache, train.

### Step 1: divide the genes

Before anything is computed, every gene is assigned to training, validation or test.

![The 24 chromosomes in a row, with chromosomes 1, 3, 5, 7 and 9 highlighted as test. Three cards below describe the training, validation and test sets, and a note explains that close relatives are removed.](../../images/gene-split.svg)

***Figure 1.** How genes are divided into training, validation and test sets. The split is by chromosome, and close relatives of training genes are taken out of the test and validation sets.*

The split is by chromosome, and it is the same split SpliceAI and OpenSpliceAI used, so the meta model is tested on genes the base model was not trained on either. The removal of close relatives is on by default (`--remove-paralogs`). It compares gene sequences, so it adds several minutes at start-up.

### Step 2: build the cache

For each training and validation gene, the script gathers everything the network will need and saves it as one file.

![Four aligned arrays for one gene: the DNA sequence, the base model's three scores per nucleotide, nine evidence channels per nucleotide, and a label per nucleotide. A dashed box marks one training window of 5,001 nucleotides.](../../images/gene-cache-entry.svg)

***Figure 2.** What the training cache holds for one gene: four arrays, each as long as the gene. Training draws windows of 5,001 nucleotides from these files. Half are centred on a splice site and half are placed at random.*

| Array | Shape | Where it comes from |
|---|---|---|
| `sequence` | length of the gene | the reference genome |
| `base_scores` | length × 3 | the score files from Stage 2 |
| `mm_features` | length × 9 | the evidence files from Stage 3, read by `DenseFeatureExtractor` |
| `labels` | length | the label table from Stage 1 |

The files go to `gene_cache/train/` and `gene_cache/val/` inside the model directory, or to the directory given by `--cache-dir`. With `--use-shards`, they are then packed into one file per chromosome (`train_shards/`, `val_shards/`), from which a training window can be read without loading the whole gene. Use it for any genome-wide run.

Building the cache is the slow part, because it reads the evidence for every nucleotide of every gene. It is done once. A later run that points at the same cache skips straight to training.

Two safeguards run here. If reading an evidence source fails for a gene, that gene is skipped and not cached, so a failed read can never be mistaken for a measured zero. And if any of the nine channels is zero across the whole cache, the script stops, because that means a source was not found at all.

### Labels { #labels }

The label array is built from the Stage 1 table by `build_splice_labels()`. Every nucleotide in the gene gets one of three values:

| Value | Meaning |
|---:|---|
| 0 | donor |
| 1 | acceptor |
| 2 | neither |

A nucleotide listed in the table as a donor or an acceptor gets 0 or 1. Every other nucleotide gets 2. No negatives are sampled or chosen: the "neither" class is simply everything else in the gene, which is why it outnumbers the two site classes by thousands to one.

### Step 3: train

Each training example is a window of 5,001 nucleotides cut from one gene. Half the windows are centred on a splice site and half are placed at random, so the network sees plenty of sites without losing sight of how rare they are. The network predicts three scores for every nucleotide in the window and is corrected against the labels.

After each epoch the model is scored on the validation genes, and the best epoch so far is saved as `best.pt`. Training stops early when validation has not improved for `--patience` epochs.

## Choosing the network

| Flag | Default | What it selects |
|---|---|---|
| `--mode {m1,m2,m3}` | `m1` | The question, and with it the labels. |
| `--arch {concat_fusion,xattn_fusion}` | `concat_fusion` | The network. |

`concat_fusion` is the network behind every reported result. It has two small encoders, one that reads the DNA sequence and one that reads the base scores together with the nine evidence channels. Their outputs are combined, and the result is blended with the base model's own scores. [How the meta layer works](../../system_design/meta_layer_architecture.md) walks through it with a worked example. `xattn_fusion` is an experimental variant that combines the two encoders with attention.

The settings a model was built with are saved next to it as `config.pt`. Evaluation and inference rebuild the network from that file, so a model directory is self-describing: nothing has to be remembered or passed again on the command line.

!!! note "Reading the directory name"
    In `m1s_v4_cleanannot`, "v4" and "cleanannot" both describe the training data, not the network. The network is `concat_fusion`. The model's full name, `m1s.concat_fusion.cleanannot`, states question, network and data separately. See the [naming convention](../../meta_layer/methods/naming_convention.md).

## Settings you are most likely to change

| Flag | Default | Notes |
|---|---|---|
| `--epochs` | 50 | An upper limit. Early stopping usually ends the run sooner. |
| `--patience` | 10 | Epochs without improvement before stopping. |
| `--samples-per-epoch` | 50,000 | Windows drawn per epoch. The genome-wide runs use 100,000. |
| `--lr` | 1e-3 | Learning rate. |
| `--hidden-dim` | 32 | Width of the network. Wider settings did not help on this task. |
| `--window-size` | 5,001 | Nucleotides per training window. |
| `--exclude-channels <names>` | none | Leaves the named evidence channels out. A model trained this way must be evaluated with the same exclusion. |
| `--device` | `auto` | `cuda` when a GPU is present, otherwise the CPU. Batch size follows the device. |
| `--checkpoint <path>` | none | Continues from a saved model. |

## What the model directory contains

| File | Contents |
|---|---|
| `best.pt` | The weights from the best validation epoch. This is the model that gets evaluated and promoted. |
| `final.pt` | The weights from the last epoch. |
| `config.pt` | The settings the network was built with. |
| `best_metrics.json` | Validation loss, accuracy and PR-AUC at the best epoch. |
| `train.log` | Everything the run printed, starting with the exact command line. |
| `gene_cache/` | The training cache from step 2, unless `--cache-dir` put it elsewhere. |
| `MANIFEST.yaml` | A provenance record, added when the model is promoted ([Stage 7](07_reporting.md)). |

!!! warning "`best_metrics.json` is for choosing an epoch, not for reporting"
    The numbers in this file are computed on validation windows, half of which were deliberately centred on a splice site, and the PR-AUC it reports averages in the "neither" class, which is nearly perfect for any model. Both choices make the numbers higher than a fair test would give. They are the right tool for comparing one epoch with the next and the wrong tool for saying how good the model is. The number to report comes from [Stage 6](06_evaluation.md), which scores every nucleotide of the held-out test genes.

## Check the result before moving on

- `train.log` shows the gene split near the top. Confirm that the test chromosomes are 1, 3, 5, 7 and 9 and that the training set has genes.
- The same log reports the cache build. No evidence channel should be reported as empty.
- `best.pt`, `config.pt` and `best_metrics.json` exist, and the validation PR-AUC printed for each epoch in `train.log` rises over the first few epochs.

**Next: [Stage 5: Training M2-S](05_training_m2s.md)**
