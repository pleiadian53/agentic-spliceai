# Stage 10: Training M3

**Where this sits:** labels for M3 → **training M3** → evaluating M3

Two models are trained for the novel-site question, and they need very different amounts of computing.

| Model | What it does | Script | Where it runs |
|---|---|---|---|
| **M3-S** | reads a whole gene and scores every position, like M1-S and M2-S | `shared/01_train_sequence_model.py --mode m3` | a GPU pod |
| **M3-R** | takes positions the base model already proposes and decides which are real | `m3/03_train_candidate_refiner.py` | a laptop |

M3-S is the main model. M3-R is a second way of posing the same question, and it is quick enough to train that it makes a useful first experiment.

Read [Stage 4](04_training_m1s.md) first for how the training script works. This page covers what M3 changes. The reasons for those changes are on the [M3 method page](../../meta_layer/methods/06_m3_novel_site_formulation.md).

!!! abstract "What this stage reads and writes"
    **Reads:** the M3 tables from [Stage 9](09_m3_label_curation.md), plus the base scores and evidence files from stages 2 and 3.

    **Writes:** `output/meta_layer/m3_v1/` for M3-S and `output/meta_layer/m3r_candidate_refiner/` for M3-R.

## M3-S

### What `--mode m3` changes

The script, the network and the schedule are the same as for M1-S. `--mode m3` changes three things, all of them about the labels.

| Change | What happens | Why |
|---|---|---|
| Seven evidence channels, not nine | the two junction channels are left out | Junction reads are how the positives were found. A model allowed to see them would only learn to read its own answer key. |
| Known sites are skipped | positions in `annotation_mask.parquet` get the label 255, which the loss ignores | A known site looks like a novel one. Calling it "not a site" would teach the model something false. |
| Some positives count for more | positives that long reads confirm are weighted by `--confirmed-weight` (default 2) | They are the positives most certain to be real. |

![Two panels comparing how junction reads are used. For M1-S and M2-S the junction tracks are inputs. For M3-S they are removed from the inputs and used to define the labels.](../../images/meta-layer-junction-role.svg)

***Figure 1.** The same junction reads play opposite roles. For M1-S and M2-S they are an input. For M3-S they define the label, so they are taken out of the inputs: a model that could read them would simply copy its answer. Moving them from input to label is a configuration change, not a new network.*

### The command

```bash
python examples/meta_layer/shared/01_train_sequence_model.py \
    --mode m3 --device cuda \
    --use-shards --epochs 50 --patience 10 --samples-per-epoch 100000 \
    --remove-paralogs --confirmed-weight 2.0 \
    --bigwig-cache <track-cache-dir> \
    --output-dir output/meta_layer/m3_v1
```

`--mode m3` loads `positives_pooled.parquet` and `annotation_mask.parquet` from `data/mane/GRCh38/m3_labels/` and stops with a clear message if either is missing. As with M1-S, the slow part is building the training cache, which is why this is a pod job ([Stage 8](08_gpu_pods.md)). The model directory has the same layout as in [Stage 4](04_training_m1s.md#what-the-model-directory-contains).

### A variant: train on confirmed positives only

Adding `--confirmed-only` trains on the 77,879 positives that long reads confirm and drops the other 76,234. It tests whether the less certain positives were holding the model back. The [results page](../../results/meta_layer/m3_novel.md#4-cleaner-labels-did-not-help) reports what it found. The flag is kept so the experiment can be repeated.

## Optional: teach M3-S from disease sites

### The gap this closes

The disease sites built at [Stage 9](09_m3_label_curation.md#step-2-the-disease-sites-truth-set-d2) are held out of the positives so that they can serve as a truth set. That has a side effect. A held-out disease site on a training chromosome is not a positive and not in the mask, so it falls into the "neither" class, and the model is trained to say a real cryptic site is not one.

`--disease-anchors` offers two ways to close the gap. The default, `off`, leaves training exactly as described above.

| Flag | Default | What it does |
|---|---|---|
| `--disease-anchors {off,mask,positivize}` | `off` | `mask` adds the disease sites to the positions the loss skips, so nothing false is taught. `positivize` goes further and makes some of them positives. |
| `--anchor-positivize-sources <list>` | `sf3b1_cryptic,encode_kd_cryptic` | Which catalogs become positives under `positivize`. The rest are masked. |
| `--anchor-budget-frac <0 to 1>` | not set | The share of the total weight on positives that the disease sites should carry. |
| `--anchor-weight <number>` | 5.0 | A fixed weight per disease site. Ignored when `--anchor-budget-frac` is set. |

```bash
python examples/meta_layer/shared/01_train_sequence_model.py \
    --mode m3 --device cuda \
    --use-shards --epochs 50 --patience 10 --samples-per-epoch 100000 \
    --remove-paralogs --bigwig-cache <track-cache-dir> \
    --disease-anchors positivize --anchor-budget-frac 0.05 \
    --output-dir output/meta_layer/m3s_anchorpos
```

The pod runner `m3/ops_train_m3_pod.sh` uses these settings.

### Set a share, not a multiplier

There are 560 disease sites to add and more than 150,000 ordinary positives. If each disease site simply counted the same as any other positive, the 560 would be too few to change anything. So they need extra weight, and the question is how much.

A fixed multiplier is the obvious answer and a poor one, because what it means depends on how many positives there are. With today's tables, a weight of 5 per site gives the disease sites about 1.2% of the total weight on positives. Double the number of ordinary positives and the same "5" means 0.6%.

`--anchor-budget-frac` asks the question directly: what share of the positive signal should curated disease biology get? The script then works out the weight per site that delivers it.

| Share requested | Weight per site it works out to |
|---:|---:|
| about 1.2% (what a fixed weight of 5 gives) | 5 |
| 5% | about 22 |
| 10% | about 46 |

The share is a choice about priorities, so it is set by hand and stated openly. It is not something to tune against the test, since tuning it that way would simply hand the disease sites as much weight as the test rewards.

### Why this does not spoil the test

Two things keep the D2 truth set usable after disease sites have been used in training.

- **Chromosomes.** Training only ever builds the cache for genes on training chromosomes. A disease site on chromosome 1, 3, 5, 7 or 9 is never seen, whatever its label. The sites used in training and the sites used for scoring are on different chromosomes.
- **TDP-43 stays masked.** The default list of catalogs to turn into positives leaves TDP-43 out. The cryptic sites in STMN2 and UNC13A, which matter for ALS, are therefore never learned from, and remain a test of whether what the model learns from one disease mechanism carries over to another.

## M3-R

M3-R poses the question differently. The base model proposes candidates, and a gradient-boosted tree model decides, for each candidate, whether it is a real cryptic site or a false alarm. It runs on a laptop because the feature tables from Stage 3 already hold everything it needs for each candidate.

```bash
# 1. the candidate table (Stage 9, step 5)
python examples/data_preparation/m3/11_build_candidate_labels.py --confirmed-only --neg-ratio 3

# 2. train, then report which evidence the model used
python examples/meta_layer/m3/03_train_candidate_refiner.py

# or: only the quick check of whether the evidence separates real from not real
python examples/meta_layer/m3/03_train_candidate_refiner.py --diagnostic-only
```

The script holds out the same chromosomes as every other model (1, 3, 5, 7 and 9). It leaves the junction columns and the base model's raw probabilities out of the inputs, for the same reason M3-S drops its junction channels. Along with the score on held-out candidates, it reports how much each kind of evidence contributed and what happens when each kind is removed. It writes `m3r_xgb.ubj`, `features.json` and `metrics.json` to `output/meta_layer/m3r_candidate_refiner/`.

!!! warning "A good score here is not yet a result"
    `metrics.json` reports how well M3-R separates real candidates from false ones in a table built with a fixed ratio of the two. That is a different task from ranking the positions inside one gene, which is what a user of the model needs. Only [Stage 11](11_m3_evaluation.md) measures the second, and the two can disagree.

## Which one to run

| If you want | Run |
|---|---|
| The main novel-site model | M3-S, the first command on this page (pod) |
| M3-S with curated disease sites added | M3-S with `--disease-anchors positivize --anchor-budget-frac 0.05` (pod) |
| A quick, local test of whether evidence separates real cryptic sites from false alarms | M3-R with `--diagnostic-only` (laptop) |
| To repeat the confirmed-positives experiment | M3-S with `--confirmed-only` (pod) |

## Check the result before moving on

- For M3-S, `train.log` reports how many training and validation genes contain at least one novel positive. If that number is zero, the label tables were not found or do not match the chromosome names.
- With `--disease-anchors positivize`, the log prints one line giving the number of sites turned into positives, the weight per site and the share it corresponds to. Check that the share is the one you asked for.
- For M3-R, `metrics.json` exists and lists the test chromosomes as 1, 3, 5, 7 and 9.

**Next: [Stage 11: Evaluating M3](11_m3_evaluation.md)**
