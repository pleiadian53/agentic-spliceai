# Stage 5: Training M2-S

**Where this sits:** evidence → **training** → evaluation → reporting

M2-S answers the second question: where are the alternative splice sites, the ones a gene uses in some transcripts but that the canonical annotation leaves out?

It is trained with the same script, the same network and the same evidence as M1-S. Read [Stage 4](04_training_m1s.md) first. This page covers only the two inputs that change.

!!! abstract "What changes from M1-S"
    **Labels:** the Ensembl table instead of the MANE table. `--mode m2` selects it.

    **Base scores:** the directory scored over Ensembl gene regions, passed with `--base-scores-dir`.

    Everything else is the same: script, network, evidence channels, settings.

## Why a different label file makes a different model

A model learns what its labels call a splice site. MANE keeps one transcript per gene, so a site used only by a gene's other transcripts is labelled "neither" in MANE, and M1-S is trained to score it low. Ensembl lists those other transcripts, so the same site is labelled donor or acceptor, and M2-S is trained to find it.

![Three bars: the sites in MANE, the sites in Ensembl that are not in MANE, and the sites only GENCODE lists. The annotations nest, so almost every MANE site is also in Ensembl. M2-S trains on the first two bars together.](../../images/annotation-tiers.svg)

***Figure 1.** Splice sites grouped by the most selective annotation that lists them. The three annotations nest, and a darker bar means more independent curation stands behind the sites. M2-S trains on the first two tiers together and counts every site the same.*

Nothing about the network has to change for this. The [annotation page](../../meta_layer/methods/02_annotation_driven_splice_prediction.md) explains the idea in full.

## The command

```bash
python examples/meta_layer/shared/01_train_sequence_model.py \
    --mode m2 \
    --use-shards \
    --bigwig-cache <track-cache-dir> \
    --base-scores-dir data/ensembl/GRCh38/openspliceai_eval/precomputed \
    --output-dir output/meta_layer/m2s_v4_cleanannot
```

`--mode m2` does two things. It switches the labels to Ensembl, and it records the model as M2-S in `config.pt`.

`--base-scores-dir` has to be given, because the default is the directory scored over MANE gene regions. Ensembl has about twice as many genes, and many of its genes extend further than their MANE counterparts, so the MANE scores do not cover them. [Stage 2](02_base_scoring.md#why-m2-s-needs-a-second-set-of-scores) builds the directory this flag points to.

!!! warning "Check the base-score path twice"
    If `--base-scores-dir` is left off, or points at a directory with files missing, training still runs. Genes without scores are given equal thirds at every position, and the model learns from them as if the base model knew nothing. The first lines of `train.log` print the directory in use.

## What to expect from the validation numbers

`best_metrics.json` will show lower validation numbers for M2-S than for M1-S. That is a property of the labels, not a sign that training went wrong. Ensembl's label set is broader and includes sites that are used rarely or only in some tissues, and these are harder to tell from background than the sites of a gene's main transcript.

As for M1-S, the validation file is for choosing an epoch. M2-S is judged on the alternative sites specifically, against every background position in the held-out genes, and [Stage 6](06_evaluation.md) is where that is measured. The outcome is on the [M2 results page](../../meta_layer/results/m2_alternative.md).

## What the model directory contains

The same files as for M1-S ([Stage 4](04_training_m1s.md#what-the-model-directory-contains)), under `output/meta_layer/m2s_v4_cleanannot/`. The alternative-site evaluation in the next stage writes its results to a sibling directory, `m2s_v4_cleanannot_alt_eval/`.

## Check the result before moving on

- `train.log` names Ensembl as the annotation source and shows the Ensembl base-score directory.
- The gene split in the log lists more genes than the M1-S run did, because Ensembl has more genes.
- `config.pt` records the model as M2-S. `python scripts/check_meta_model_registry.py` confirms this once the model is registered at [Stage 7](07_reporting.md).

**Next: [Stage 6: Evaluation](06_evaluation.md)**
