# Event-level M4 (parked)

> **Parked.** This track predicts the change in usage of an alternative-splicing event that was defined and tested in advance, so it can grade candidates but cannot say which sites respond or where they are. That question moved to the [position level](../position_level/), which is the current direction. The pages here are kept because the corpus, the split design and the benchmark result they produced still hold and still constrain the position-level model.

## What the track established

**The corpus.** 1,585,467 event by regulator rows over 185 HepG2 shRNA knockdowns, with full event geometry including the partner site, and the knockdowns' shared control samples grouped into control batches.

**That the shared controls are a leak.** Knockdowns share control samples, so splitting batch-mates across folds puts the same control noise on both sides of a split. Every comparison across regulators has to keep a batch whole.

**That the bounds of usage carry most of the signal.** A rule with no learning, predicting that events near full usage fall and events near zero rise, reached direction accuracy 0.624 on new regulators and new genes, above every learned method: 0.52 pooled and 0.565 for TabPFN with 256 examples. On genes already profiled by other knockdowns, the event's own response history reached 0.669.

That last result is why the position-level target is a log-odds offset on the control usage rather than a raw change: the bound is put into the model instead of being left for it to find.

## Pages

| Page | Topic |
|---|---|
| [1. Training data](01_training_data.md) | one example, the label, the 229 features, and the columns that must never enter the input |
| [2. Model architecture](02_model_architecture.md) | the methods implemented, the conditional target design, and predicting perturbed usage through a log-odds offset |
| [3. Training and evaluation](03_training_and_evaluation.md) | gene splits, control-batch-grouped regulator folds, settings S2 and S3, the few-shot protocol, metrics, results |
| [4. TabPFN and in-context learning](04_tabpfn_in_context_learning.md) | how a tabular foundation model works and how this benchmark uses it |
| [5. Feature reference](05_feature_reference.md) | every one of the 229 input columns: calculation, units, site role, source, missing values, and its value in a real row |
| [Evaluation settings](evaluation_settings.md) | reference definition of S0 to S3 and k, the implementation contract, and the modeling assumptions |
| [Benchmark v1](fewshot_benchmark.md) | the held-out-regulator results in full |

## Known caveats, if the track is ever unparked

- **Three regulators must be dropped.** The published tables for DAZAP1, SRSF5 and U2AF2 pooled a second, archived experiment, so each sits in a control batch that shares reads with several others. Keeping them chains five batches into one group of 41 regulators. Every macro average on these pages was computed over 185 regulators and would be over 182 after the exclusion. U2AF2 appears as a headline example in several places and would leave with it.
- **The control batches are partly inferred.** Of the 27 batches, 22 correspond one to one with a real control experiment and 5 are artifacts of the pooling above.
- **The bound rule is not in the benchmark script.** Its figure is reproducible from the event table, but no committed method computes it, so it cannot be rerun alongside the others.
