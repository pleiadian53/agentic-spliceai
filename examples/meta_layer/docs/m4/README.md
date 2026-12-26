# M4: perturbation-induced splicing

M4 is the conditional arm of the meta layer: predict the splicing change caused by perturbing a *trans*-acting regulator, with the perturbation as an **input** rather than as a new model. M1 (canonical), M2 (alternative) and M3 (novel) describe splicing as it stands; M4 describes how it moves.

The perturbation type is a letter after M4, following `<variant>.<arch>.<corpus>`: **M4K** for a regulator knockdown, **M4V** for a genetic variant, **M4D** for a drug. A `-S` suffix is the sequence model, `-P` the tabular one. The per-nucleotide knockdown model is **M4K-S**.

## Two levels, and which one is current

The same biology can be asked at two grains, and the grain decides what the model can answer.

| | [Event level](event_level/) | [Position level](position_level/) |
|---|---|---|
| Given | a pre-defined alternative-splicing event plus the regulator | a genomic region plus the regulator |
| Predicts | the change in usage of that one event | the change in usage at every nucleotide |
| Answers "how much" | yes | yes |
| Answers "which sites, and where" | no: the competing sites must already be known | yes |
| Status | **parked**, kept as a measured baseline | **current direction** |

The event level is parked because of the row this table makes plain. An event table lists the alternative sites somebody already found and tested, so a model trained on it can only grade candidates that were handed to it. The question worth answering is the one before that: when this regulator is lost, which splice sites change, including sites no annotation and no event table contains. Only the position level can be asked that.

The event-level work is kept as background, and it does not characterize M4. Its figures describe a different task, grading candidates that were already known. What carries forward is practical: the knockdown corpus, a split design that keeps shared control samples from leaking between folds, and the observation that a site near full usage can only fall and a silent one can only rise. The position-level model builds that constraint into what it predicts.

## Position level (current)

- [`position_level/01_usage_labels.md`](position_level/01_usage_labels.md): part 1, the label. It builds "how much is a splice site used" from one worked example with figures: each molecule gets one vote at a site, and each splicing pattern leaves a recognisable mark on per-site usage.
- [`position_level/02_model_architecture.md`](position_level/02_model_architecture.md): part 2, the model design. A shift in log-odds added to measured control usage, the regulator entering as a binding track and as an adjustment to the trunk, a loss on read counts, and a junction output for partner choice. Its supplement, [`position_level/02a_general_conditioning.md`](position_level/02a_general_conditioning.md), states the general question for any intervention (drug treatment, stress) and what covering those would take.
- [`position_level/scoping.md`](position_level/scoping.md): the earlier scoping of the data and the task. Parts of it are superseded by the design note; see its banner.

## Event level (parked baseline)

See [`event_level/README.md`](event_level/README.md) for what the track established and what it left open, then the pages it indexes.

## Framing, independent of level

- [`conditional_design.md`](conditional_design.md): why one conditional model with the perturbation as input, rather than one model per disease; what actually makes it work (perturbation-paired labels, not architecture); and the TDP-43/ALS case used to validate the mechanism.

## Data and scripts

- Labels and features: [`examples/data_preparation/m4/`](../../../data_preparation/m4/README.md). Position level: `05` junction counts, `06` label QC, `07` count provenance, `08` the position label builder. Event level: `01` events, `03` site features, `04` regulator binding.
- Event-level benchmark: `examples/meta_layer/m4/01_m4_fewshot_benchmark.py` (shared helpers `m4/_m4_common.py`, pod driver `m4/ops_m4_pod.sh`).

## Related

- [`../shared/meta_model_variants_m1_m4.md`](../shared/meta_model_variants_m1_m4.md): the M1 to M4 variant overview.
- [`../m3/m3_prerequisites.md`](../m3/m3_prerequisites.md), [`../m2/ood_generalization.md`](../m2/ood_generalization.md).
- Demo and experiment scripts: `examples/UI_integration/` (03 cryptic detection, 04 TDP-43 ablation counterfactual, 05 integrated gradients, 06 demo synthesis).
