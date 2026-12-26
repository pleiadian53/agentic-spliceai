# M4: splicing under a change in regulatory state

M1, M2 and M3 describe splicing as it stands. M4 describes how it moves: when a splicing regulator is lost, a drug is applied, or the cell is put under stress, which splice sites change their usage, where, and by how much.

M4 is one model that takes the cause of the change as an **input**. It is not a family of models, one per disease. The first cause it is being built for is the knockdown of a splicing regulator, because that is where paired measurements exist.

## Where to start

| If you want | Read |
|---|---|
| the reasoning behind M4, and the experiment that motivated it | [One conditional model](conditional_design.md) |
| what "usage of a splice site" means and how it is measured | [Part 1: how much is a splice site used?](position_level/01_usage_labels.md) |
| what the model predicts and how it is trained | [Part 2: the model](position_level/02_model_architecture.md) |
| how the same model would cover drugs or stress | [Supplement 2a: conditioning on any intervention](position_level/02a_general_conditioning.md) |
| where the data come from and whether they can be trusted | [Supplement 1a: the knockdown data behind the labels](position_level/01a_knockdown_data.md) |

The numbered pages are written to be read in order by someone new to the topic, with the lettered supplements as side reading. Each carries one worked example through, with figures.

![The model at a glance: inputs, encoders, a shared trunk adjusted by the regulator, and four outputs](position_level/figures/model-overview.svg)

## Where the work stands

| Piece | Status |
|---|---|
| Knockdown data: junction read counts for every knockdown and control sample | done |
| The label: per-site usage with read counts kept | the builder is implemented and passes its checks; labels exist for the validation sample, and the run over every sample is next |
| The model | designed, not yet built |

## Two levels, and which one is current

The same biology can be asked at two grains, and the grain decides what a model can answer.

| | [Position level](position_level/) | [Event level](event_level/) |
|---|---|---|
| Given | a stretch of the genome, plus what changed | a pre-defined alternative-splicing event, plus what changed |
| Predicts | the change in usage at every position | the change in usage of that one event |
| Answers "how much" | yes | yes |
| Answers "which sites, and where" | yes | no: the competing sites must already be known |
| Status | **current direction** | parked, kept as a measured baseline |

An event table lists the alternative sites somebody already found and tested, so a model trained on it can only grade candidates that were handed to it. The question worth answering comes before that: which splice sites change at all, including sites that no annotation and no event table contains. Only the position level can be asked that, so M4 is the position-level model.

The event-level work is kept as background and does not characterize M4. Its figures describe a different task. What carries forward from it is practical: the knockdown data, a way of splitting data that keeps shared control samples from leaking between training and test, and the observation that a site near full usage can only fall while a silent one can only rise. The position-level model builds that last point into what it predicts.

## Names

The kind of change is a letter after M4: **M4K** for a regulator knockdown, **M4V** for a genetic variant, **M4D** for a drug. A suffix says how the model reads its input: `-S` for a model that reads sequence position by position, `-P` for a tabular one. The position-level knockdown model is **M4K-S**.

## Pages

**Framing**

- [`conditional_design.md`](conditional_design.md): why the cause of the change is an input and not part of the model, what makes that learnable (measurements of both states), and the TDP-43 test that showed what was missing.

**Position level (current)**

- [`position_level/01_usage_labels.md`](position_level/01_usage_labels.md): part 1, the label. Each molecule gets one vote at a site, and each splicing pattern leaves a recognisable mark on per-site usage.
- [`position_level/02_model_architecture.md`](position_level/02_model_architecture.md): part 2, the model design. A shift in log-odds added to measured control usage, the regulator entering as a binding track and as an adjustment to the trunk, a loss on read counts, and a junction output for partner choice.
- [`position_level/02a_general_conditioning.md`](position_level/02a_general_conditioning.md): supplement to part 2. The general question for any intervention, and what covering drugs or stress would take.
- [`position_level/01a_knockdown_data.md`](position_level/01a_knockdown_data.md): supplement to part 1. The knockdown experiments the labels rest on, how junction reads are counted, and the checks made on the counts.

**Event level (parked baseline)**

- [`event_level/README.md`](event_level/README.md): what that line of work established and what it left open, with the pages it indexes.

## Data and scripts

- Data preparation and labels: [`examples/data_preparation/m4/`](../../../data_preparation/m4/README.md). For the position level: `05` counts junction reads, `06` is label quality control, `07` checks the provenance of the counts, and `08` builds the position labels. For the event level: `01` events, `03` site features, `04` regulator binding.
- Event-level benchmark: `examples/meta_layer/m4/01_m4_fewshot_benchmark.py`, with shared helpers in `m4/_m4_common.py` and the pod driver `m4/ops_m4_pod.sh`.
- The TDP-43 test described in the framing page: `examples/UI_integration/` (`03` hidden-site detection, `04` the TDP-43 deletion test, `05` attribution, `06` synthesis).

## Related

- [`../shared/meta_model_variants_m1_m4.md`](../shared/meta_model_variants_m1_m4.md): the four models side by side.
- [`../m3/m3_prerequisites.md`](../m3/m3_prerequisites.md) and [`../m2/ood_generalization.md`](../m2/ood_generalization.md).
