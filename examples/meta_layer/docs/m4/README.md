# M4: splicing under a change in regulatory state

M1, M2 and M3 describe splicing as it stands. M4 describes how it moves: when a splicing regulator is lost, a genetic variant is present, a drug is applied, or the cell is put under stress, which splice sites change their usage, where, and by how much.

M4 is a family of models that take the cause of the change as an **input**. Many different things can change splicing, so there is one member for each kind of cause:

| Member | The kind of cause | What the model is told | State |
|---|---|---|---|
| **M4K** | a splicing regulator, usually an RNA-binding protein, is knocked down | which regulator was lost | **being built first**, as **M4K-S** |
| **M4V** | a genetic variant is present | which bases changed | named; waits for measured per-position labels |
| **M4D** | a drug is applied | which compound, at what dose | named; not started |
| others | stress, a disease state, a change of cell type | depends on the cause | the design leaves room for them |

The members share one design and predict the same quantity, the change in usage at each position. They differ in the experiments they learn from and in how the cause is described. Knockdowns come first because that is where splicing has been measured at scale both with and without the cause.

The family is divided by *kind* of cause, not by disease or by gene. Losing TDP-43 and losing PTBP1 are two inputs to the same M4K model, not two models.

## Where to start

| If you want | Read |
|---|---|
| the reasoning behind M4, and the experiment that motivated it | [Why the cause is an input](conditional_design.md) |
| what "usage of a splice site" means and how it is measured | [Part 1: how much is a splice site used?](position_level/01_usage_labels.md) |
| what the model predicts and how it is trained | [Part 2: the model](position_level/02_model_architecture.md) |
| how the same design would extend to drugs or stress | [Supplement 2a: conditioning on any intervention](position_level/02a_general_conditioning.md) |
| where the data come from and whether they can be trusted | [Supplement 1a: the knockdown data behind the labels](position_level/01a_knockdown_data.md) |

The numbered pages are written to be read in order by someone new to the topic, with the lettered supplements as side reading. Each carries one worked example through, with figures.

![The model at a glance: inputs, encoders, a shared trunk adjusted by the regulator, and four outputs](position_level/figures/model-overview.svg)

## Where the work stands

| Piece | Status |
|---|---|
| Knockdown data: junction read counts for every knockdown and control sample | done |
| The label: per-site usage with read counts kept | done: built for all 516 samples, with the builder's checks passing |
| The first model, M4K-S | designed, not yet built |

## Two levels, and which one is current

The same biology can be asked at two grains, and the grain decides what a model can answer.

| | [Position level](position_level/) | [Event level](event_level/) |
|---|---|---|
| Given | a stretch of the genome, plus what changed | a pre-defined alternative-splicing event, plus what changed |
| Predicts | the change in usage at every position | the change in usage of that one event |
| Answers "how much" | yes | yes |
| Answers "which sites, and where" | yes | no: the competing sites must already be known |
| Status | **current direction** | parked, kept as a measured baseline |

An event table lists the alternative sites somebody already found and tested, so a model trained on it can only grade candidates that were handed to it. The question worth answering comes before that: which splice sites change at all, including sites that no annotation and no event table contains. Only the position level can be asked that, so M4 is built at the position level.

The event-level work is kept as background and does not characterize M4. Its figures describe a different task. What carries forward from it is practical: the knockdown data, a way of splitting data that keeps shared control samples from leaking between training and test, and the observation that a site near full usage can only fall while a silent one can only rise. The position-level model builds that last point into what it predicts.

## Names

The letter after M4 is the kind of cause, as in the table at the top of this page. A suffix says how the model reads its input: `-S` for a model that reads sequence position by position, `-P` for a tabular one. The position-level knockdown model is therefore **M4K-S**, and its counterparts for variants and drugs would be **M4V-S** and **M4D-S**.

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
