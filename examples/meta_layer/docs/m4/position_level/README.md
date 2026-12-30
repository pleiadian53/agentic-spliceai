# Position-level M4 (current direction)

M4 is the family of models that predict how splicing changes when a cell is disturbed. The disturbance can come from the loss of a splicing regulator, a genetic variant, a drug, or a stress on the cell. There is one member for each kind of cause, and one design shared by all of them. These pages follow the first member, **M4K-S**, which covers the knockdown of a regulator.

M4K-S predicts, for any position in a region and any regulator that has been knocked down, the change in that position's splice-site usage. No candidate list is supplied, so a site that is silent in control cells and switches on after the knockdown can be found rather than only scored.

## Pages

| Page | Status |
|---|---|
| [`01_usage_labels.md`](01_usage_labels.md) | part 1, the label, implemented and checked. Built from one worked example with figures: each molecule gets one vote at a site |
| [`01a_knockdown_data.md`](01a_knockdown_data.md) | supplement to part 1. The knockdown experiments the labels rest on, how junction reads are counted, and four checks on the counts, two of which shaped the design |
| [`02_model_architecture.md`](02_model_architecture.md) | part 2, the model, a design not yet built. A shift in log-odds on measured control usage, the regulator as a binding track and as an adjustment to the trunk, a loss on read counts, and a junction output |
| [`02a_general_conditioning.md`](02a_general_conditioning.md) | supplement to part 2. The general question (any intervention, any reference condition, any cell context), how the knockdown model is a special case of it, and what covering drugs or stress would take |

Pages are numbered in reading order. A supplement to a page takes its number and a letter, as `02a` does for part 2.

## Where the work stands

The label builder is written and validated: `examples/data_preparation/m4/08_build_position_labels.py` turns junction counts into per-site usage with counts retained. Each molecule gets one vote at a site: for if it spliced there, against if it cut the site out or passed through it, and none if its reads say nothing about the site. The labels are built for all 516 knockdown and control samples. The model itself is not built.
