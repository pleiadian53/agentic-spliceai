# Position-level M4 (current direction)

Predict, for any position in a region and any perturbed regulator, the change in that position's splice-site usage. No candidate list is supplied, so a site that is silent in control cells and switches on after the perturbation can be found rather than only scored.

## Pages

| Page | Status |
|---|---|
| [`architecture.md`](architecture.md) | the design of record. Part 1 builds the label from worked examples and figures: each molecule gets one vote at a site, and the page shows how each splicing pattern looks in the result. Part 2 is the model: the M2-S trunk with an eCLIP channel and FiLM conditioning, the offset and dispersion heads, and the junction-level pair scorer |
| [`scoping.md`](scoping.md) | the earlier scoping of the data and the task; parts superseded by the design note, which its banner names |

## Where the work stands

The label builder is written and validated: `examples/data_preparation/m4/08_build_position_labels.py` turns junction counts into per-site usage with counts retained. Each molecule gets one vote at a site: for if it spliced there, against if it cut the site out or passed through it, and none if its reads say nothing about the site. Labels exist for the validation sample; the run over every knockdown and control sample is next. The model itself is not built.
