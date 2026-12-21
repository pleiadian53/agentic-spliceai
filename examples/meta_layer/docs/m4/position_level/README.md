# Position-level M4 (current direction)

Predict, for any position in a region and any perturbed regulator, the change in that position's splice-site usage. No candidate list is supplied, so a site that is silent in control cells and switches on after the perturbation can be found rather than only scored.

## Pages

| Page | Status |
|---|---|
| [`architecture.md`](architecture.md) | the design of record: the label under the transcript-compatibility rule, the usage signature of each splicing mode, the M2-S trunk with an eCLIP channel and FiLM conditioning, the offset and dispersion heads, and the junction-level pair scorer |
| [`scoping.md`](scoping.md) | the earlier scoping of the data and the task; parts superseded by the design note, which its banner names |

## Where the work stands

The labels are built and validated: `examples/data_preparation/m4/08_build_position_labels.py` turns junction counts into per-site usage with counts retained, under the transcript-compatibility denominator. A read counts against a site only when no single molecule could carry both. The model itself is not built.
