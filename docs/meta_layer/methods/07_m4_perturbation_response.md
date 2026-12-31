# M4K-S: predicting how splicing changes when a regulator is lost

M1, M2 and M3 describe splicing as it stands: is this position a splice site? M4 asks how it moves. When a splicing regulator is removed, which splice sites are used more, which less, and by how much?

This page describes the member of the M4 family whose method is furthest along: **M4K-S**, the model for regulator knockdowns that predicts at every position. Its labels are built and checked, and its model is designed. The page sets out the method and what to expect from it.

!!! info "Knockdowns are the first case, not the scope"
    The loss of an RNA-binding protein is one of many things that change splicing. A genetic variant, a drug, a stress on the cell or a disease state can each do so. M4 is meant to cover them through further variants of the same design, among them **M4V** for variants and **M4D** for drugs, with others to follow as suitable data become available. This page starts with M4K because knockdowns are where both the perturbed and the reference state have been measured at scale. Section 1 explains what the variants share.

To follow it you need the basic idea of a neural network and of a probability. A **donor** is the position where an intron starts and an **acceptor** is where it ends. Everything else is introduced where it is first used.

The research notes this is drawn from live with the code and go into more depth, with a figure at every step; they are linked in [section 9](#9-the-full-account).

*Related: [what each model asks](00_model_variants_m1_m4.md) · [how the meta layer works](../../system_design/meta_layer_architecture.md) · [design discussions](../discussion/README.md)*

!!! info "Current status, as of December 2026"
    | | |
    |---|---|
    | Data | one public knockdown collection, in one cell line: 232 knockdowns and 26 control experiments, two replicates each, **516 samples** |
    | Labels | built for every one of those samples, with the builder's checks passing |
    | Model | designed; training is the next step |

    This box is the one place in the documentation that carries these counts. The dataset is expected to grow, with more cell lines and further knockdown studies, and the box will be updated when it does or when a model is trained.

---

## 1. How M4 differs from the other three

| | M1-S, M2-S, M3-S | M4 |
|---|---|---|
| The question | is this position a splice site? | how does its use change under a stated cause? |
| The cause | none; one fixed cellular state | **an input** to the model |
| Labels come from | an annotation, or reads in normal tissue | experiments that measure treated and control cells |
| Output | three scores per nucleotide | a change in usage per nucleotide |

**The cause is an input.** M4 is one design that is told what changed. A letter records the kind of cause a trained instance covers: **M4K** for the knockdown of a regulator, **M4V** for a genetic variant, **M4D** for a drug. The suffix `-S` means the model reads sequence position by position. Knockdowns come first because that is where both states, treated and control, have been measured at scale; M4V and M4D are named and not started.

**It predicts everywhere, with no list of candidates.** A site that is silent in normal cells and switches on after the knockdown is in no annotation and no table of known events. Only a model that scores every position can find it. An earlier line of work that scored pre-defined events is kept as background for that reason; it answers a different question.

## 2. The label: how much is a splice site used?

Before a model can predict a change in usage, "usage" needs an exact meaning. This part is finished.

**Usage** is the fraction of RNA molecules that splice at a site: 1.00 if every molecule does, 0.05 if one in twenty does.

Take three exons in a row where the middle one is sometimes left out. Of 200 molecules, 140 keep it and 60 skip it.

![Three exons, the middle one optional. The inclusion path, used by 140 molecules, splices at all four sites. The skipping path, used by 60, joins the first exon directly to the third](https://raw.githubusercontent.com/pleiadian53/agentic-spliceai/main/examples/meta_layer/docs/m4/position_level/figures/cassette-two-paths.svg)

| Site | Used by | Usage |
|---|---|---:|
| D1, donor at the end of exon 1 | all 200 | 1.00 |
| A2, acceptor at the start of exon 2 | the 140 that include it | 0.70 |
| D2, donor at the end of exon 2 | the 140 that include it | 0.70 |
| A3, acceptor at the start of exon 3 | all 200 | 1.00 |

The difficulty is the denominator. Sequencing does not show whole molecules; it shows short reads, and each read speaks about only some sites. A plausible-sounding rule, comparing a site with others that share its partner, gives D1 a usage of 0.59 when the truth is 1.00.

The rule that works is to take one site and ask what each molecule did *there*:

| What the molecule did at the site | Vote |
|---|---|
| spliced there | one vote **for** |
| cut the site out, or ran straight through it | one vote **against** |
| its reads say nothing about the site | **no vote** |

Usage is votes for, divided by votes cast. The label keeps both counts, not just the ratio, so that a site seen in 500 molecules can be trusted more than one seen in 5.

**Where the data come from.** Public experiments in which one splicing regulator at a time was knocked down, each sequenced alongside matched control cells. The first dataset is one such collection in one cell line; its size is in the status box at the top of this page.

## 3. What the model predicts: a shift, not a change

The obvious target is the change in usage itself: a site going from 0.70 to 0.30 changes by −0.40. That target has two faults. It can give impossible answers, such as a site at 0.95 predicted to rise by 0.20. And the same biology produces different changes depending on where a site starts, since a site already near 1 has almost no room to rise.

Both go away on another scale. If 70% of molecules use a site, the **odds** are 0.70 to 0.30, and the **log-odds** is the logarithm of that ratio. Usage runs from 0 to 1; log-odds can be any number, with 0 meaning half.

The model outputs one number per position and role, the shift δ. It is added to the control log-odds, and the result is turned back into a usage:

```
usage after knockdown  =  σ( logit(control usage) + δ )
```

Here `logit` turns a usage into log-odds and `σ` (the sigmoid) turns log-odds back into a usage. One shift, applied at three starting points:

![One shift in log-odds applied at three starting points gives a large change in the middle of the range and small changes near 0 and near 1](https://raw.githubusercontent.com/pleiadian53/agentic-spliceai/main/examples/meta_layer/docs/m4/position_level/figures/log-odds-shift.svg)

| Control usage | After a shift of −1.69 | Change in usage |
|---:|---:|---:|
| 0.99 | 0.95 | −0.04 |
| 0.70 | 0.30 | −0.40 |
| 0.05 | 0.01 | −0.04 |

Every result is a valid usage, and the ceiling near 0 and 1 comes for free instead of having to be learned.

## 4. The starting point: measured control usage

The formula starts from how each position is used in control cells. Two details decide whether that works.

**A silent site must be able to wake up.** A position with no reads using it has usage 0, whose log-odds is minus infinity; no shift could ever move it. So the starting value is nudged off the edges by adding half a vote each way. A position 240 molecules passed without using still starts lower than one that only 12 passed, and needs a larger shift to switch on, which is the right behaviour.

**The reads that set the starting point must not also judge the change.** If the same control reads do both jobs, a rule with no biology in it ("a site that looks low will rise") is right more often than chance, because unlucky measurements drift back towards the truth. In a simulation with no real change anywhere, that rule scores 60% when the reads are shared and 50% when they are kept apart. The design keeps them apart, using separate control replicates.

## 5. Telling the model which regulator was removed

The regulator enters twice, because it acts in two ways.

**As a track along the sequence.** For many regulators there is an experiment that maps where the protein binds RNA. Laid along the window, that map becomes one more evidence channel. A regulator with no such map gets a separate "not measured" signal, since zero already means "measured, and it does not bind here".

**As an adjustment to the whole network.** The regulator is also summarised as a list of numbers built from things available for any protein: the short sequence pattern it recognises, a representation of the protein itself, and summaries of its binding. From that list, a small network produces a scale and a shift for each internal channel, changing how the later layers weigh local evidence.

The second route is the reason the description is computed and not looked up. A model that learned one code per regulator could say nothing about a protein it never trained on. A description computed from the protein exists for any protein.

![The M4K-S design: sequence, evidence channels and control usage go in; a trunk taken from M2-S is adjusted by a description of the regulator; four outputs come out](https://raw.githubusercontent.com/pleiadian53/agentic-spliceai/main/examples/meta_layer/docs/m4/position_level/figures/model-overview.svg)

The network up to that adjustment is taken from M2-S. It already produces a summary of every position as a possible splice site, and it was trained on an annotation that includes partly used sites, which are the ones whose usage can move.

## 6. How it learns

**Compare counts, not ratios.** A site seen as 3 of 4 reads and a site seen as 1,500 of 2,000 both show a usage of 0.75, and we are far surer of the second. So the loss asks: if the true usage were what the model predicts, how probable are these counts? Sites with more reads then count for more.

**Allow for samples that differ.** Two repeats of the same experiment disagree by more than read sampling explains, because cell cultures and sample preparation vary. A loss that took deep sites entirely at their word would let a few of them dominate training. The loss therefore includes one extra number per position, the spread, which caps how much any single site can count.

**Leave out what was not observed.** A position where 240 molecules passed and none spliced is a real zero. A position no molecule gave evidence about is unknown. Only positions with enough votes in both control and knockdown enter the loss. Otherwise the thousands of unobserved positions in every window would teach the model that nothing ever changes.

## 7. What comes out

| Output | What it is |
|---|---|
| **Usage shift** | two numbers per position, one for the position as a donor and one as an acceptor. The prediction |
| **Spread** | how much samples vary at this position, used by the loss |
| **Site or not** | donor, acceptor or neither, as in M2-S. A training aid that keeps the network good at recognising sites |
| **Pair scores** | a score for a donor and acceptor taken together, since which partner a site joins can change while the site's own usage does not |

## 8. What to expect, and how it will be judged

How the model will be judged is fixed before it is trained, so that the tests cannot be chosen to suit the outcome.

**Tests it must pass, in order.**

| Step | The test |
|---|---|
| A noise floor | "changes" measured between control samples, where nothing was knocked down, set the level below which a change is noise |
| Without the regulator | beat "nothing changes anywhere" on chromosomes held out of training |
| With the regulator | do better than the previous step on **regulators held out of training**. This is the only test that separates using the regulator from knowing which sites are generally unstable |
| Pairs | reproduce the direction of known alternative donor and acceptor events |

**What will be reported**, always on regulators and chromosomes held out of training:

- **Finding changes:** of the largest real changes, how many are among the positions the model ranks highest?
- **Finding new sites:** of the sites silent in control and in use after the knockdown, how many does it rank highly?
- **Agreement with known events:** where a published table reports an event, does the model give the same direction?

**Limits already known.**

- **One cell line.** Nothing yet about neurons or other cell types, and the model needs control usage for the cell type it is asked about.
- **Intron retention is out of scope** until reads that run across a site unspliced are counted.
- **Many changes are indirect.** Losing one protein disturbs others, so sites move without the knocked-down protein binding near them. A description built on binding cannot explain those, which caps what it can add.
- **New genes, new regulators and new cell types are three different tests.** Each will be reported separately.

## 9. The full account

These pages are written to be read in order by someone new to the topic, each carrying one worked example with figures.

| Page | What it covers |
|---|---|
| [M4 overview](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/README.md) | where to start, and what is done |
| [Why the cause is an input](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/conditional_design.md) | the design choice every M4 member shares, and the experiment that showed what was missing |
| [Part 1: how much is a splice site used?](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/position_level/01_usage_labels.md) | the label, from one example |
| [Supplement 1a: the knockdown data](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/position_level/01a_knockdown_data.md) | the experiments, how reads are counted, and the checks on the counts |
| [Part 2: the model](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/position_level/02_model_architecture.md) | the design, decision by decision |
| [Supplement 2a: any intervention](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/position_level/02a_general_conditioning.md) | what covering drugs or stress would take |

The thinking that led here is in the [design discussions](../discussion/README.md), starting with why a yes-or-no label for variants could not teach where splicing changes. For how the same design would answer a question about tissues instead of knockdowns, see [a tissue-conditional M2](05a_conditional_m2.md).
