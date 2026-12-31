# Predicting where splicing changes, supplement 2a: conditioning on any intervention

*Supplement to [part 2, the model](02_model_architecture.md).*

Part 2 builds a model for one kind of intervention: knocking down a splicing regulator. That is where the data are today. It is not where the interest ends. A drug that alters splicing, or a stress the cell is put under, can matter more in the clinic than the loss of a single protein.

M4 is a family with one member for each kind of cause, and part 2 describes the first, M4K-S. This page asks what it would take for the same design to cover the other cases. The short answer is that the design is already shaped for it, and that being shaped for it is a long way from having shown it works. Both halves are spelled out below. Nothing here is built.

---

## 2a.1 The general question

Take one stretch of RNA and ask about it three times:

| Asked about the same stretch | What is identical | What differs |
|---|---|---|
| after knocking down regulator U2AF2 | the DNA, its splice-site signals, the cell line | which protein is missing |
| after knocking down regulator PTBP1 | the same | a different protein is missing |
| after treating the cells with a drug | the same | nothing is missing; a compound is present |

The sequence does not change between the three rows, and yet the answer can. So the model cannot get by on recognising splice sites, and it cannot get by on learning that "this intervention generally increases alternative splicing" either. It has to learn **which sequence contexts respond to which interventions**.

Stated in general, the question is: *given the stretch of RNA, the state of the cell, and a move from one condition to another, predict the change in usage at each position and in each role.*

```
predicted change in usage at position i, role r  =  F( X, C, a₀, a₁ )
```

| Symbol | Meaning |
|---|---|
| `X` | the DNA window and the evidence aligned to it |
| `C` | the cellular context: which cells, in what state |
| `a₀` | the reference condition, such as a non-targeting control or the drug's solvent alone |
| `a₁` | the intervention condition |
| `i`, `r` | a position in the window, and the donor or acceptor role |
| `F` | the model, with everything it has learned |

## 2a.2 How part 2 narrows it

Part 2 is this question with three of its pieces fixed.

| Piece | In general | In part 2 |
|---|---|---|
| The intervention `a₁` | anything that can be described | the knockdown of one regulator |
| The reference `a₀` | whatever the intervention is compared with | cells given a non-targeting control. It is not described to the model; it is supplied as measured control usage |
| The context `C` | any cell type and state | one cell line. It is not a separate input; the measured control usage carries what the model knows about the cell |
| The window `X` | the same | the same |
| The output | a change in usage per position and role | the same, predicted as a shift in log-odds |

Two things follow. The output and the label need no change at all: part 1 defines usage for any sample, so a change in usage is defined for any pair of samples, whatever separates them. And of the model's parts, only the one that describes the condition is specific to knockdowns.

## 2a.3 Describing a condition

Part 2 describes a regulator by things that can be computed for any protein, so that a protein the model never trained on still gets a description. The same idea extends to other kinds of intervention. A condition is described by answering six questions:

| Question | Knockdown of a regulator | Drug treatment | Stress or exposure |
|---|---|---|---|
| What kind of intervention is it? | knockdown | compound | exposure |
| What describes the agent? | the protein: the sequence pattern it binds, a protein-language-model representation, its binding map | the compound: its chemical structure, its known targets | the kind of exposure |
| How strong was it? | how far the protein's level fell | the dose | the intensity, such as degrees above normal |
| For how long? | days since the knockdown began | hours of treatment | hours of exposure |
| In which cells? | the cell line and its state | the same | the same |
| Compared with what? | a non-targeting control | the solvent alone | untreated cells |

Two of these rows are absent from part 2 and worth adding even for knockdowns. **Strength**: knockdowns differ in how much of the protein they remove, and a weak one should be expected to move splicing less. **Duration**: the longer a protein has been gone, the more of what is measured is indirect.

## 2a.4 Where it enters the model

![Each kind of intervention has its own small encoder; all feed one shared description that scales and shifts the trunk, and everything after that is unchanged](figures/condition-encoder.svg)

In part 2 the regulator reaches the model by two routes. Both generalise, in different ways.

**The description route carries over directly.** Part 2 turns the regulator's description into a list of numbers `z`, and from `z` computes a scale and a shift for the trunk's channels. Nothing in that step cares what `z` describes. Each kind of intervention gets its own small encoder, because a protein and a chemical compound are described by different raw material, and all the encoders write into the same `z`. From there on the model is the one in part 2.

**The track route applies only where there is something to lay along the window.** A regulator has a binding map. A drug has no such map of its own. If the drug is known to act through a particular protein, that protein's binding map can stand in. Otherwise the track is marked "not measured", exactly as part 2 already does for regulators without a map.

So the change is confined to the left edge of the picture. The trunk, the four outputs, the loss on read counts and the labels stay as they are.

## 2a.5 The reference condition

A change is always a change from something. For a knockdown that something is a non-targeting control. For a drug it is cells given the solvent alone. Getting this wrong puts the effect of the solvent, or of handling the cells, into the "effect of the drug".

Part 2 handles the reference by measuring it: control usage goes in as the baseline, and the model predicts the shift away from it. That carries over unchanged, along with the rule from part 2, section 2.4, that the reference reads which set the baseline are not reused to judge the change.

There is a second, optional way to use the reference, which becomes attractive once several kinds of intervention share one model. Instead of predicting the shift directly, the model scores the stretch under each condition and takes the difference:

```
shift  =  score( position, context, intervention )  −  score( position, context, reference )
```

A small example. Suppose the score under "solvent alone" is 0.4, and under "drug at the higher dose" it is −1.1. The shift is −1.5. Now ask about the reference against itself: 0.4 − 0.4 = 0. The model is guaranteed to predict no change when the two conditions are the same, which the direct form has to learn from data.

This is a candidate, not a decision. It assumes that an effect can be written as a difference between two scores computed separately, and that has to be tested against predicting the shift directly.

## 2a.6 The cellular context

Part 2 never names the cell. It works in one cell line, and what it knows about that cell arrives as measured control usage.

With more than one cell type, the context has to be stated. There are two ways to state it, and they lead to different models:

| Situation | Where the baseline comes from | What the model must learn |
|---|---|---|
| The new cells have been sequenced without the intervention | measured control usage, as in part 2 | only the response to the intervention |
| The new cells have not been sequenced | it must be predicted from a description of the cell, such as which regulators it expresses | the baseline and the response |

The first is the natural next step and needs no new machinery. The second is a harder problem, and part 2 lists it as open.

## 2a.7 What this page does not claim

A model that accepts a description of any intervention has a slot for drugs. Whether it predicts their effects is a question about data and about generalisation, and the two should not be confused.

- **Trained only on knockdowns, the model has seen one kind of intervention.** It has learned what follows from removing a protein. Nothing in that training says what follows from adding a compound.
- **Each kind of new case is its own test.** Results will be reported separately for each row below, and success on one row is not evidence for the next.

| What is new at test time | What is held out of training |
|---|---|
| a gene | whole chromosomes |
| a regulator | every sample for that regulator |
| an agent of a kind seen before | every sample for that agent, with others of its kind kept |
| a kind of intervention | every sample of that kind |
| a cell type | every sample from that cell type |

## 2a.8 What it would take

For each new kind of intervention, the requirements are concrete:

1. **Paired samples.** Each intervention sample needs a reference sample handled the same way, with replicates on both sides, so that the baseline split of part 2 is possible.
2. **Junction counts through the same pipeline.** The label builder of part 1 runs on them unchanged.
3. **A description of the agent** that can be computed for agents not in the training set.
4. **Enough different agents of that kind** to hold some out. A dataset with one drug can show that the model fits that drug. It cannot show that the model generalises across drugs.

The order of work stays as in part 2: knockdowns first, because that is where the data are. A second kind of intervention is then the first real test of the general claim.

## Summary

- The general question is: given a stretch of RNA, a cellular context and a move from a reference condition to an intervention, predict the change in usage at each position and role.
- Part 2 is that question with the intervention fixed to a regulator knockdown, the reference supplied as measured control usage, and one cell line.
- Only the description of the condition is specific to knockdowns. The trunk, the outputs, the loss and the labels carry over.
- A model with a slot for other interventions has not thereby learned them. That needs paired data for each kind, and a held-out test for each kind of novelty.
