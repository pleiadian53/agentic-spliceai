# M4: a family of models, with the cause of the change as an input

M4 asks what happens to splicing when the cell's regulatory state changes: a splicing regulator is lost, a drug is applied, the cell is put under stress. M4 is a family of models, with one member for each kind of cause: **M4K** for the knockdown of a regulator, **M4V** for a genetic variant, **M4D** for a drug. This page explains the one design decision that every member shares, and the experiment that showed why it was needed.

It is the place to start. The pages that build on it are listed at the end.

---

## 1. Where M4 sits

The meta layer asks four different questions about a splice site. Three of them describe splicing as it stands. The fourth describes how it moves.

| Model | The question | What it is told besides the sequence and evidence |
|---|---|---|
| M1 | Where are the sites a curated annotation describes? | nothing |
| M2 | Which sites are used in one context and not another? | nothing |
| M3 | What is here that no annotation contains? | nothing |
| **M4** | **What changes when the regulatory state changes?** | **what changed** |

That last column is the whole difference. M4 is the only one of the four that takes a second input: a description of the change.

## 2. Two sides of a perturbation

Any change that alters splicing has two sides, and they behave very differently.

| | The cause | The sites that change |
|---|---|---|
| What it is | whatever was perturbed: a regulator lost or mutated, a drug, a stress | the splice sites whose usage moves, including hidden exons that switch on |
| Examples | loss of TDP-43; a mutation in SF3B1; loss of MBNL | the hidden exon in UNC13A; the one in STMN2 |
| How many | a limited set. A few hundred proteins dominate splicing regulation | open-ended: thousands, gene by gene |
| Role in the model | **input** | **output** |

The tempting way to organise the work is by disease: build a model for TDP-43 loss, tune it on the two or three hidden exons everyone knows, then build another for the next disease. That puts the cause inside the model and ties each model to its known targets.

![One model per disease, each tied to its known targets, against one conditional model for a whole kind of cause, here M4K, which takes the lost regulator as an input](figures/one-conditional-model.svg)

M4 does the opposite.

> **The design rule.** For each kind of cause, learn the map from "what changed" to "which sites move" once. The particular cause is an input, never part of the model's structure. The gene whose hidden exon lights up is a prediction, never a setting.

A dedicated input channel for one protein, or a model variant named after one gene, would break this rule. It would detect one story and tell us nothing about the next.

The rule does not conflict with M4 being a family. The family is divided by *kind* of cause, because a protein, a base change and a drug need different descriptions and are measured in different experiments. Within a member, every particular cause is an input: losing TDP-43 and losing MBNL are two questions put to the same M4K model.

## 3. Why one member can cover many causes

Splicing regulators do not each follow private rules. A regulator acts by recognising a short sequence pattern, at some position relative to a splice site, in some local context. Those ingredients are shared. A model that has watched many regulators act can learn the common rules, of which TDP-43 repressing a hidden exon by binding nearby is one instance.

Two consequences shape the design.

- **The regulator is described, not named.** If the model were given a regulator's name, it could say nothing about a protein it had not trained on. Described by things that can be computed for any protein (the pattern it binds, a representation of the protein, a summary of where it binds), an unseen regulator still gets a description.
- **Nothing limits the design to regulators.** The same model shape accepts any description of a change. A drug or a stress needs its own description and its own paired measurements, which is what makes it a separate member of the family. It does not need a new design. Whether several members could later be trained together as one model is left open. [Supplement 2a](position_level/02a_general_conditioning.md) works this out, including what it would take to show that it works.

## 4. What makes it learnable: both states

A model can only learn the direction of a change if it has seen both ends of it.

![With the regulator bound, the hidden exon is skipped; after the regulator is lost, the hidden exon is included](figures/two-states.svg)

Ordinary annotations and ordinary tissue data record the top row: the regulator is present and the hidden exon is off. A model trained on that alone has never seen the exon switch on, and has nothing to learn the direction from.

What supplies the bottom row is a **knockdown experiment**: the same cells measured twice, once untouched and once with a regulator removed. The ENCODE project did this for a large panel of splicing regulators in one cell line, each paired with control samples. That panel is the training material for M4K, the first member.

One point follows that is easy to get backwards. Binding data from cancer cell lines are a nuisance when the question is where normal splice sites are, because regulators behave abnormally in those cells. For M4 that abnormal behaviour is the subject. Sites that appear because a regulator is misbehaving are the examples M4 wants, so they are kept in, not filtered out.

## 5. A first test, and what it showed

The first test of these ideas used the best-known case in neurology, and it was run before any knockdown data were in the model.

**The biology.** TDP-43 is a regulator that binds inside introns and keeps certain hidden exons from being used. In ALS and frontotemporal dementia, TDP-43 is lost from the nucleus and those exons appear. Two are well characterised:

- **STMN2**: a hidden exon in the first intron cuts the transcript short, and the protein is lost.
- **UNC13A**: a hidden exon of 128 bases is included, which shifts the reading frame and leads the cell to destroy the transcript.

**What was tried.** M2, which has no input describing a cause, was asked about these two sites. Then TDP-43's binding was deleted from M2's evidence and it was asked again. If M2 had learned that TDP-43 holds these exons off, deleting its binding should have raised their scores.

| Question | Result | Reading |
|---|---|---|
| Does M2 see the UNC13A hidden-exon donor at all? | yes: the base predictor scores it near 0, M2 puts it at about 0.5 | the site is recognisable from sequence and evidence |
| Does M2 see the STMN2 hidden-exon acceptor? | yes, at about 0.99 | the same |
| Does deleting TDP-43's binding raise the score? | no: it moves by about 0.04 in the wrong direction | **the release from repression was not learned** |
| What is the detection based on? | about two thirds sequence, one third evidence; among the evidence, conservation first, binding third | M2 recognises a plausible site. It does not know who is holding it off |

**Why it failed.** There were two reasons, and neither was the architecture.

1. **The binding evidence did not say whose binding it was.** M2's binding channel counts how many regulator binding sites overlap a position. It does not record which regulator. The model could see "something binds here", never "TDP-43 binds here", so it had no way to learn a rule specific to TDP-43.
2. **The model had never seen the second state.** Its labels came from normal tissue, where TDP-43 is present and the hidden exons are off. With no example of an exon switching on, there was nothing to learn the direction from.

The negative result was the useful one. It said exactly what the next design had to contain: knowledge of which regulator is involved, and labels from both states.

## 6. What the design became

Each finding above has a direct answer in the current design.

| What the first test showed | What the design does about it |
|---|---|
| The binding evidence did not say whose binding it was | the perturbed regulator's own binding map is an input, along with a description of the regulator |
| The model had never seen the second state | labels come from knockdown experiments, with control and knockdown measured for every site |
| The direction of the change could not be learned | the model predicts a shift relative to the measured control, so direction is the thing being learned |
| The known cases were two sites someone already found | every position is scored, with no list of candidates, so a site that no annotation contains can be found |

The last row is why M4 works at the level of individual positions. An earlier line of work scored pre-defined splicing events, which can only grade sites that were already known. It is [kept as a parked baseline](event_level/README.md).

The current design is written up for the first member, M4K-S, in these pages:

| Page | What it covers |
|---|---|
| [Part 1: how much is a splice site used?](position_level/01_usage_labels.md) | the label. Built from one worked example, implemented and checked |
| [Part 2: the model](position_level/02_model_architecture.md) | what is predicted and how. A design, not yet built |
| [Supplement 2a: conditioning on any intervention](position_level/02a_general_conditioning.md) | the general question, and what covering drugs or stress would take |
| [Supplement 1a: the knockdown data behind the labels](position_level/01a_knockdown_data.md) | the experiments, how reads are counted, and the checks made on the counts |

## 7. Limits

- **The model can be trusted only near what it trained on.** The knockdown panel comes from one liver-derived cell line. TDP-43's targets in neurons are a different setting, and testing them needs neuronal knockdown data, not a new model.
- **Unseen regulators are an open question.** Describing a regulator by computable features makes prediction for an unseen one possible. It does not make it work. That is tested by holding whole regulators out of training.
- **Annotation-based labels can be circular.** Where labels lean on annotations, results should be checked against a truth set the annotations did not shape, such as long-read data.

## Where the code is

- The first test: `examples/UI_integration/03_cryptic_site_detection.py`, `04_tdp43_ablation_counterfactual.py`, `05_explainability_integrated_gradients.py` and `06_demo_synthesis.py`, with the site coordinates in `als_cryptic_sites.py`.
- The binding channel used in that test: `_query_rbp` in `src/agentic_spliceai/splice_engine/features/dense_feature_extractor.py`.
- The knockdown data and the label builder: [`examples/data_preparation/m4/`](../../../data_preparation/m4/README.md).
