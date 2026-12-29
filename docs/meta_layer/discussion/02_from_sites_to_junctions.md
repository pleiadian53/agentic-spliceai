# From splice sites to junctions: the pairing problem

Every model in this project scores positions: how likely is this nucleotide to be a donor, how likely an acceptor. But the cell does not splice positions. It removes an intron, which means joining one particular donor to one particular acceptor.

This page is about the distance between those two descriptions. It explains why per-position scores cannot say which sites are joined, why that matters, and what kinds of data could close the gap.

To follow it you need two terms. A **donor** is the position where an intron starts and an **acceptor** is where it ends. A **junction** is one donor joined to one acceptor, with everything between them removed.

*Part of the [design discussions](README.md). Previous: [why a yes-or-no label cannot teach where splicing changes](01_variant_effects_and_the_label_gap.md). Next: [where labels can come from](03_data_sources_and_related_tools.md).*

---

## 1. Scores are per position; splicing is per pair

A splice-site model gives every position three numbers: donor, acceptor, neither. Each is computed for that position on its own. Nothing in the output says "this donor goes with that acceptor".

A transcript, by contrast, is a list of junctions in order, each one a donor paired with an acceptor, with the exons between them not overlapping.

For the reference transcript the pairing is given by the annotation: consecutive exons define each junction. The difficulty starts when something changes.

## 2. One example, three stories

Suppose a variant changes the scores at four positions in a gene. Before it, the reference junction joined the donor at position 200 to the acceptor at 3200.

![Before a variant, one junction joins a donor at 200 to an acceptor at 3200. After it, the donor score rises at 150 and falls at 200, and the acceptor score rises at 3100 and falls at 3200. Three different junctions fit those four changes](../../images/junction-pairing-ambiguity.svg)

***Figure 1.** Why per-position scores are not enough. The same change at four positions fits three different stories, and each gives a different transcript and possibly a different reading frame. Per-position scores cannot choose between them. A sequencing read that spans the junction can, because it shows one molecule joining one donor to one acceptor.*

| Position | Change in donor score | Change in acceptor score | In the reference |
|---:|---:|---:|---|
| 150 | +0.82 | | not a site |
| 200 | −0.91 | | the donor |
| 3100 | | +0.75 | not a site |
| 3200 | | −0.88 | the acceptor |

The four numbers are consistent with at least three outcomes:

- the donor moved 50 bases upstream, and the old acceptor is still used;
- the acceptor moved 100 bases upstream, and the old donor is still used;
- both moved, giving an entirely new junction.

The scores cannot choose between them.

The usual way of summarising a variant's effect makes this worse. It reports four numbers: the largest donor gain, largest donor loss, largest acceptor gain and largest acceptor loss, each found independently. Every other position is discarded, and nothing ties the reported donor to the reported acceptor.

## 3. Why the choice matters

The three stories are different biology.

- **Which exon is lengthened, shortened or skipped**, and so what protein results.
- **The reading frame.** A junction that moves by a number of bases not divisible by three shifts the frame for everything downstream.
- **The kind of event.** Exon skipping, inclusion of a hidden exon, retention of an intron and use of a nearby alternative site are regulated differently.

So pairing is not bookkeeping to be tidied up afterwards. It decides what the prediction means.

## 4. Three ways to get junction labels

To train or check anything at the junction level, something has to say which pairs are real. Three sources were considered.

| | Where the pairing comes from | Strength | Weakness |
|---|---|---|---|
| **1. Anchor to the reference** | start from the annotated junctions and classify each as kept, lost, or shifted, using the model's own scores | needs no new data | the labels are the model's own output, so the reasoning is circular; pairing for new junctions is a guess based on distance |
| **2. Read it from RNA sequencing** | a sequencing read that spans a junction shows one molecule joining one donor to one acceptor | direct evidence; gives quantities; finds junctions in no annotation | needs sequencing of the right samples; depends on tissue |
| **3. Learn to assemble** | keep per-position scores, and add a second model that scores candidate donor-acceptor pairs | separates "where are the sites" from "which pair up"; once trained, needs no sequencing for a new case | the second model still has to be trained on junction reads; candidate pairs multiply quickly |

The first is cheap and circular. The second is sound and limited by what has been sequenced. The third moves the cost from every prediction to a single round of training.

A **virtual transcript** is what you would get by applying a predicted set of junction changes to the reference: remove the junctions that are lost, add the ones that are gained. Under option 1 it is a guess built on scores; under option 2 it is read off the data; under option 3 it is the most probable consistent set of pairs.

## 5. A missing rung on the ladder

The [previous page](01_variant_effects_and_the_label_gap.md) laid out a ladder of questions about a splicing change. Pairing adds a rung between "at which position?" and "by how much?".

![A ladder of six questions about a splicing change, from which positions are splice sites down to how much usage changes, with the source and abundance of labels for each. Level 3.5 asks which donor pairs with which acceptor and needs reads that span the junction](../../images/label-ladder.svg)

***Figure 2.** Six levels of question about a splicing change, and where a label for each could come from. The yellow row is the yes-or-no label that was available for variants. The blue rows are what a useful prediction has to say. The gap between them is the whole difficulty: a yes-or-no label cannot say where the change is, or which donor pairs with which acceptor.*

Any method that claims to predict a transcript, not just sites, has to answer Level 3.5. It must either pair sites explicitly or be trained on data in which the pairing is observed.

## 6. What happened since

This analysis was written in March 2026 with variants in mind. The pairing question has since been met from a different direction.

**Sequencing reads became the label, as option 2 proposed.** M3 uses junction reads to define which unannotated positions are real splice sites. M4 uses junction read counts from knockdown and control cells to measure how each site's usage changes. In both, the reads carry the pairing.

**The pairing question resurfaced inside the M4 label.** Turning junction counts into "how much is this site used" requires deciding, for every junction, what it says about every site: support, contradiction, or nothing. That is the pairing problem in another form, and it is worked through on one example in [how the label is built](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/position_level/01_usage_labels.md).

**A junction output is part of the M4 design.** The model under design predicts per-position change and also carries an output for partner choice. See the [model design](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/position_level/02_model_architecture.md).

**Not built:** the pair-scoring model of option 3, and virtual-transcript assembly. The promoted models, M1-S to M3-S, remain per-position, and the [architecture page](../../system_design/meta_layer_architecture.md) lists the absence of pairing among their limits.

## 7. Questions still open

- **How often is pairing trivial?** When a variant hits a splice site's core motif directly, the affected junction is obvious. The ambiguity arises only for variants that create new sites or act from a distance. The size of the easy share has not been measured.
- **Can pairing be learned from counts alone?** The cell's choice of partner depends on intron length, on the sequence just upstream of the acceptor, and on bound proteins. Whether junction counts are enough to learn that is untested.
- **One transcript or several?** A gene usually produces several transcripts at once. The honest target is a set of transcripts with proportions, not a single most likely one.
