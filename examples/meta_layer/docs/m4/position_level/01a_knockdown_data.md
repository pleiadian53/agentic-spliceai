# Predicting where splicing changes, supplement 1a: the knockdown data behind the labels

*Supplement to [part 1, how much is a splice site used?](01_usage_labels.md)*

Part 1 turns junction read counts into a label for every splice site. It takes the counts as given. This page is about the counts themselves: which experiments they come from, how they are obtained, and four checks that were made before anything was built on them.

The checks matter for more than reassurance. Two of them changed the design, and this page says how.

To follow it you need one idea from part 1, section 1.1: a **junction read** is a sequencing read with a gap in it, which proves that one molecule joined one particular donor to one particular acceptor.

---

## 1a.1 What a knockdown experiment is

To find out what a protein does, remove it and see what changes. A **knockdown** does this in cultured cells: the cells are given a short piece of RNA that makes them destroy the message for one chosen protein, so the level of that protein falls.

On its own that is not enough, because growing and handling cells also changes them. So a second dish of the same cells gets a harmless stand-in that targets nothing. This is the **control**. The effect of losing the protein is the difference between the two dishes.

RNA from each dish is then sequenced. Each condition is done twice, in separate dishes, and the two runs are called **replicates**. Replicates show how much two measurements of the same thing differ by chance.

![Control cells and knockdown cells are each sequenced in two replicates; reads with a gap are counted per junction, giving one table per sample](figures/knockdown-to-counts.svg)

One practical detail has large consequences later. Several knockdowns are usually run side by side and share **one** control. In these data a control serves about ten knockdowns. Those ten are all compared with the same control measurement, so its chance fluctuations are shared among them. Part 2 has to take care over this ([section 2.4](02_model_architecture.md)).

## 1a.2 What data exist

The ENCODE project ran this experiment for a large panel of proteins that bind RNA, and published the results.

| | What is used here |
|---|---|
| Cell line | HepG2, a human liver-derived line |
| Proteins knocked down | 232, each in its own experiment |
| Control experiments | 26, each shared by several knockdowns |
| Replicates | two per experiment |
| Samples in total | 516 (464 knockdown, 52 control) |

What ENCODE publishes for each sample is an **alignment file**: every read, already placed on the human genome (build GRCh38). It does not publish a table of junction counts, so those have to be made.

The same project knocked down 220 proteins in a second cell line, K562, and 197 proteins were done in both. That second line is not used yet. It is what would make it possible to ask whether a model trained in one kind of cell predicts another ([supplement 2a, section 2a.6](02a_general_conditioning.md)).

## 1a.3 From alignment files to junction counts

The counting is simple to state. Go through every read in a sample. If the read has a gap, note the two positions the gap joins. Add one to the count for that pair.

A read is counted only if it can be trusted:

- it maps to exactly one place in the genome;
- it has at least 8 matching letters on each side of the gap, so the gap is not an accident at the very end of a read;
- it is not flagged as a duplicate or as failing quality control.

The result is one small table per sample. Here are the three most-read junctions in one control sample:

| Chromosome | Strand | Donor | Acceptor | Letters at the intron's ends | Reads |
|---|:-:|---:|---:|---|---:|
| 4 | + | 73,404,406 | 73,405,116 | GT ... AG | 49,657 |
| 4 | + | 73,417,669 | 73,418,088 | GT ... AG | 41,969 |
| 4 | + | 73,416,353 | 73,417,531 | GT ... AG | 41,027 |

All three lie in the albumin gene, which is what a liver-derived cell makes most of. That sample has about 195,000 distinct junctions and 11.9 million junction reads.

The alignment files are large, about 2.8 terabytes for the 516 samples. Each one is downloaded, counted and deleted, and only the tables are kept, which take about one gigabyte in total. The script is [`05_extract_kd_junctions.py`](../../../../data_preparation/m4/05_extract_kd_junctions.py).

## 1a.4 Check 1: are the counts clean?

A gap in a read can be a real intron, or it can be a mistake made when the read was placed on the genome. There is a simple way to tell the two apart in bulk. Real introns almost always begin with the letters GT and end with AG, with two rarer pairings also known. A mistake lands anywhere, so it only rarely has those letters.

So the question is: what share of junction reads sit on an intron with one of the known letter pairings?

| Measure, per sample | Lowest | Typical | Highest |
|---|---:|---:|---:|
| Reads | 26 million | 66 million | 216 million |
| Distinct junctions | 159,000 | 209,000 | 293,000 |
| Share of junction reads on a known pairing | 99.91% | 99.95% | |

**Verdict: clean.** In every one of the 516 samples, fewer than one junction read in a thousand is on an unexpected pairing.

## 1a.5 Check 2: do the counts match what others published?

The ENCODE team analysed these same experiments with a standard tool, rMATS, and published its tables. Those tables cover a fixed list of splicing events and report read counts for them. That gives something independent to compare with, for the 181 proteins that both cover.

The comparison was made at the most basic level: reads on the same junction, in the same sample.

| Finding | What it means |
|---|---|
| For 164 of the 181 proteins, the published tables were built from exactly the sequencing runs counted here | the two can be compared like for like |
| On those, the counts agree: the typical ratio is exactly 1.0, and on about 4 events in 10 the two counts are identical to the read | the counting is right. The small differences come from slightly different rules about which reads to keep |
| For the other 17, the published tables used different or additional sequencing runs | this explained every protein that had at first looked like a disagreement |

One step up, the two analyses also estimate how much each event *changes* after the knockdown. Across the 181 proteins those estimates correlate at about 0.73, and agree on the direction of the change for about 9 in 10 of the events the published analysis calls significant. Given that the counts themselves agree, the remaining gap comes from how the change is defined: the published method also uses reads lying inside exons, and this one uses junction reads only.

**Verdict: the counts are right.** The script for this check is [`07_compare_counts_with_rmats.py`](../../../../data_preparation/m4/07_compare_counts_with_rmats.py).

## 1a.6 Check 3: do replicates agree?

If two replicates of the same knockdown told different stories, no model could be expected to learn from them. So for each knockdown, the change in usage measured in replicate 1 was compared with the change measured in replicate 2, over the sites whose usage moved.

| | Lowest | Typical | Highest |
|---|---:|---:|---:|
| Correlation between the two replicates' changes | 0.31 | 0.49 | 0.73 |

**Verdict: they agree, but only moderately, and unevenly.** Proteins at the heart of the splicing machinery give the most reproducible changes. Many others are noisy.

This is the first check that shaped the design. Two samples of the same condition differ by more than the number of reads alone would predict. A model that took every read count at face value would be fitting that sample-to-sample wander. So the model's loss allows for it explicitly ([part 2, section 2.7](02_model_architecture.md)).

## 1a.7 Check 4: is there signal above the noise?

The changes M4 most wants to find are **new sites**: positions that are not used at all in control cells and come into use after the knockdown. Are there any?

A simple rule makes a first pass: call a site new if its usage is at most 0.01 in control, at least 0.10 after the knockdown, and it has at least 5 reads.

Applied to a knockdown against its control, the rule flags hundreds of sites. Before reading anything into that, the same rule was applied where nothing was knocked down: **one control replicate against the other replicate of the same control**. Nothing real separates those two samples, so whatever the rule flags there is noise. That count is the **noise floor**.

Six knockdowns with well-known biology were looked at first.

![For six knockdowns, the sites a simple rule flags as new, next to what the same rule flags between two replicates of the same control](figures/noise-floor.svg)

Three things stand out.

- **The noise floor is not zero, or anywhere near it.** Between two replicates of the same control, the rule flags from 29 to 380 "new" sites depending on the control. A threshold on usage manufactures new sites out of chance.
- **Some knockdowns rise far above their floor.** U2AF1 flags about seven times as many sites as its floor. U2AF1 and U2AF2 are the proteins that recognise the end of an intron, so losing them should expose acceptor sites that are normally passed over, and most of what is flagged for them is in no annotation at all (595 of 938 sites for U2AF1, 733 of 1,255 for U2AF2).
- **Some do not rise above it.** SF3B1 and TDP-43 (gene name TARDBP) sit at their floor.

Across all 232 knockdowns:

| Sites flagged, relative to the noise floor | Knockdowns (of 232) |
|---|---:|
| at least 1.5 times | 138 |
| at least 2 times | 76 |
| at least 3 times | 26 |
| at least 5 times | 4 |

The typical knockdown is at about 1.7 times its floor, and the lowest tenth are at the floor.

**Verdict: there is signal, for many proteins and not for all.** Two cautions go with it.

- **A count above the floor says the set contains real changes. It does not say which ones.** No individual flagged site is confirmed by this.
- **The floor itself is shaky.** Each control gives one pair of replicates, so each floor rests on two numbers, and floors differ more than sixfold between controls. U2AF2 happens to share the control with the highest floor and scores 2.8 times. Measured against a single floor for the whole dataset it would score 9.7 times. The strongest proteins lead either way, and the borderline ones change places.

This is the second check that shaped the design, in three ways.

1. **The label keeps counts and applies no threshold.** A cut-off on usage is exactly what produced hundreds of false new sites. Part 1 stores how many molecules voted at each site and leaves the judgment to the model's loss ([part 1, section 1.10](01_usage_labels.md)).
2. **A better noise floor is the next thing to build.** It should use every pair of control samples, compared at equal read depth, so that the floor comes with a spread and not as two numbers. Part 2 lists it as the step before any model is trained ([section 2.11](02_model_architecture.md)).
3. **TDP-43 needs different cells.** Finding no excess for TDP-43 here is not evidence that it does not create new sites. Its known targets may not be expressed in liver-derived cells, the knockdown may be incomplete, and the cell destroys some of the faulty transcripts before they can be counted. Knockdown data from neurons is the place to test it.

One note on method. This first pass used a quick estimate of usage, made for screening. It is not the label of part 1, and nothing is trained on it. The script is [`06_pilot_junction_usage.py`](../../../../data_preparation/m4/06_pilot_junction_usage.py).

## 1a.8 What the checks settle, and what they leave

| Check | Verdict | What it led to |
|---|---|---|
| Are the counts clean? | yes, in every sample | the counts are used as they are |
| Do they match what was published? | yes, to the read where the same sequencing runs were used | no correction is needed |
| Do replicates agree? | moderately, and unevenly | a loss that allows for variation between samples |
| Is there signal above noise? | yes for many proteins, not for all | counts kept, no threshold in the label, and a proper noise floor before training |

Four limits remain, and none of them is removed by more careful counting.

- **One cell line.** Everything here was measured in liver-derived cells. What a protein does in a neuron is a separate question.
- **A knockdown is partial.** It lowers a protein's level without removing it, by an amount that differs between experiments.
- **Most changes are probably indirect.** Losing one protein disturbs others, so many sites move without the knocked-down protein ever touching them. A description of where that protein binds cannot explain those.
- **Read depth is uneven.** A gene the cell barely expresses yields few reads, so its sites are poorly measured however good the method.

## Summary

- The labels rest on ENCODE knockdown experiments: 232 proteins in one cell line, with 26 shared controls and two replicates each, 516 samples in all.
- Junction counts are made from the published alignment files by counting reads with a gap.
- The counts are clean, and they match the published counts wherever the same sequencing runs were used.
- Replicates agree only moderately, which is why the model's loss allows for variation between samples.
- A threshold rule finds hundreds of "new" sites between two replicates of the same control. That is why the label keeps counts and has no threshold, and why a measured noise floor comes before training.
