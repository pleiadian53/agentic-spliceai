# M2: six ways to pose it, and the one that was taken

M2 asks whether a position is a splice site that a broad annotation records and the reference transcript leaves out. That question does not come with a single obvious way to train a model for it.

This page lays out the six candidate formulations that were considered, says which were built, and records what the built ones taught. It is useful both as an explanation of how M2-S came to be and as a list of what has not been tried.

To follow it you need the idea that the same network can be trained on different labels and tested on different sets of sites. [The annotation is a modelling decision](02_annotation_driven_splice_prediction.md) covers that and is worth reading first.

**Status:** two evaluation protocols and one trained model exist. Four formulations were proposed and not built.

*Related: [what each model asks](00_model_variants_m1_m4.md) · [M2 results](../results/m2_alternative.md) · [naming convention](naming_convention.md)*

---

## 1. What stays fixed

Every formulation below uses the same network, described on the [architecture page](../../system_design/meta_layer_architecture.md), and the same contract: sequence in, a donor, acceptor and neither score for every nucleotide out. The base model is frozen throughout.

So M2 is not a model design. It is a set of choices made *around* a fixed design.

## 2. The four things that can change

![Four columns of options ordered from cheapest to most involved: where we look, what the model trains on, what it reads, and how the loss counts unlisted positions. Ensembl labels with equal weight is the option that became M2-S](../../images/m2-options.svg)

| What changes | Meaning | Cost |
|---|---|---|
| **Where we look** | which sites the evaluation singles out; the model is untouched | an evaluation script |
| **What it trains on** | which annotation supplies the labels, and whether all labels count equally | a retrain |
| **What it reads** | an extra input, such as the tissue | a retrain and a new data pipeline |
| **How the loss counts** | whether a position absent from the annotation is treated as a negative | a new loss function |

These combine freely. Any way of training can be paired with any way of looking.

The six formulations were originally labelled M2a to M2f, and older documents use those names. Under the current [naming convention](naming_convention.md), the first two are evaluation protocols and are named as such.

| Older name | Current name | Kind |
|---|---|---|
| M2a | `Eval-Ensembl-Alt` | evaluation protocol |
| M2b | `Eval-GENCODE-Alt` | evaluation protocol |
| M2c | became **M2-S**, in a simpler form | trained model |
| M2d, M2e, M2f | unchanged | proposals |

## 3. Where we look

### Ensembl minus MANE (`Eval-Ensembl-Alt`) — built

Score every position in the test genes, then ask how the model did at sites Ensembl lists and MANE does not.

This is the protocol behind the M2 result. Run on the base model it shows the blind spot; run on M2-S it shows how much of it was recovered. On 70,923 such sites in held-out genes, with each model at its own best-F1 threshold, the base model finds 25% and M2-S finds 59%. Details and method are on the [M2 results page](../results/m2_alternative.md).

The same protocol can be run on M1-S, which trains on MANE and so never saw these sites as positives. That comparison is what motivated a separate model. It has not been re-measured on the current evaluation.

### GENCODE minus MANE (`Eval-GENCODE-Alt`) — built, not re-measured

The same idea with a more inclusive catalogue. GENCODE adds 390,196 sites beyond MANE, against Ensembl's 253,593.

The extra sites are the interesting ones: rarer isoforms, single observations and uncurated predictions. They are also the least certain. Because the three catalogues nest, the sites split cleanly into two groups worth reporting separately:

| Group | Count | What to expect |
|---|---:|---|
| In Ensembl and GENCODE, not MANE | 253,593 | two catalogues agree; evidence should help |
| In GENCODE only | 136,858 | one catalogue alone; the real test of whether the meta layer adds anything |

The gap between the two would say how much of the meta layer's performance depends on how well-established a site already is. The evaluation script supports this protocol; it has not been run on the current evaluation.

## 4. What it trains on

### Ensembl labels, each counting the same — built, as M2-S

Train on a broader annotation so that alternative sites are positives from the start.

This is the formulation that was taken, in its simplest form: Ensembl labels, with no weighting. The original proposal (M2c) was more ambitious, as the next entry describes.

What it established:

- **The broader labels are necessary.** A meta layer trained on MANE cannot recover sites its own labels call negative.
- **The labels are not sufficient.** With the evidence channels blanked at prediction time, M2-S falls to slightly below the base model, so the annotation alone does not produce the result. See [what carries the M2 result](../results/m2_ablation.md).
- **It is far from solved.** About four alternative sites in ten are still missed at the operating point.

### GENCODE labels, weighted by tier (M2c) — not built

Train on GENCODE, and let a site count for less the fewer catalogues list it: full weight for a MANE site, somewhat less for one in Ensembl, less again for one in GENCODE alone.

The label itself stays donor, acceptor or neither. Only the strength of each position's pull on the weights changes, so nothing about the network or its output has to change.

**The open question** is whether exposure to the uncertain GENCODE-only sites improves recall on real alternatives or teaches the model to call sites that are not there. The check would be whether precision on canonical sites holds.

### Weights from junction reads (M2d) — not built

Go one step further and weight each site by direct evidence that it is used: how many tissues show sequencing reads spliced at that position, and how strongly.

The appeal is that reads measure use, where a catalogue only records that someone listed the site. A GENCODE-only site with reads in several tissues deserves trust; one with none is doubtful.

Two cautions belong with it.

- **It would deepen a dependence that already exists.** M2-S already reads junction evidence as an input, and the ablation shows that this one input carries the whole lift. Weighting the labels by the same evidence is not leakage, since the label remains the annotation. But it would teach the model to care most about exactly the sites that have reads, and least about real sites that lack them.
- **Absence of reads is not absence of use.** Tissues are sampled unevenly, so a site active in a poorly sampled tissue would be marked down unfairly. Any such scheme needs a floor on the weight.

## 5. What it reads

### Tissue as an input (M2e) — not built

Tell the model which tissue is being asked about, so the same position can be scored as a site in liver and not in brain.

Two ways were considered: a learned code per tissue, or a description of the tissue by how strongly it expresses each splicing factor. The second could in principle handle a tissue the model never trained on.

The labels would have to become tissue-specific as well: a site counts as a positive for a tissue only if reads support it there. That is where the cost lies. It means a label set per tissue, training examples that are gene-and-tissue pairs, and a way to cope with tissues that have little data.

**The promoted model is not tissue-specific.** Its evidence channels are summaries across tissues, so it predicts whether a position is used somewhere, not where. An evaluation that groups sites by the tissues in which they have read support exists (`examples/meta_layer/m2/02_evaluate_tissue_stratified.py`); it describes the tissue-agnostic model and is not tissue-conditioned prediction.

## 6. How the loss counts

### A positive-unlabelled loss (M2f) — not built

Standard training treats every position absent from the annotation as a confirmed negative. That is not true: some are real sites nobody has catalogued. A positive-unlabelled loss treats them as *unlabelled* instead.

It is principled, and it has a practical weak point: it needs an estimate of how many unlabelled positions are really positives, and standard ways of estimating that assume sites get annotated at random. They do not; well-studied, highly expressed genes are annotated far more thoroughly.

This idea fits M3 better than M2, since M3 is the model that sets out to find uncatalogued sites. M3 reaches a similar end by a simpler route: it leaves annotated positions out of its loss altogether. See [how the novel-site model is set up](06_m3_novel_site_formulation.md).

## 7. All six, side by side

| | Changes | Network change | Status | Main risk |
|---|---|---|---|---|
| `Eval-Ensembl-Alt` (M2a) | evaluation set | none | **built, measured** | — |
| `Eval-GENCODE-Alt` (M2b) | evaluation set | none | **built**, not re-measured | noisier truth set |
| Broader labels, flat | training labels | none | **built: M2-S** | — |
| Tier-weighted GENCODE (M2c) | labels and weights | none | not built | noise from uncertain sites |
| Junction-weighted (M2d) | weights | none | not built | deepens reliance on one input |
| Tissue as input (M2e) | inputs and labels | extra input channels | not built | sparse data for most tissues |
| Positive-unlabelled (M2f) | loss | none | not built | needs a prior that is hard to estimate |

## 8. What to try next

In order of cost, and of how much each would tell us.

1. **Run `Eval-GENCODE-Alt` on the current evaluation**, split into the two groups of section 3. It needs no training and says how M2-S behaves on the least certain sites.
2. **Tier-weighted training on GENCODE**, if step 1 shows a clear drop on GENCODE-only sites.
3. **An availability mask with random hiding of evidence groups.** Not one of the original six: it came out of the ablation, which could not separate "evidence missing" from "evidence says no". It would also show how the model behaves where a track does not exist.
4. **Tissue as an input**, starting with a few well-sampled tissues. The largest piece of work, and the one that would change what the model can be asked.
