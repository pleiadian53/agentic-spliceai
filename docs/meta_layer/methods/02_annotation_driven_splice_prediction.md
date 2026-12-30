# The annotation is a modelling decision

A splice-site model learns from an **annotation**: a catalogue saying which positions in the genome are donors (where an intron starts) and which are acceptors (where one ends). It is tempting to treat that catalogue as a fixed fact about biology and move on to the model.

This page argues the opposite. Which catalogue you train on decides what the model will ever call a splice site, which catalogue you test on decides what question you are asking, and no catalogue is simply "the truth". Those choices shaped M1 and M2 more than any choice of network.

To follow it you need to know what a training label is. The rest is introduced as it comes up.

**Status:** sections 1 to 4 describe what was built and measured. Section 5 describes ideas for graded labels that were proposed and not built, and says so.

*Related: [what each model asks](00_model_variants_m1_m4.md) · [M2 results](../../results/meta_layer/m2_alternative.md) · [which annotations cover what](../../results/meta_layer/m2_annotations.md)*

---

## 1. Three catalogues of the same genome

The same genes are described at three levels of inclusiveness.

| Annotation | Genes with splice sites | Transcripts | Distinct splice sites | What gets in |
|---|---:|---:|---:|---|
| **MANE** v1.3 | 18,200 | 18,264 | 366,751 | one agreed transcript per protein-coding gene |
| **Ensembl** 112 | 39,291 | 227,977 | 619,004 | every transcript the catalogue accepts, coding and non-coding |
| **GENCODE** v47 | 54,117 | 356,707 | 755,607 | everything in Ensembl, plus more manual and computational additions |

Two features of that table carry the rest of the page.

**More transcripts per gene means more splice sites.** A gene with one listed transcript shows one way of splicing it. A gene with ten shows the alternatives.

**The three nest.** In the tables this project uses, 99.6% of MANE's sites are also in Ensembl, and every Ensembl site is also in GENCODE. So each step outward adds sites and removes almost none.

## 2. The set difference

Because the catalogues nest, subtracting one from another gives a clean answer to "what does the broader one know that the narrower one does not?"

![The same gene drawn three times: the single MANE transcript with four splice sites, several Ensembl transcripts two of which cut elsewhere, and all six sites on one line with the two Ensembl-only sites in red](../../images/m2-alternative-sites.svg)

***Figure 1.** What an alternative site is. The reference keeps one transcript of this gene, with four splice sites. A broader annotation keeps several transcripts, two of which end or begin an exon at a different position. Those two extra sites are the kind M2 has to find.*

Write A for the narrow catalogue and B for the broad one. Then **B minus A** is the set of sites that B lists and A does not. For Ensembl minus MANE that is 253,593 sites across the genome.

Why that set matters: the base model behind these results, OpenSpliceAI, was trained on MANE. Every site in B minus A was, during its training, an example of *not a splice site*. So this set is exactly where the base model was taught to be wrong, and it can be written down without running a single experiment.

That is the "trick": a pair of annotations hands you a list of the base model's blind spots for free.

## 3. Two separate choices: what to train on, and where to look

The set difference gets used in two different ways, and keeping them apart avoids most of the confusion around M2.

**As an evaluation set.** Take any trained model, score every position in the test genes, and then ask how it did specifically at the B-minus-A sites. Nothing about the model changes. In this project that is called an evaluation protocol: `Eval-MANE` looks at MANE sites, `Eval-Ensembl-Alt` looks at Ensembl minus MANE.

**As training labels.** Train a new model with the broad catalogue as its labels, so that those sites are positives from the start.

The two choices combine freely:

| | Scored on MANE sites | Scored on Ensembl-minus-MANE sites |
|---|---|---|
| **Base model** (trained on MANE) | its home ground | its blind spot |
| **M1-S** (meta layer, MANE labels) | the M1 result | out of distribution: it never saw these as positives |
| **M2-S** (meta layer, Ensembl labels) | not its purpose | the M2 result |

M1-S and M2-S are the same network. The only difference is the row of that table they belong to, which is the annotation they were trained on.

This is why M2 had to be a separately trained model. Evaluating M1-S on the blind-spot column is informative, but adding evidence to a model cannot teach it a class of site its labels call negative.

→ Measured outcomes for each cell: [M1](../../results/meta_layer/m1_canonical.md), [M2](../../results/meta_layer/m2_alternative.md).

## 4. Which broader catalogue?

Once the decision is "train on something broader than MANE", there are two candidates, and they trade off against each other.

| | Ensembl | GENCODE |
|---|---|---|
| Sites beyond MANE | 253,593 | 390,196 |
| Curation | more conservative | more inclusive: adds rare isoforms, single observations and uncurated computational predictions |
| As labels | fewer positives, cleaner | more positives, noisier |

The inclusive catalogue contains more of the hard cases a meta layer exists for. It also contains more entries that may not be real, and a model trained on flat labels cannot tell the two apart.

**What was built:** M2-S trains on **Ensembl**, with every listed site counting the same. The GENCODE route only makes sense together with the graded labels of section 5, because without them its extra sites arrive with no indication of how far to trust them. Neither that route nor an evaluation against GENCODE minus MANE has been run on the current evaluation protocol.

One consequence is worth knowing before reading the M2 numbers. Ensembl's additions are not only extra transcripts of protein-coding genes: about half are genes MANE does not cover at all, mostly long non-coding RNA. The [annotation supplement](../../results/meta_layer/m2_annotations.md) works through that.

## 5. Not every listed site is equally certain

Everything above treats a catalogue entry as a yes. That is a simplification, and this section is about what could replace it. **None of this section's proposals are built**, with one exception noted at the end.

### The problem

A site that is in GENCODE and not in MANE could be a real alternative used in some tissue, or the trace of one transcript seen once. The label alone does not say which.

Treat all of them as positives and the model trains on some noise. Treat them as negatives and real sites are thrown away. A yes-or-no label has no way to express "probably".

### Idea one: grade by how many catalogues agree

Because the catalogues nest, every site has a natural grade: the most selective catalogue that lists it.

![Three bars. Tier 0, sites in MANE: 366,751. Tier 1, sites in Ensembl and not MANE: 253,593. Tier 2, sites in GENCODE only: 136,858](../../images/annotation-tiers.svg)

***Figure 2.** Splice sites grouped by the most selective annotation that lists them. The three annotations nest, and a darker bar means more independent curation stands behind the sites. M2-S trains on the first two tiers together and counts every site the same.*

A training loop could let a Tier 0 site count fully and a Tier 2 site count for less. The label stays donor, acceptor or neither, so the model's output format does not change; only how hard each position pulls on the weights does.

### Idea two: let the reads vouch for the site

A catalogue says a site was recorded. RNA-seq junction reads say it is used: a read that spans a splice junction is direct evidence that a molecule was cut at exactly that position.

So a second grade is available. A Tier 2 site with reads in several tissues is very likely real. A Tier 2 site with no reads anywhere is doubtful. The proposal was to combine tier and read support into one weight per site.

There is a catch that the later work made clear. In M1-S and M2-S, junction reads are already an input, and the one that carries the whole lift. Weighting the labels by the same evidence is not leakage, since the label remains the annotation. But it would teach the model to care most about the sites that have reads and least about real sites that lack them, deepening a dependence that is already total. Where junction reads *are* the label, as in [M3](06_m3_novel_site_formulation.md), they are removed from the inputs altogether.

### The general idea: a label is a noisy observation

Both proposals are instances of one view: the annotation is not the truth but an imperfect observation of it. What we want is whether a site is really used; what we have is whether somebody recorded it.

Two standard framings follow, named here for readers who want to look them up. **Weak supervision** combines several imperfect sources into one better label. **Positive-unlabelled learning** treats the curated sites as known positives and everything else as *unlabelled*, not as negative, which fits the fact that absence from a catalogue is not evidence of absence.

### What exists today

| | Status |
|---|---|
| Flat labels from one annotation | **built**: M1-S (MANE), M2-S (Ensembl) |
| Tier-weighted labels | proposed, not built |
| Read-weighted labels | proposed, not built |
| Positive-unlabelled training | proposed, not built |
| A graded label of any kind | **built, in M3-S only**: sites confirmed by long-read sequencing count double |
| Leaving uncertain positions out of the loss | **built, in M3-S only**: annotated positions are masked, so they neither reward nor penalise |

M3's masking is the closest thing in the project to the positive-unlabelled idea, and it came from a different direction: the need to avoid contradictory labels, described in [the M3 formulation](06_m3_novel_site_formulation.md).

## 6. What to take from this

- **A model's blind spot is set by its labels.** No amount of added evidence teaches a model a kind of site its training calls negative. That is the reason M2 is a retrained model and not M1 with more inputs.
- **Two annotations give you a test for free.** Their difference is a list of sites one of them was never told about.
- **Training labels and evaluation sets are separate choices.** Naming them separately (models M1 to M4; protocols `Eval-...`) keeps comparisons honest.
- **"Alternative splice site" here means a set difference between two databases**, not a single biological category. What is in that difference depends on which two.
- **Graded labels remain the main untried idea** for the annotated-site models, and the natural next step if GENCODE is brought in.

For a survey of other tools that condition splicing predictions on context, see [where labels for induced splicing can come from](../discussion/03_data_sources_and_related_tools.md).
