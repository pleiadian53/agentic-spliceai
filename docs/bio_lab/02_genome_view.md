# 2. Genome View

The Genome View is the main workspace. It draws a model's score at every position of one gene, marks the annotated splice sites underneath, and counts how many the model found. With a meta model laid over the base model, it shows the two side by side.

**Before this page:** [Gene Browser](01_gene_browser.md).

![The Genome View for TARDBP with the base model only: controls at the top, a row of gene facts, a classification summary, then four stacked bands sharing one genomic axis.](../images/bio_lab/genome-view-base.png)

***Figure 1.** The Genome View for TARDBP, base model only. The model's donor and acceptor scores are the two upper bands. The bottom band shows where each annotation places a splice site.*

## Reading the chart

The four bands share one horizontal axis, the position along the chromosome.

| Band | What it shows |
|---|---|
| **Donor Prob** | the probability that each position is a donor site |
| **Acceptor Prob** | the same for acceptor sites |
| **Classification** | one marker per call or annotated site: found (green), false call (red), missed (amber) |
| **Annotations** | where each annotation places a site, one row per annotation |

A splice site is one position, so the scores are flat near zero with thin spikes. On a long gene the chart draws fewer points than there are positions, but it never drops a spike: every position with a visible score is kept, and only the flat background is thinned.

### The annotation rows

| Row | What it marks |
|---|---|
| **MANE** | the sites of the one reference transcript. This is what the base model was trained on. |
| **Ens∖MANE** | sites that Ensembl lists and MANE does not: the alternative sites |
| **Ensembl** | every Ensembl site, so the two rows above combined |
| **Gc∖Ens** | sites only GENCODE lists. For a protein-coding gene this row is almost always empty. |

The number in a row's label, as in `Ens∖MANE (22)`, counts the sites inside the stretch that was scored. The checkboxes under the chart switch rows on and off.

!!! note "Some annotated sites lie outside the scored stretch"
    The model scores the gene as its own annotation records it. Another annotation can make the same gene longer. TARDBP is 12,838 letters long in MANE and 18,184 in Ensembl, so 8 of its 30 alternative sites lie outside what was scored. They are left out of the counts, and the page says how many. The base-layer page on [gene span and transcript span](../base_layer/02a_gene_span_and_transcript_span.md) explains where the two lengths come from.

## Laying a meta model over the base model

Choose a model under **Meta overlay**. The chart now carries two sets of scores, and the summary line reports both models.

![The Genome View for TARDBP with the M2-S meta model overlaid at threshold 0.9. The summary line reads: base 9 found, 0 false, 23 missed; meta 29 found, 0 false, 3 missed; alternative sites base 0 of 22, meta 19 of 22.](../images/bio_lab/genome-view-overlay.png)

***Figure 2.** The same gene with M2-S laid over the base model, at threshold 0.9. The green peaks are the meta model's scores. They rise at the alternative sites (the orange marks in the second annotation row), where the base model stays flat.*

The summary line has three parts:

- **A tag such as `vs ensembl`.** This names the annotation the counts were checked against. With a meta model selected, it is the annotation that model was trained on.
- **Found, false and missed** for the base model and for the meta model.
- **Alt sites.** How many of the alternative sites each model found, as in `base 0/22`, `meta 19/22`.

## The controls

| Control | What it does |
|---|---|
| **Base model** | which base model scores the gene |
| **Meta overlay** | which meta model to lay over it, or none |
| **Threshold** | the score above which a position counts as a call |
| **Meta threshold**, with **Link** | a separate threshold for the meta model. While Link is ticked, both models share one threshold. |
| **Ground truth** | which annotation the counts are checked against. *Auto* picks the model's own. |
| **Find F1-optimal** | finds, for this gene, the threshold that suits each model best, with a button to apply it |
| **Go to gene** | jumps to another gene |

### Why two thresholds

The two models spread their scores differently. The base model is usually either near 0 or near 1. A meta model gives more positions a middling score. One shared threshold is therefore always a poor fit for one of them, which is why each model can have its own.

**Find F1-optimal** reports two things, each labelled with the annotation it was measured against. The first is the best threshold *for this gene*, which is useful for setting the slider and should not be quoted. The second is each model's best threshold over all held-out genes.

## A worked example: TARDBP

Open `/genome/TARDBP`, with base model `openspliceai` and meta overlay **M2-S**. The example shows how much the choice of ground truth matters.

**Step 1. Set Ground truth to MANE and Threshold to 0.5.**

| | Found | False | Missed |
|---|---|---|---|
| Base | 10 | 0 | 0 |
| Meta | 10 | 39 | 0 |

Both models find all ten reference sites. The meta model also makes 39 calls that MANE does not list. Read this way, the meta model looks worse.

**Step 2. Look at the Alt sites badge.** It reads `base 0/22`, `meta 20/22`. Twenty of those 39 calls sit exactly on splice sites that Ensembl annotates. They count as false only because MANE keeps one transcript per gene.

**Step 3. Raise the threshold.**

| Threshold | Base: found / false / missed | Meta: found / false / missed | Meta's "false" calls that are Ensembl sites | Alt sites found by meta |
|---|---|---|---|---|
| 0.5 | 10 / 0 / 0 | 10 / 39 / 0 | 20 of 39 | 20 of 22 |
| 0.9 | 9 / 0 / 1 | 10 / 19 / 0 | 19 of 19 | 19 of 22 |
| 0.99 | 7 / 0 / 3 | 10 / 13 / 0 | 13 of 13 | 13 of 22 |

At 0.9 every call the meta model makes beyond MANE is an annotated Ensembl site. The remaining ones at 0.5 came from a threshold too low for this model. The base model, meanwhile, starts to lose reference sites as the threshold rises.

**Step 4. Set Ground truth to Ensembl (all)**, which is what *Auto* chooses for M2-S. Same scores, threshold 0.9:

| | Found | False | Missed |
|---|---|---|---|
| Base | 9 | 0 | 23 |
| Meta | 29 | 0 | 3 |

![Two panels of bars for TARDBP at threshold 0.9. Scored against MANE, base finds 9 of 10 and meta finds 10 with 19 calls counted as false. Scored against Ensembl, base finds 9 of 32 and meta finds 29 with none false.](../images/lab-two-answer-keys.svg)

***Figure 3.** The same calls for one gene, scored against two answer keys. Against MANE, the meta model's extra calls are counted as false. Against Ensembl, which lists the transcripts those calls belong to, they are counted as found.*

The base model is doing what it was trained to do: find the sites of the reference transcript. The meta model was trained on the broader annotation, and finds 29 of its 32 sites in this gene with no false call.

One gene is an illustration, not a result. The measured comparison over all held-out genes is on the [M2 results page](../results/meta_layer/m2_alternative.md).

**Next: [Novel Site Explorer](03_novel_sites.md)**
