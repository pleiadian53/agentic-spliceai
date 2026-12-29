# 5. Reading the numbers

The Lab makes it easy to produce a number, and just as easy to misread one. This page lists what to check before you repeat a number from any of its pages.

## 1. Which answer key was it checked against? { #which-yardstick }

Every count of found, false and missed sites is made against an annotation, and the choice of annotation can decide which model looks better.

![Two panels of bars for TARDBP at threshold 0.9. Scored against MANE, base finds 9 of 10 and meta finds 10 with 19 calls counted as false. Scored against Ensembl, base finds 9 of 32 and meta finds 29 with none false.](../images/lab-two-answer-keys.svg)

***Figure 1.** One gene, one set of calls, two answer keys. The nineteen calls counted as false against MANE are annotated splice sites in Ensembl.*

The Genome View names the answer key next to each number. This is what each one uses:

| Number | Checked against |
|---|---|
| Found / false / missed in the summary line | the annotation the selected meta model was trained on, or the base model's if there is none. The **Ground truth** selector overrides it. |
| Find F1-optimal, "this gene" | the base model's annotation, reference transcript only |
| Find F1-optimal, "held-out" | the meta model's own evaluation: all annotated sites, over all held-out genes |
| The **Alt sites** badge | the sites Ensembl lists and MANE does not |

A model can only be judged against the annotation its task is defined by. On TARDBP, the per-gene search reports a higher F1 for the base model than for M2-S, because it is measured on MANE, where every alternative site M2-S finds is counted as an error.

## 2. A threshold of 0.5 is not special

Fewer than one position in two hundred is a splice site, so there is nothing natural about 0.5. The two models also spread their scores differently, so any single threshold suits one of them better:

| Shared threshold | Effect |
|---|---|
| 0.5 | suits the base model; many of the meta model's calls look false |
| 0.99 | suits the meta model; the base model has started to lose true sites |

Use the two sliders, or compare with PR-AUC, which needs no threshold. See [the Genome View](02_genome_view.md#why-two-thresholds).

## 3. The Alt sites badge is a recall, and only a recall

The badge reads `base 0/22`, `meta 19/22`: how many of the alternative sites were found. It gives no count of false calls, and it cannot. A call that is not on an alternative site may be a correct call on a reference site, so "false" has no meaning against part of an annotation. Found, false and missed are well defined only against a whole annotation, which is what **Ground truth: Ensembl (all)** gives.

## 4. One gene is an illustration

Everything on the Genome View is one gene. The threshold that **Find F1-optimal** reports for "this gene" was chosen by looking at that same gene, so it is a help for setting the slider and nothing more. Numbers to cite are on the [results pages](../meta_layer/results/README.md), measured over thousands of held-out genes.

## 5. Not every annotated site can be scored

The model scores a gene over the stretch its own annotation records. Where another annotation makes the gene longer, the extra sites lie outside that stretch, and no model could have found them. For TARDBP that is 8 of 30. They are left out of the counts and the page states how many. See [gene span and transcript span](../base_layer/02a_gene_span_and_transcript_span.md).

## 6. A gene missing from the overlay { #dead-channels }

A meta model needs a gene's evidence file. If evidence could not be read while the file was being built, the gene is skipped, so a gene you prepared may be absent. Look for `SKIPPED on channel-extraction failure` in the build log, and see [getting started](00_getting_started.md#prepare-a-gene-for-the-meta-overlay).

## Quick reference

| What you see | Likely reason |
|---|---|
| The meta model has many false calls | the threshold is low for it, or the counts are against MANE: check the Alt sites badge |
| The base model looks perfect | the threshold suits it: raise it and watch the base model lose sites |
| The Alt sites total is smaller than the annotation's | some sites lie outside the scored stretch |
| The `Gc∖Ens` row is empty | normal for a protein-coding gene |
| The overlay reports a missing gene | the gene has no evidence file: build one |
| The Novel Site Explorer reports a missing gene | the gene is not on chromosomes 1, 3, 5, 7 or 9 |

**Next: [Variant Effect](06_variant_effect.md)**
