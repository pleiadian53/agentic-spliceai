# M2: finding the splice sites a reference transcript leaves out

A splice-site model learns from an **annotation**: a list of which genomic positions are donors and which are acceptors. The annotation decides what counts as a splice site and what counts as background, so it sets a ceiling on what the trained model can ever call.

Every result in this section uses **OpenSpliceAI** as the base model, and OpenSpliceAI was trained on **MANE**. MANE is a curated agreement between NCBI and EMBL-EBI that names **one representative transcript per protein-coding gene**. That is its purpose rather than a shortcoming: it gives a clean, clinically oriented reference. But human genes are generally spliced into more than one isoform, so a position that is a genuine splice site in some *other* transcript of the same gene is simply not in MANE, and during training it served as a negative example.

M2 is the model that goes back for those positions. This page builds up what they are, why a MANE-trained model misses them, how the result is measured, and what M2-S recovers.

!!! note "Two assumptions behind that paragraph"
    One transcript per gene is not peculiar to MANE: SpliceAI was trained on the canonical transcripts of GENCODE, so both base models carry a version of this gap. And MANE covers protein-coding genes only, so about half of what Ensembl adds is not an extra transcript of a known gene but a gene class MANE never reaches, mostly lncRNA.

    Both points change how the numbers below should be read, and the [annotation supplement](m2_annotations.md) works through them.

To follow it you need two ideas: a gene is copied into RNA, and pieces called **introns** are then cut out. Everything else is introduced where it is first used.

**Status:** `m2s.concat_fusion.cleanannot` is trained, evaluated and promoted. It is the model the Lab UI serves for alternative sites.

*Supplements: [which annotations cover what](m2_annotations.md) · [what carries this result](m2_ablation.md). Related: [M1, canonical sites](m1_canonical.md) · [M3, sites in no annotation at all](m3_novel.md)*

---

## 1. What an alternative splice site is

A **donor** is the position where an intron starts, an **acceptor** is where it ends.

Annotations describe the same genes at different resolutions:

| Annotation | Genes | Unique splice sites | Transcripts per gene |
|---|---:|---:|---|
| MANE v1.3 | 18,200 | 366,751 | one, by design (a second, clinical transcript for 64 genes) |
| Ensembl 112 | 39,291 | 619,004 | all that are catalogued (227,977) |
| GENCODE v47 | 54,117 | 755,607 | all that are catalogued (356,707) |

Ensembl records about 1.7 times as many distinct splice sites as MANE across the genome, and reaches genes MANE does not cover at all. The three nest almost exactly: 99.6% of MANE's sites are in Ensembl, and every Ensembl site is in GENCODE.

An **alternative splice site**, for this page, is one in that gap: annotated in Ensembl, absent from MANE.

![The same gene drawn three times: the single MANE transcript with four splice sites, several Ensembl transcripts two of which cut elsewhere, and all six sites on one line with the two Ensembl-only sites in red](../../images/m2-alternative-sites.svg)

***Figure 1.** What an alternative site is. The reference keeps one transcript of this gene, with four splice sites. A broader annotation keeps several transcripts, two of which end or begin an exon at a different position. Those two extra sites are the kind M2 has to find.*

On the held-out genes used throughout this page the split is:

| Site type | Count | What it means |
|---|---:|---|
| Shared, in MANE and Ensembl | 111,939 | the base model was trained to call these |
| **Alternative, Ensembl only** | **70,923** | the base model was trained to call these *negative* |

These are annotated sites, not speculation. Something in the reference databases records a transcript that splices there.

## 2. Why a reference-trained model misses them

Consider one position that is a real alternative donor, and follow it through training.

| Stage | What happens at that position |
|---|---|
| Building labels from MANE | it is not in the chosen transcript, so it is labelled "neither" |
| Training | the model is penalised whenever it scores the position highly |
| Prediction | the model has learned to score it low, and does |

The model is not failing. It is reproducing its training signal faithfully. The limitation lives in the label, not the architecture, which is why a bigger or deeper version of the same base model does not fix it.

The measured consequence: at its default call, the base model finds **about 94%** of canonical sites and **about 17%** of alternative ones.

This also explains why M1-S cannot stand in for M2-S. M1-S refines the base model using MANE labels, so it inherits the same blind spot; refining a model with the annotation that created the gap does not close it.

## 3. What M2-S changes

Two things, in order of how much they matter.

**It trains on the broader annotation.** Labels come from Ensembl rather than MANE, so alternative sites are positives during training rather than negatives.

**It reads measured evidence alongside the sequence.** Nine channels per position: conservation across species, two histone marks, two measures of chromatin accessibility, RNA-seq junction reads, and RNA-binding-protein occupancy. The base model's scores enter as a prior, which the meta layer corrects rather than replaces.

The network itself is the same design as M1-S, about 367,000 parameters. The leverage is upstream, in the labels and the evidence. [What carries this result](m2_ablation.md) measures which of the two.

## 4. How the result is measured

This matters more than usual here, because the task is a needle search and a metric read without its context is meaningless.

**The pool.** Every nucleotide of 14,724 held-out genes, which is 627,642,681 positions. Test genes sit on chromosomes 1, 3, 5, 7 and 9, which the model never trained on, and genes with close sequence relatives in the training set are removed so that memorised paralogs cannot inflate the result.

**The target.** For the alternative-site evaluation, the positives are the 70,923 Ensembl-only sites. The 111,939 shared sites are set aside entirely, counting as neither positive nor negative. Everything else, about 627 million positions, is background.

**The floor.** Positives are roughly **one position in 17,200**. A model that ranked positions at random would score a PR-AUC of about 0.00006, so that, and not 0.5, is the number these results should be read against. ([Why that is the floor](../../workflows/meta_layer/06_evaluation.md).)

**The operating point.** The base model and a meta model refined from it produce differently shaped score distributions, so a single shared cutoff flatters one of them. Each model is therefore scored at **its own** best-F1 threshold, which is 0.23 for the base model and 0.98 for M2-S.

## 5. The result

![Two panels. Left: share of alternative sites found at each model's own best-F1 threshold, 25 percent for the base model and 59 percent for M2-S. Right: PR-AUC on the same task, 0.224 against 0.453, with a red line on the axis marking the 0.00006 a random ranker would score](../../images/m2-alternative-result.svg)

***Figure 2.** M2-S against the base model on alternative sites, on 14,724 held-out genes. Left: the share of alternative sites each model finds at its own best threshold. Both run at about 84% precision over all annotated sites, so the difference is recall gained, not a looser cutoff. Right: PR-AUC against all 627,530,742 positions. One position in 17,200 is a site, and that rate is the floor a random ranking would score.*

| Alternative sites (Ensembl ∖ MANE) | Base | M2-S |
|---|---:|---:|
| Macro PR-AUC, against all background | 0.224 | **0.453** |
| Share found, each model at its own best-F1 threshold | 24.8% | **59.1%** |
| Per-gene top-k, k = that gene's alternative-site count | 41.9% | **65.9%** |

The gain is recall, not a looser cutoff. Across all annotated Ensembl sites both models sit at about **84% precision** at their own thresholds, while recall moves from 66% to 83%:

| All Ensembl sites | Base | M2-S |
|---|---:|---:|
| Macro PR-AUC | 0.731 | **0.845** |
| Precision at own best-F1 threshold | 0.84 | 0.84 |
| Recall at own best-F1 threshold | 0.66 | **0.83** |
| Best F1 | 0.739 | **0.831** |

So M2-S roughly doubles what the base model recovers from the annotation gap, at the same precision. It also leaves about four alternative sites in ten unfound, which is the honest shape of the result.

## 6. Reading these numbers correctly

**Do not score either model at 0.5.** Splice sites are under 0.5% of positions, so 0.5 is not a meaningful cutoff for a model calibrated to operate near 0.98. At a fixed 0.5 call, M2-S appears to find 90% of alternative sites against the base model's 17%, but it also returns 1,006,132 false positives against 13,163. Both halves of that comparison are artifacts of the wrong cutoff. Use PR-AUC, which needs no threshold, or each model's own best-F1 point.

**A PR-AUC below 0.5 is not a weak result here.** The floor is 0.00006. The alternative-site subset is also the pessimistic view by construction: it excludes every canonical site the model already handles, which makes the target two and a half times rarer than the full annotation while leaving all 627 million background positions in place.

**These models are not tissue-specific.** The junction and chromatin channels are summaries across tissues, so M2-S predicts whether a position is used as a splice site somewhere, not whether it is used in a particular tissue.

!!! note "The Lab UI scores against the same yardstick"
    The genome view takes its ground truth from the overlaid meta model's own training annotation, and labels every count with the truth set used. Scoring a model built to find non-MANE sites against MANE alone would count each success as an error. See [Reading the numbers](../../bio_lab/05_reading_the_numbers.md#which-yardstick).

## 7. What is open

- **Four in ten alternative sites are still missed** at the operating point. Where they sit, and whether they share a property, is not yet characterised.
- **Only the Ensembl definition has been measured.** "Alternative" could equally be drawn against GENCODE, which would change both the count and the [composition](m2_annotations.md) of the target set.
- **A base model trained with non-coding genes included** has not been tried. OpenSpliceAI supports it; see the [annotation supplement](m2_annotations.md).
- **Whether the evidence or the annotation does the work** is answered, with caveats, in [M2-S modality attribution](m2_ablation.md).
- **Variant effects do not inherit the gain.** Better site recognition has not translated into better pathogenicity ranking, for a structural reason set out in the variant analysis notes.

## Reproducing this

```bash
python examples/meta_layer/m2/01_evaluate_alternative_sites.py \
    --checkpoint output/meta_layer/m2s_v4_cleanannot/best.pt \
    --annotation-source ensembl \
    --cache-dir output/meta_layer/gene_cache_ensembl_cleanannot \
    --base-scores-dir data/ensembl/GRCh38/openspliceai_eval/precomputed
```

Paralog removal is on by default. The script reports the overall and alternative-site blocks separately, and each model's best-F1 threshold.
