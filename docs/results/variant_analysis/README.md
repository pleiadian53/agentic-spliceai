# Variant analysis results

A single changed nucleotide can destroy a splice site, weaken it, or create a new one nearby. This page reports how well the system scores such variants, on two public benchmarks, for the base model and for the two promoted meta models, M1-S and M2-S.

The short version: every model detects almost all of the splice-altering variants, the meta models rank pathogenic variants no better than the base model does, and M2-S names the kind of splicing change more often than the base model. The last result is the least firm of the three, and the page says why.

## What is being predicted

A variant is scored by running the model twice, once on the reference sequence and once on the sequence with the variant in it, and comparing the two.

![Three rows along the same stretch of sequence. Reference: one donor site scoring 0.95. Alternate, with one nucleotide changed: that site drops to 0.20 and a new one appears nearby at 0.60. Difference: minus 0.75 at the first site, a loss, and plus 0.60 at the second, a gain. A shaded window of 50 nucleotides either side of the variant contains both, and the variant's score is the largest change inside it, 0.75.](../../images/variant-delta-scoring.svg)

***Figure 1.** Scoring one variant, with made-up numbers. The model scores the reference and the alternate sequence, and the difference at each position says where a splice site is lost or gained. The variant's score is the largest change, of either kind and at either site type, within 50 nucleotides of the variant.*

Two things come out of this:

- **A score**, between 0 and 1: how much the variant changes splicing somewhere near it. This is what a ranking of variants uses.
- **A consequence**: a label for the kind of change, such as a destroyed donor, a shifted acceptor or a skipped exon. It is assigned by fixed rules from the pattern of losses and gains and the exons around them. The rules are the same whichever model produced the scores.

A meta model has one more input than the base model: the evidence channels (conservation, histone marks, accessibility, junction reads, RBP binding). These describe the locus, not the allele, so they are identical for the reference and the alternate sequence. Each benchmark was therefore run twice for each meta model, with the evidence channels on and with them off.

## Two benchmarks, two questions

| Benchmark | Variants | What the label is | The question it answers |
|---|---:|---|---|
| **ClinVar**, splice-filtered | 2,059: 1,581 pathogenic and 478 benign, each within 10 nucleotides of an annotated splice site and with at least one review star | a clinical judgement, pathogenic or benign | Does a higher score mean a variant is more likely to be pathogenic? |
| **MutSpliceDB** | 442, in 195 genes, each with a splicing effect seen in RNA sequencing of a sample that carries it | the observed effect: intron retention for 429, unrecorded for 13 | Is the variant detected, and is the kind of change named correctly? |

## Results

![Two panels with five rows each: the base model, M1-S with its evidence channels on and off, and M2-S with them on and off. Left, ClinVar ROC-AUC: 0.754, 0.748, 0.753, 0.750 and 0.746, all within 0.008 of each other. Right, the share of MutSpliceDB variants whose splicing consequence is named correctly: base 52 percent, M1-S 49 percent with evidence on and 80 percent with it off, M2-S 72 percent with it on and 68 percent with it off.](../../images/variant-benchmark-results.svg)

***Figure 2.** Left: ranking ClinVar variants by score. All five rows are within 0.008 of each other. Right: how often the consequence assigned from each model's scores agrees with the effect recorded in MutSpliceDB.*

### ClinVar: the meta models tie the base model

| Model | Evidence channels | ROC-AUC | PR-AUC |
|---|---|---:|---:|
| Base model | | 0.754 | 0.924 |
| M1-S | on | 0.748 | 0.923 |
| M1-S | off | 0.753 | 0.920 |
| M2-S | on | 0.750 | 0.919 |
| M2-S | off | 0.746 | 0.918 |

ROC-AUC is the chance that a randomly chosen pathogenic variant scores above a randomly chosen benign one, so 0.5 is chance and 1 is perfect. The five values are the same result. Refining the base model with evidence does not help rank variants by pathogenicity.

Two things explain it. The evidence channels are the same for both alleles, so they cannot tell one allele from the other; what differs between the alleles is the sequence, and the base model already reads that. And the label is clinical, not a measurement of splicing: a variant can be pathogenic for a reason that has nothing to do with splicing, and no splice model can see that.

!!! info "Read the PR-AUC against its floor"
    A model that ranks at random gets a PR-AUC equal to the share of positives, and here 76.8% of the variants are pathogenic. So 0.92 stands on a floor of 0.77, not on a floor near zero as in the [splice-site results](../meta_layer/README.md).

### MutSpliceDB: nearly every variant is detected

The share of the 442 variants whose score reaches a threshold:

| Score at least | Base model | M1-S, evidence on | M1-S, evidence off | M2-S, evidence on | M2-S, evidence off |
|---|---:|---:|---:|---:|---:|
| 0.2 | 93% | 93% | 93% | 95% | 95% |
| 0.5 | 87% | 89% | 89% | 86% | 85% |
| 0.8 | 74% | 73% | 85% | 47% | 43% |

At a threshold of 0.2, the permissive cutoff commonly used for "this variant affects splicing", all five detect 93 to 95% of the variants. The models differ at strict thresholds. M2-S gives smaller scores throughout (its median is 0.79, against 0.97 for the base model), so it loses variants when the bar is set at 0.8. Its scores should be thresholded lower than the base model's, not read on the same scale.

### MutSpliceDB: naming the consequence

| Model | Evidence channels | Consequence agrees with the recorded effect |
|---|---|---:|
| Base model | | 52% (231 of 442) |
| M1-S | on | 49% (218) |
| M1-S | off | 80% (352) |
| M2-S | on | 72% (317) |
| M2-S | off | 68% (302) |

M2-S agrees with the recorded effect more often than the base model does, with the evidence channels on or off. M1-S depends on the setting: below the base model with the channels on, and the best of all with them off.

**How much weight this carries.** Less than the other two results, for three reasons.

- **The benchmark has one class.** Of the 442 variants, 429 are recorded as intron retention and the other 13 have no recorded effect, which counts as a disagreement for every model. There is no second kind of effect to tell apart.
- **Agreement is counted generously.** For a variant recorded as intron retention, five labels count as agreeing: intron retention, a destroyed donor or acceptor, and a shifted donor or acceptor. In practice the main way to disagree is to call the change exon skipping, which the base model's scores lead to more often (176 times) than M2-S's do (84 times).
- **The label is sensitive to small changes in the scores.** Turning the evidence channels off changes M1-S's agreement from 49% to 80%, although the channels are the same for both alleles. They still shape each allele's scores before the two are compared, and that is enough to move a rule-based label across a boundary. Why this helps M1-S and slightly hurts M2-S has not been worked out.

## What limits this line of work

The models predict a change at every nucleotide. To train or test that properly needs variants for which the change in splicing has been measured, position by position and with a magnitude. Such data is scarce. ClinVar gives a clinical verdict with no splicing information at all. MutSpliceDB gives the right kind of observation, but for a few hundred variants, as a category and not a magnitude, and almost all in one category.

This is why development of the variant arm is paused, and why the work on splicing change moved to experiments in which a splicing regulator is knocked down, where splicing has been measured at scale in both states. The argument is made in full in [why a yes-or-no label cannot teach where splicing changes](../../meta_layer/discussion/01_variant_effects_and_the_label_gap.md).

The tie on ClinVar also says what kind of model is missing. M1-S and M2-S were trained to recognise splice sites, and scoring a variant with them means running them twice and subtracting; nothing in their training was about change. The model this result calls for is **M4V-S**, the member of the [M4 family](../../meta_layer/methods/07_m4_perturbation_response.md) that takes the variant as the cause and is trained on the change in splicing itself. It is named and not started, because it needs exactly the labels described above. The first member of the family, M4K-S, is being built on knockdown data, and M4V-S is meant to reuse its design.

## What is open

- **Why the evidence channels change the consequence label**, most of all for M1-S. Until this is understood, treat the consequence comparison as provisional.
- **A benchmark with more than one class of effect.** Exon skipping, cryptic exon inclusion and shifted sites each need enough validated variants to be scored on their own.
- **A pathogenicity model.** Ranking by clinical significance needs information that differs between variants and is not about splicing, such as allele frequency and gene constraint. A small classifier that combines these with the splice score is designed and not built; see the [roadmap](../../ROADMAP.md).

## Reproducing this

On a machine with a GPU, the whole set (two models, two benchmarks, evidence channels on and off):

```bash
bash examples/variant_analysis/ops_m4_benchmarks_pod.sh
```

One run at a time:

```bash
python examples/variant_analysis/03_clinvar_benchmark.py \
    --checkpoint output/meta_layer/m2s_v4_cleanannot/best.pt \
    --fasta data/mane/GRCh38/Homo_sapiens.GRCh38.dna.primary_assembly.fa \
    --clinvar data/clinvar/clinvar_splice_snvs.parquet \
    --score-radius 50 --output-dir output/m4_benchmarks/clinvar_m2s

python examples/variant_analysis/04_mutsplicedb_benchmark.py \
    --checkpoint output/meta_layer/m2s_v4_cleanannot/best.pt \
    --fasta data/mane/GRCh38/Homo_sapiens.GRCh38.dna.primary_assembly.fa \
    --mutsplicedb data/mutsplicedb/splice_sites_induced.tsv \
    --score-radius 50 --output-dir output/m4_benchmarks/mutsplicedb_m2s
```

Add `--no-multimodal` to turn the evidence channels off. Each run writes `benchmark_metrics.json`, which records the setting it was run with, and `delta_scores.json` with every variant's scores and labels. The base model is OpenSpliceAI on GRCh38, and all coordinates are GRCh38.

## Related

- [Variant effect analysis](../../applications/variant_analysis/README.md): the application, its scripts and its status
- [The Lab UI's variant page](../../bio_lab/06_variant_effect.md): score one variant and see the change along the sequence
- [Negative strand and variant effects](../../variant_analysis/negative_strand_and_variant_effects.md): strand and coordinate traps when scoring a variant
- [M3 results](../meta_layer/m3_novel.md): the same limit of locus-level evidence, met when ranking positions inside a gene
