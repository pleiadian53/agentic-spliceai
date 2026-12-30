# M3: finding splice sites that no annotation records

[M1](m1_canonical.md) and [M2](m2_alternative.md) both predict sites that some database already lists. M3 drops that support.

A **novel** splice site is one absent from every annotation, MANE, Ensembl, GENCODE and RefSeq alike, yet genuinely used: visible in long-read sequencing, or activated in disease. These are the sites that matter most clinically and the only ones with no label to train on.

That absence shapes everything about the model and, especially, about how it is scored.

**Status:** `m3s.concat_fusion.cleanannot`, referred to below as M3-v1, is the research deliverable. It is the only meta model that beats the base model on independent novel-site evidence. Two further lines, M3-anchor and M3-R, are reported here because what they establish is worth knowing; neither is promoted.

*Related: [M1, canonical](m1_canonical.md) · [M2, annotated but outside the reference](m2_alternative.md) · [what the evidence channels do for M2](m2_ablation.md)*

---

## 1. What M3-S predicts, and the trap in its labels

The output is the same as every other meta model: three probabilities per nucleotide.

The training labels are the problem. A novel site has no annotation entry by definition, so the only available signal that one exists is **RNA-seq junction evidence**: reads that split across the position.

That creates a circularity risk, and the design answers it directly:

| | M1-S and M2-S | **M3-S** |
|---|---|---|
| Junction reads are | an input channel | **the training label** |
| Evidence channels | nine | **seven** |

If M3 received junction reads as an input it could copy its own label and learn nothing. So the two junction channels are removed from its inputs. Annotated sites are masked out of the loss, and novelty is decided afterwards by checking predictions against the annotations.

## 2. Why scoring is the hard part

Score a novel-site model against the annotation it trained on and you mostly measure how well it reproduces its own labels. In-distribution, M3-v1's validation PR-AUC is only about 0.30, a number which, as the team note put it, tells you training ran and nothing else.

![Two routes to scoring. The circular route trains and scores on the same annotation and measures label reproduction. The anti-circular route scores against independently collected long-read junctions and curated disease sites, with every annotated position subtracted first](../../images/m3-anticircular-truth.svg)

***Figure 1.** Two ways to score a discovery model. Scoring it against the annotation it was trained from measures how well it reproduces its labels. Scoring it against evidence collected separately, with every annotated position removed first, measures discovery. The two truth sets are described below the comparison.*

Two independent truth sets, both on held-out chromosomes 1, 3, 5, 7 and 9, across 4,956 genes:

- **D1**, breadth: 131,820 novel junctions observed by long-read sequencing, spread over 9,394 gene-and-site-type units. A high-confidence subset seen in two or more biosamples holds 53,956 sites.
- **D2**, disease relevance: 171 curated cryptic sites. In practice these are **SF3B1 cryptic acceptors**, so results on D2 are an SF3B1 result rather than a general disease-cryptic one.

**The metric is per-gene precision@k and recall@k.** Within one gene, can the model rank the real novel site above the decoys? That within-gene framing turns out to be the crux of section 5.

## 3. The result: M3-v1 is the best novel-site ranker

| D1, independent long-read truth | P@5 | R@20 |
|---|---:|---:|
| Base model | 0.277 | 0.315 |
| M1-S | 0.228 | 0.256 |
| M2-S | 0.258 | 0.308 |
| **M3-v1** | **0.335** | **0.367** |

Two things stand out.

**M1-S and M2-S are worse than the base model here.** A refiner tuned for canonical or annotated-alternative sites is the wrong instrument for discovery, which is why M3 is a separate model rather than a threshold change on M2.

**The multimodal channels barely matter.** M3-v1 beats its own evidence-zeroed variant by only 0.016 on D1 (0.335 against 0.319), and on D2 the zeroed variant is slightly *better*. Most of M3-v1's advantage comes from the learned recalibration, not from the evidence. That is the opposite of the [M2 finding](m2_ablation.md), and section 5 explains why.

On D2, M3-v1 reaches R@20 of 0.791 against the base model's 0.506. Read it as SF3B1: these are cryptic acceptors a median 17 nucleotides from a canonical one. Performance on TDP-43-style cryptic exons, which sit deep inside introns, is not measured by D2.

!!! tip "See the ranking itself"
    The Lab UI renders this per gene. Run `python -m server.bio.app` and open `/novel/TPR` for a gene's top candidate unannotated sites, each with the base model's score and rank beside M3's, the splice dinucleotide, and independent evidence badges. Serving is restricted to the held-out chromosomes, so every inspectable gene is one M3 never trained on.

## 4. Cleaner labels did not help

M3-v1 trains on all 154,113 pooled positives, with long-read-confirmed ones weighted twice. Only about half are confirmed, so the natural hypothesis was that the unconfirmed half is noise and is the ceiling.

Retraining on the 77,879 confirmed positives only, same architecture and schedule, tests it directly.

| | D1 P@5 | D1 R@20 | D2 R@20 |
|---|---:|---:|---:|
| M3-v1, all positives | **0.335** | **0.367** | **0.791** |
| Confirmed-only retrain | 0.327 | 0.343 | 0.779 |

Slightly worse everywhere, so the hypothesis is refuted. Dropping the unconfirmed positives lost signal rather than removing noise. Label noise was not the ceiling, which points the remaining leverage away from labels and towards features.

## 5. The most useful result on this page is a negative

M3-R reframed discovery as **candidate refinement**: let the base model propose candidates, then train a classifier to rerank each one as real site or artifact from the evidence channels. Negatives were sampled to match the positives' base-score distribution, so the base score could not be the discriminator and the evidence had to earn its keep.

**It trained beautifully.** AUC 0.88 on held-out chromosomes. The base scores alone separated real sites from artifacts at only 0.54, as the matching intended, and 82% of the feature importance came from the evidence channels. By every training-time signal, the reframe worked.

**On the anti-circular test it tied the base model**, to within about 0.002 in precision@k on every truth set and every k.

Decomposing the AUC resolves the contradiction:

| AUC | Base | M3-R |
|---|---:|---:|
| Pooled across all candidates | 0.578 | **0.677** |
| Within-gene, averaged per gene | 0.595 | 0.582 |

![Two genes, each with five candidate positions. The model correctly ranks the gene that contains a real site above the one that does not, but inside that gene the five candidates all carry nearly the same evidence values, so it cannot pick the real position](../../images/m3-within-vs-between-gene.svg)

***Figure 2.** Two different skills. Left: ranking genes, where the candidate model is right about which locus holds a novel site. Right: ranking positions inside one gene, where it does no better than the base model. Per-gene precision@k rewards only the second skill, so the first gain is invisible to it. The evidence channels carry locus-level information, and discovery needs position-level information.*

**M3-R's entire advantage is between genes, not within them.** It learned which *locus* is the kind of place cryptic sites occur, not which *base* inside that locus is the site.

The cause is physical rather than statistical. Conservation, chromatin, accessibility and binding tracks are measured over windows far wider than the spacing between candidate positions in a gene, so they are nearly constant across all of them. They carry locus-level information. Discovery needs position-level information.

This single finding unifies three earlier observations that had looked unrelated: M3-v1's tiny multimodal gain, the evidence channels slightly *hurting* on D2, and M3-R's train-0.88 to eval-tie gap. All three are the same phenomenon.

It also explains why the same channels are load-bearing for [M2](m2_ablation.md) and nearly useless here. Recognising an annotated alternative site is partly a question about what kind of locus this is. Finding an unannotated one is not.

**Not wasted.** The pooled AUC of 0.675 is reusable as locus-level triage, ranking which genes to search. And it sets the direction for what comes next: evidence that varies base to base.

## 6. A targeted exception: folding disease anchors in

M3-anchor adds curated disease sites as training positives, under a governed budget: the anchors occupy a fixed 5% of positive-loss mass rather than a flat multiplier. A flat 5x would have been about 1.2% of the signal, too quiet to register. The TDP-43 sites are masked rather than positivized, so they stay honest held-out probes.

| | D1 P@5 | D2 R@20 |
|---|---:|---:|
| M3-v1 | 0.335 | 0.791 |
| **M3-anchor** | 0.333 | **0.859** |

Held-out SF3B1 ranking improves with no measurable cost to general recall, on a chromosome set disjoint from the training anchors. The recognizer learned a transferable SF3B1 cryptic-acceptor pattern.

Transfer to a *different* mechanism is weaker. Of the three masked ALS cryptic sites, two improve their within-gene rank and one regresses, consistent with SF3B1 branch-point shifts and TDP-43 de-repression being different biology.

Not promoted: this rests on a single chromosome split, and a chromosome-fold cross-validation would tighten the estimate first.

## 7. What is open

- **Position-level evidence** is the identified lever, since the current channels are locus-level by construction. Candidates include foundation-model scalars and local junction counts.
- **Perturbation-conditioned prediction** is the other route, and the subject of M4: a site that is silent until a regulator is removed cannot be found from a healthy-tissue snapshot.
- **The ALS cryptic sites remain weakly ranked.** M2-S raises the UNC13A cryptic donor from near zero to about 0.51, which is real movement but still well below its operating threshold of 0.98, so the site is not called.
- **D2 is small and single-mechanism.** A broader disease truth set would make section 6 much stronger.

## Reproducing this

```bash
python examples/meta_layer/m3/01_evaluate_m3_novel.py --mode eval \
    --cache-dir output/meta_layer/m3_eval_d1/gene_cache \
    --models base,M3-v1
```

This scores both truth sets and writes `m3_eval_summary.md`. It needs an evaluation cache, which is built once; [Stage 11 of the workflow](../../workflows/meta_layer/11_m3_evaluation.md) has the full sequence. Novel-site ranking uses its own evaluation path, separate from the PR-AUC evaluator the other pages use.
