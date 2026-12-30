# M1: does refining help where the base model is already strong?

Before asking a meta layer to find sites the base model misses ([M2](m2_alternative.md)) or sites no annotation records at all ([M3](m3_novel.md)), there is a prior question worth settling: **does the refinement do any harm on the sites the base model already handles?**

That is what M1 is for. It is the control experiment of the meta layer, and its value is mostly in what it rules out.

**Status:** `m1s.concat_fusion.cleanannot` is trained, evaluated and promoted.

*Related: [M2, annotated sites outside the reference transcript](m2_alternative.md) · [M3, sites in no annotation](m3_novel.md)*

---

## 1. What M1-S predicts

Exactly what the base model predicts: for every nucleotide, three probabilities, that it is a **donor** (an intron starts here), an **acceptor** (an intron ends here), or neither.

What differs is what it reads before answering. The base model sees DNA sequence. M1-S sees the base model's scores, the sequence, and nine channels of measured evidence at each position: conservation across species, two histone marks, two measures of chromatin accessibility, RNA-seq junction reads, and RNA-binding-protein occupancy.

Critically, **M1-S trains on the same annotation the base model did**, MANE. It is given no new label information, only new evidence. So M1 isolates one variable:

| | Labels | Inputs |
|---|---|---|
| Base model (OpenSpliceAI) | MANE | sequence |
| **M1-S** | **MANE** | sequence, base scores, nine evidence channels |
| [M2-S](m2_alternative.md) | Ensembl | sequence, base scores, nine evidence channels |

M1 asks what the evidence buys. M2 changes the labels as well, which is why it is a separate model rather than a retrained M1.

## 2. How the result is measured

**The pool.** Every nucleotide of 5,459 held-out genes, which is 365,113,565 positions. Test genes sit on chromosomes 1, 3, 5, 7 and 9, which the model never trained on, and genes with close sequence relatives in the training set are removed.

**The target.** The MANE donor and acceptor sites in those genes: 53,894 donors and 53,888 acceptors. Everything else is background.

**The floor.** Sites are about **one position in 6,800**, so a model ranking positions at random would score a PR-AUC near 0.00015. ([Why that is the floor](../../workflows/meta_layer/06_evaluation.md).)

**The operating point.** Each model is scored at its own best-F1 threshold, 0.44 for the base model and 0.99 for M1-S, because the two produce differently shaped score distributions and one shared cutoff would flatter whichever it happened to suit.

## 3. The result

![Two panels. Left: macro PR-AUC rises from 0.982 to 0.991 against a ceiling of 1.0. Right: at each model's own best-F1 threshold, false calls fall from 4,672 to 3,092 and missed sites fall from 5,556 to 2,787](../../images/m1-canonical-errors.svg)

***Figure 1.** M1-S against the base model on canonical sites, on 5,459 held-out genes. Left: PR-AUC rises from 0.982 to 0.991. The base model already solves most of this task, so little headroom is left. Right: with each model at its own best threshold, about half the missed sites are recovered and there are fewer false calls.*

| Canonical sites (MANE) | Base | M1-S |
|---|---:|---:|
| Macro PR-AUC | 0.982 | **0.991** |
| Best F1 | 0.952 | **0.973** |
| False calls at own best-F1 threshold | 4,672 | **3,092** |
| Missed sites at own best-F1 threshold | 5,556 | **2,787** |
| Per-gene top-k, k = that gene's site count | 95.4% | **97.6%** |

Three things to take from this.

**The task is near saturation.** The base model already scores 0.982. There is not much room above it, and a tenth of a PR-AUC point is not an interesting claim on its own.

**The refinement does no harm, which is the point of running it.** A meta layer that improved alternative sites while quietly degrading canonical ones would be a bad trade, and this is the experiment that would have caught it.

**The gain is easier to read as errors avoided.** Roughly half the missed sites come back, and false calls drop by a third, both while each model sits at its own best operating point. That is a better description of the benefit than the PR-AUC difference.

## 4. Reading these numbers correctly

**Do not score either model at 0.5.** Splice sites are well under 1% of positions, so 0.5 is not a meaningful cutoff for a model calibrated to operate near 0.99. Error counts at a fixed 0.5 call are not comparable between these two models.

**Near-ceiling PR-AUC hides the remaining work.** 0.991 still leaves thousands of errors across the genome, because the denominator is enormous. On a task with 365 million positions, "almost perfect" and "several thousand mistakes" are the same statement.

**This result says nothing about alternative or novel sites.** M1-S is trained on MANE, so sites outside the MANE transcript are out of distribution for it. Refining a model with the annotation that created a blind spot does not close the blind spot, which is exactly why [M2](m2_alternative.md) exists.

## 5. What is open

- **Which evidence channel carries the refinement** has not been measured for M1 on the current evaluation protocol. The equivalent study for M2-S is on the [modality attribution page](m2_ablation.md), and its conclusion should not be assumed to transfer, since the tasks differ.
- **A tabular baseline exists** (`M1-P`, an XGBoost model over a per-position feature table) and is useful for feature-importance work. It is evaluated on sampled positions under a different protocol, so its numbers are not comparable with the table above. They are on [their own page](m1p_tabular_baseline.md), which uses the model to ask which kinds of evidence matter.

## Reproducing this

```bash
python examples/meta_layer/shared/02_evaluate_sequence_model.py \
    --checkpoint output/meta_layer/m1s_v4_cleanannot/best.pt \
    --cache-dir <path to the MANE test cache> \
    --sweep-thresholds --device cuda
```

Building the test cache from scratch needs the bigWig evidence cache and takes a few GPU hours; `--build-cache --bigwig-cache <dir>` does it.
