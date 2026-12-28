# M2-S Modality Attribution — which signals carry the lift

**Question:** the M2-S alternative-site result is real, but *what produces it?* The multimodal evidence, or simply training on a richer annotation than the base model saw? This page answers that by zeroing channel groups at inference on the promoted checkpoint and measuring what the model loses.

!!! abstract "Protocol"
    **Model:** `m2s.concat_fusion.cleanannot` · **Set:** 14,724 held-out genes, 627,642,681 positions · **Method:** inference-time channel zeroing ([workflow](../../workflows/ablation/README.md)) · **Metric:** per-class PR-AUC over every position, which is threshold-free. Macro PR-AUC is the mean of donor and acceptor.

!!! warning "Three configurations are on the exact metric; four are not"
    PR-AUC used to be computed on a 1% sample of background positions, which inflated every value on this page. The December 2026 rerun covered the full model, all evidence zeroed, and junction support zeroed. The four smaller channel groups have not been rerun; their figures are kept in a separate table below and are not comparable with the exact ones.

---

## Results on the exact metric

| Configuration | donor PR-AUC | Δ vs full | Δ vs base | acceptor PR-AUC | Δ vs full | Δ vs base |
|---|---:|---:|---:|---:|---:|---:|
| **Full model** (9 channels) | **0.8437** | — | +0.1094 | **0.8453** | — | +0.1182 |
| **ALL multimodal zeroed** | 0.7185 | −0.1252 | **−0.0158** | 0.7192 | −0.1261 | **−0.0079** |
| **Junction support zeroed** | 0.7196 | −0.1241 | **−0.0147** | 0.7149 | −0.1304 | **−0.0122** |
| *Base model (OpenSpliceAI)* | *0.7343* | | | *0.7271* | | |

Source: `output/meta_layer/reeval_exact_prauc_2026-12/m2s_ablation/`.

---

## Three findings

### 1. The lift depends entirely on the evidence channels

The base model reaches donor PR-AUC 0.7343 and M2-S reaches 0.8437, a lift of +0.1094. Zero the evidence channels at inference and the model drops to 0.7185, which is **below the base model it was built on**.

The earlier version of this page reported that 79% of the lift came from evidence and 21% from sequence context and the architecture. That decomposition is no longer available, and not because the ranking changed. A share calculation needs the ablated model to land somewhere between the base model and the full model. Here it lands underneath, so there is no remainder to attribute and no percentage to quote.

This bears on the fair-comparison objection. M2-S trains on Ensembl while the base model trained on MANE, so it is reasonable to ask whether the advantage is just annotation exposure. Holding the trained model and its annotation exposure fixed, the entire advantage disappears when the evidence channels are blanked. The evidence is doing the work, not the annotation alone.

What this does **not** establish is that sequence context and the architecture contribute nothing. See the interpretation note below, which matters more now that the ablated model falls below baseline.

### 2. Junction support accounts for essentially all of it

Zeroing the two RNA-seq junction channels costs 0.1241 on donors, against 0.1252 for zeroing all nine. On acceptors, zeroing junction alone costs 0.1304, slightly *more* than zeroing everything at 0.1261.

At this measurement precision the two ablations are indistinguishable. **Removing one channel group removes the same thing as removing all of them.**

The acceptor ordering is worth a moment, because an inconsistent state is easier to misread than an empty one. With junction blanked and the other seven channels left intact, the model receives a mixture that never occurred in training: ordinary conservation and chromatin values alongside a flat declaration of no RNA-seq support. Blanking everything is at least internally consistent. Neither configuration is a model trained without the channel, which is the recurring caveat on this page.

Junction support is RNA-seq split-read evidence. It is **not** the training label, which is the Ensembl annotation, so this is not leakage. It is, however, the closest available signal to a direct observation of the event being predicted, and it is exactly why the M3 novel-site model [excludes these channels](m3_novel.md); there, junction support *is* the target. The honest statement is narrower than "nine fused modalities": for alternative-site recovery, the win is RNA-seq evidence that splicing occurs at a position.

### 3. Channel redundancy has not been re-measured

On the earlier metric, the four smaller groups each measured near zero individually while removing all nine cost more than their sum, which pointed to shared signal across conservation, chromatin and epigenetic marks.

The exact rerun covered only the full model and the two configurations above, so that comparison cannot be made again from current data. The figures below are the earlier metric and are listed for ranking only.

| Zeroed (earlier metric, not rerun) | donor PR-AUC | acceptor PR-AUC |
|---|---:|---:|
| epigenetic | 0.9817 | 0.9801 |
| conservation | 0.9821 | 0.9801 |
| chromatin accessibility | 0.9821 | 0.9805 |
| RBP binding | 0.9822 | 0.9805 |
| *full model, earlier metric* | *0.9821* | *0.9805* |

The methodological point they illustrate still stands and is worth keeping: **leave-one-out ablation systematically understates correlated features.** A channel measuring zero on its own is not evidence that it is worthless, only that it is not uniquely necessary. Ranking modalities by single-channel ablation alone would have concluded that eight of nine channels contribute nothing.

Rerunning the four groups on the exact metric is `ABLATION=all bash examples/meta_layer/shared/ops_reeval_exact_prauc_pod.sh`, about 3.5 further GPU hours.

---

## Reading these numbers correctly

**Zeroing measures dependence, not necessity, and a blank channel is not a missing channel.** The extractor distinguishes "measured zero" from "could not fetch" by design (`strict_channels`), so a zeroed channel is not a neutral input. It tells the model there is no conservation, no RNA-seq support and no chromatin signal anywhere, which the model learned during training to read as evidence against a site. That is why the ablated model can score below the base model: it is not a sequence-only model, it is a model acting on a confident and false report. The experiment that would attribute the remainder is a **retrain** without the channels, which this protocol cannot substitute for. See `m1/03_modality_ablation.py` and the [ablation workflow](../../workflows/ablation/README.md).

!!! warning "Do not quote the FN/FP counts from these result files"
    The stored JSONs report error counts at a fixed 0.5 threshold, where M2-S records 7,222 false negatives against the base model's 71,118, an apparent 89.8% reduction. At the same threshold its false positives are **1,006,348 against the base model's 13,163**. Splice sites are under 0.5% of positions, so 0.5 is not a meaningful operating point and that reduction is an artifact of it. Use PR-AUC, which is threshold-free, or each model's own F1-optimal point. See the [evaluation workflow](../../workflows/meta_layer/06_evaluation.md).

**Do not generalise to other variants.** Modality importance is task-specific. M3 finds multimodal channels add almost nothing to genome-wide novel-site ranking, while the M3-R candidate frame finds them strongly load-bearing. Ablate the variant you intend to make claims about.

---

## Related

- [M2 — Alternative Sites](m2_alternative.md) — the result this attributes
- [Ablation Studies](../../workflows/ablation/README.md) — how to reproduce it
- [M3 — Novel Sites](m3_novel.md) — where junction channels are excluded by design
