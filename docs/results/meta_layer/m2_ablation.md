# What carries the M2 result: evidence, or the broader annotation?

[M2-S](m2_alternative.md) roughly doubles what the base model recovers from the annotation gap. Two different explanations would both produce that:

1. **The evidence.** M2-S reads nine channels of measured biology that the base model cannot see.
2. **The annotation.** M2-S trains on Ensembl, where alternative sites are positive examples, while the base model trained on MANE, where they were negatives.

Both are true changes, and a result that came entirely from the second would be much less interesting: it would mean the meta layer is a relabelling exercise rather than an evidence-fusion one.

This page separates them, as far as a single trained checkpoint allows.

**Status:** measured on three configurations of the promoted checkpoint. The method has a real limitation, set out in section 2, which changes how the result should be read.

*Supplement to [M2, alternative splice sites](m2_alternative.md). See also [which annotations cover what](m2_annotations.md) · [M3, where the same channels behave differently](m3_novel.md)*

---

## 1. The experiment

Hold the trained model and its annotation exposure completely fixed. Then, at prediction time, replace a group of evidence channels with zeros and re-score the whole held-out set.

If the annotation alone were doing the work, blanking the evidence would cost little: the model would still be the one trained on Ensembl labels. If the evidence is doing the work, blanking it should hurt.

Everything is scored on the same pool as the main M2 result: 14,724 held-out genes, 627,642,681 positions, PR-AUC per class over every position.

## 2. What zeroing actually asks

This is the part that decides how to read everything below.

![Three columns showing the same position under three conditions: the full model reading measured values, the same channels set to zero at inference which the model reads as a confident report of no support, and a model retrained without the channels which never receives them at all](../../images/m2-zeroing-a-channel.svg)

***Figure 1.** The same position under three conditions. Zeroing a channel at inference (condition 2) answers whether the trained model leans on that evidence. Training without it (condition 3) would answer whether a model could do without it. A zeroed channel is a confident false report, not a missing input, which is why the zeroed model can score below the base model it refines.*

The feature extractor deliberately keeps **"measured zero" distinct from "could not fetch"** (the `strict_channels` setting), precisely so that a failed data read cannot masquerade as a real measurement. The consequence here is that a zeroed channel is not a neutral or missing input. It is a confident assertion that there is no conservation, no RNA-seq support and no accessible chromatin at this position, and the model learned during training to read that as evidence *against* a splice site.

So the experiment answers **"does the trained model lean on this evidence?"** It does not answer **"could a model trained without this evidence have done as well?"** Only a retrain answers that, and it has not been run.

Keep this in hand for section 3, where the ablated model scores below the base model it refines. That is not a claim that the architecture is harmful.

## 3. The result

| Configuration | donor PR-AUC | acceptor PR-AUC |
|---|---:|---:|
| **Full model**, all nine channels | **0.844** | **0.845** |
| All evidence channels zeroed | 0.719 | 0.719 |
| Junction channels zeroed, other seven intact | 0.720 | 0.715 |
| *Base model, for reference* | *0.734* | *0.727* |

Two findings, one of which is sharper than it used to be.

### The evidence carries the lift entirely

Blank the evidence and the model does not fall back to its base model's level. It falls slightly below it.

So the advantage over the base model is not divisible into "some from evidence, some from sequence and architecture". With the evidence gone there is no advantage left to divide. The annotation-alone explanation is ruled out for this checkpoint: training on Ensembl labels is not, by itself, what produces the result.

What this cannot tell you is how much the architecture would contribute on its own, because condition 3 in the figure was never run.

### Junction reads account for the same drop as all nine channels

Zeroing only the two RNA-seq junction channels costs about as much as zeroing everything. On acceptors it costs slightly more.

At this precision the two ablations are not distinguishable, so the honest statement is that **the lift rides on RNA-seq evidence that splicing actually occurs at a position**, not on nine fused modalities.

The acceptor ordering, where removing one channel group hurts marginally more than removing all of them, is worth a moment. Blanking junction alone leaves the other seven channels reporting ordinary values beside a flat declaration of no RNA-seq support, a combination that never occurred in training. Blanking everything is at least internally consistent. Neither is a model trained without the channel.

Junction support is RNA-seq split-read evidence. It is **not** the training label, which is the Ensembl annotation, so this is not leakage. But it is the closest available signal to a direct observation of the event being predicted, and it is exactly why [M3](m3_novel.md) excludes these channels: there, junction support *is* the target.

## 4. Why single-channel ablation misleads

The four smaller channel groups, conservation, histone marks, chromatin accessibility and RBP binding, have not been measured on the current protocol. Under an earlier one each looked worthless individually while removing all of them together clearly was not, which is a general trap worth stating:

**Leave-one-out ablation systematically understates correlated features.** If conservation and chromatin carry overlapping information, dropping either alone is absorbed by the other, and both measure near zero. Dropping both removes what they share. A channel scoring zero on its own is evidence that it is not *uniquely* necessary, not that it is useless.

Ranking modalities by single-channel ablation alone would have concluded that eight of nine channels contribute nothing.

Re-measuring those four groups is `ABLATION=all bash examples/meta_layer/shared/ops_reeval_exact_prauc_pod.sh`, about 3.5 GPU hours.

## 5. What is open

- **The retrain.** The question "could an evidence-free model trained on Ensembl have competed?" needs condition 3, which is the only way to attribute anything to the architecture.
- **The four smaller channel groups** on the current protocol.
- **Do not generalise to other tasks.** Modality importance is task-specific. M3 finds these same channels add almost nothing to genome-wide novel-site ranking, for a reason worth reading: they carry [locus-level, not position-level](m3_novel.md) information. Ablate the variant you intend to make claims about.

## Reproducing this

```bash
python examples/meta_layer/shared/02_evaluate_sequence_model.py \
    --checkpoint output/meta_layer/m2s_v4_cleanannot/best.pt \
    --cache-dir output/meta_layer/gene_cache_ensembl_cleanannot/test \
    --annotation-source ensembl --device cuda \
    --zero-channels junction_log1p junction_has_support
```

`--zero-channels all` blanks every evidence channel; omitting the flag gives the full model.
