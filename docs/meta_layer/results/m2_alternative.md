# M2 — Alternative Splice Sites

**Task.** Recognize the **alternative** splice sites that the curated MANE annotation leaves out — defined as the set difference **Ensembl ∖ MANE**: competing donors/acceptors, minor isoforms, and tissue-specific sites. This is the regime where multimodal refinement produces its largest, most clear-cut win.

**Bottom line:** the promoted **M2-S** roughly doubles what the base model does on alternative sites. Scored against every background position, alternative-site PR-AUC rises from **0.224 to 0.453**, and with each model at its own best-F1 threshold the share of alternative sites found rises from **25% to 59%**. Across all Ensembl sites, PR-AUC rises from **0.731 to 0.845** at level precision.

!!! warning "Corrected 2026-12: earlier figures on this page were overstated"
    This page used to report alternative-site PR-AUC as 0.911 → 0.990. That evaluation scored the alternative sites without background positions, so there were almost no negatives to rank against, and other PR-AUCs used a 1% background sample. The evaluator now counts every position (627,642,681 here), and macro PR-AUC is the mean of donor and acceptor only. The model, weights and test genes are unchanged; only the measurement is. The gain is real and smaller than first reported, and alternative sites remain a hard target: at its best-F1 threshold M2-S still misses about four in ten.

---

## Why M2 exists: the OOD problem

M1-S is trained on MANE, so alternative (non-MANE) sites are **out-of-distribution** for it. Evaluated there, the first M1-S blend actually scored *below the base model* — Ensembl-alt PR-AUC **0.704** vs base **0.749** — a genuine OOD regression. The v2 logit-blend fixed the regression (**0.775**), but 0.775 is still far from usable: a MANE-only model, however well blended, cannot recognize sites its training annotation never contained.

That motivated training a model directly on the broader Ensembl annotation — **M2-S**. The full narrative is in [`ood_generalization.md`](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m2/ood_generalization.md).

---

## Current results (v4)

Model `m2s_v4_cleanannot` — same architecture as M1-S, trained on Ensembl labels ([Workflow Stage 5](../../workflows/meta_layer/05_training_m2s.md)) and evaluated with the dedicated alternative-site protocol ([Stage 6](../../workflows/meta_layer/06_evaluation.md#m2-s-alternative-sites-the-metric-that-matters-for-m2)).

**Alternative sites** (Ensembl ∖ MANE; 70,923 alt sites / 14,724 genes, paralog-cleaned):

| | Base (OpenSpliceAI) | M2-S (v4) |
|-|---------------------|-----------|
| Alt-site macro PR-AUC, against all background | 0.224 | **0.453** |
| Donor / acceptor PR-AUC | 0.237 / 0.212 | 0.437 / 0.469 |
| Alt sites found at the model's own best-F1 threshold | 24.8% | **59.1%** |
| Top-k recall, k = number of true sites per gene | 0.419 | **0.659** |

Sites shared with MANE are left out of this table, so it measures alternative sites only. The base model ranks them poorly because it was never trained on them; M2-S ranks them about twice as well, and still leaves a large share unfound.

On the **overall** Ensembl test set, each model scored at its own F1-optimal threshold:

| | Base (OpenSpliceAI) | M2-S (v4) |
|-|---------------------|-----------|
| Macro PR-AUC | 0.731 | **0.845** |
| Its own F1-optimal threshold | 0.23 | 0.98 |
| Precision / recall | 0.842 / 0.658 | 0.835 / **0.828** |
| Macro F1 | 0.739 | **0.831** |
| FP / FN | 22,545 / 62,507 | 30,012 / **31,440** |

Precision is level and recall rises from 0.66 to 0.83, so M2-S halves the missed sites for a modest rise in false positives. The thresholds differ by 4x, which is why quoting either model at the other's cutoff is misleading.

!!! note "The Lab UI now uses the same yardstick"
    Both numbers above are scored on Ensembl, never on MANE — scoring a model built to find non-MANE sites against MANE alone counts every success as an error. Until 2026-08-10 the genome view did exactly that, because it took ground truth from the *base* model's annotation. It now resolves to the overlaid meta model's training annotation and labels every count with the truth set used, so the page and this table agree. See [Reading the numbers](../../bio_lab/05_reading_the_numbers.md#which-yardstick).

!!! warning "Alternative-site recovery is a discovery-mode tradeoff"
    At a fixed argmax threshold M2-S calls 90% of alternative sites against the base model's 17%, a figure this page used to lead with. It is a true count and a misleading one: at argmax M2-S also makes about a million false calls (1,006,348 against 13,163 for base), because argmax sits near 0.5 and M2-S is calibrated to operate near 0.98. Judge it by PR-AUC and by precision and recall at each model's own F1-optimal point (above), not by argmax counts.

!!! note "Corrected 2026-08"
    An earlier version quoted **precision 0.97 / recall 0.94 / F1 0.956 at threshold 0.65** here. Those came from a sweep whose negatives are 1%-subsampled, which inflates precision and pulls the apparent optimum down. See the [M1-S page](m1_canonical.md) for the mechanism. Recall-side numbers (the 17% → 90% headline, the FN reduction) were never affected.

**Cross-annotation check (GENCODE).** An earlier run on GENCODE ∖ MANE showed the same direction of effect (M2-S 0.907; M1-S v2 0.728 against base 0.637). Those figures predate the exact metric and have not been rerun, so read them as direction only.

**Modality contribution.** The lift comes from the evidence channels, and junction support carries it. With every evidence channel zeroed, M2-S scores 0.719 on all Ensembl sites, slightly below the base model's 0.731; zeroing the two junction channels alone gives 0.717. The full model's 0.845 is therefore the evidence at work, not the retrained sequence pathway.

---

## Version history

The PR-AUC and recall columns are on the earlier metric (no background for PR-AUC, argmax for recall). They are kept to show the order of the versions and are not comparable with the tables above. Only v4 has been rerun on the exact metric.

| Version | Alt-site PR-AUC (earlier metric) | Alt-site recall at argmax | Notes |
|---------|-----------------|-----------------|-------|
| v1 | 0.967 | ~59% | first Ensembl-trained model |
| v2 | 0.9665 | ~66% | learned blend (α = 0.665) |
| **v4 (`cleanannot`)** | 0.990 | ~90% | **current promoted model**; exact metric: 0.453 against background, 59% found at best-F1 |

!!! note "Reconciling older numbers"
    Earlier docs report the v1/v2 alternative-site result two ways (recall ~59% vs ~66%) because one table predates the v2 retrain. Both are **superseded** by v4 — treat the v4 row above as authoritative and the earlier figures as historical context only.

---

## Takeaways

- Alternative-site recognition is where the meta layer adds the most over the base model: alternative-site PR-AUC 0.224 → 0.453, and the share found at each model's best-F1 threshold 25% → 59%. It is also far from solved.
- The win comes from **what goes in, not from the fusion architecture**: the broader training annotation (Ensembl) and the evidence channels. M2-S shares M1-S's design. The architecture-search post-mortem ([`m2/architecture_and_inductive_bias_lessons.md`](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m2/architecture_and_inductive_bias_lessons.md)) reached the same conclusion: leverage is upstream in features and labels, not in fusion.
- Junction evidence carries the multimodal signal, consistent with M1, and a useful contrast with [M3](m3_novel.md), where junction is deliberately withheld as the prediction target. On the exact metric, blanking the junction channels at inference removes the entire lift over the base model. See [M2-S Modality Attribution](m2_ablation.md) for what that does and does not establish.
