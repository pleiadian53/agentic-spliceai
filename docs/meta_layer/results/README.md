# Meta-Layer Results & Findings

A single, reconciled view of how the meta-layer models perform — what each one is measured against, its current headline numbers, and the finding it establishes. Each model has its own page; this index is the cross-model summary and the guide to reading the numbers correctly.

!!! info "How this relates to the workflow series"
    The [Meta-Layer MLOps Workflow](../../workflows/meta_layer/README.md) tells you *how* to produce and evaluate these models. This series tells you *what came out* — the evaluated results and the conclusions drawn from them. Where a number depends on a protocol, the model page links back to the relevant workflow stage.

---

## Cross-model summary

Current, promoted models. All splice tasks are severely class-imbalanced, so the headline metric is **PR-AUC** (and, for the discovery tasks, **precision@k / recall@k per gene**), never accuracy alone. "vs base" is the improvement over the OpenSpliceAI base model on the same evaluation.

| Model | Task | Evaluation | Headline (current) | vs base |
|-------|------|-----------|--------------------|---------|
| [M1-P](m1_canonical.md#m1-p-position-level-baseline) | Canonical, position-level (XGBoost) | SpliceAI holdout | PR-AUC donor 0.9986 / acceptor 0.9972 | FN −62%, FP −68% |
| [M1-S](m1_canonical.md#m1-s-sequence-model-current) | Canonical, sequence CNN | SpliceAI holdout (MANE), every position | macro PR-AUC **0.991** | 0.982 → 0.991; at best-F1, FP 4,672 → 3,092 and FN 5,556 → 2,787 |
| [M2-S](m2_alternative.md#current-results-v4) | Alternative sites (Ensembl ∖ MANE) | Eval-Ensembl-Alt, against all background | alt-site PR-AUC **0.453**; **59%** found at best-F1 | 0.224 → 0.453; found 25% → 59%. All Ensembl sites: 0.731 → 0.845 |
| [M3-S (v1)](m3_novel.md#m3-s-m3-v1-the-novel-site-ranker) | Novel sites (junction-supported) | anti-circular D1 / D2 | D1 P@5 **0.335**, D2 R@20 **0.79** | beats base (0.277 / 0.51) |
| [M3-anchor](m3_novel.md#m3-anchor-folding-disease-anchors-in-the-disease-cryptic-win) | Novel + disease anchors (budgeted fold) | anti-circular D1 / D2 | D2 R@20 **0.86** (SF3B1), D1 held | D2 0.79 → 0.86 over M3-v1 |
| [M3-R](m3_novel.md#m3-r-the-candidate-refiner-milestone) | Candidate refiner (rerank) | anti-circular D1 / D2 | **ties base** (honest negative) | within-gene flat |
| [M4](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/README.md) | Perturbation-induced sites, per position (regulator knockdown) | planned: held-out regulators and held-out genes | no model result yet; the per-position labels are built for all 516 knockdown and control samples ([the label](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/position_level/01_usage_labels.md), [the model design](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/position_level/02_model_architecture.md)) | n/a: the base model has no perturbation input |

**The one-line story:** on the canonical task (M1) the base model is already strong and the meta layer removes about four in ten of its remaining errors; the alternative-site task (M2) is where multimodal refinement adds the most, roughly doubling what the base model finds while leaving much unfound; and the novel-site frontier (M3) is where a learned recognizer (M3-v1) helps but genome-averaged multimodal evidence, by itself, does not ([M3-R](m3_novel.md#m3-r-the-candidate-refiner-milestone)).

M4 has no row of numbers because its model is not trained yet. An earlier study at the event level, which predicted changes for pre-defined splicing events, is kept as a [parked baseline](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/event_level/README.md); its figures describe that study and are not M4's results.

!!! warning "M1-S and M2-S figures corrected 2026-12"
    PR-AUC is now computed over every position, where it used to use a 1% background sample (and, for alternative sites, no background), and macro PR-AUC is the mean of donor and acceptor only. The M1-S and M2-S rows above carry the exact values. The models are unchanged. The M1 and modality-attribution pages still show some figures on the earlier metric and say so at the top.

**Which signals earn that lift** is answered separately by [M2-S Modality Attribution](m2_ablation.md). On the exact metric the answer is sharper than that page's earlier shares: with all evidence channels zeroed M2-S scores 0.719 against the base model's 0.731, and zeroing junction support alone gives 0.717, so the lift to 0.845 is the evidence, and junction support carries it.

---

## How to read these numbers

A few conventions are applied consistently across every page, so the results can be compared honestly.

**Metric choice.** Splice sites are ~0.1–1% of positions. We report **PR-AUC** (ranking quality independent of threshold) and, for discovery, **precision@k / recall@k per gene**. Accuracy is quoted only where it adds context.

**Operating points are labeled.** Raw false-negative / false-positive *counts* depend entirely on the decision threshold, and at the naïve argmax/0.5 threshold they are misleading under this imbalance. So when counts appear, they are reported at the **F1-optimal** (or a stated matched-recall) operating point, and the operating point is named. The same run at argmax will show very different FP counts — that is a threshold artifact, not a ranking change.

**"Anti-circular" evaluation (M3).** For novel-site discovery, evaluating against the annotation the model was trained on is circular. M3 results are reported on **independent truth sets** — ENCODE long-read novel junctions (D1) and held-out disease anchors (D2) — with the training/annotated sites subtracted out. See [M3 novel-site results](m3_novel.md).

**Model naming.** `M{task}-{S|P}`: task 1–4 (canonical / alternative / novel / perturbation), `-S` = sequence model, `-P` = position-level. Full convention in [naming_convention.md](../methods/naming_convention.md).

---

## Model status

| Model | Version | Status |
|-------|---------|--------|
| M1-P | full-genome | Reference baseline |
| M1-S | `m1s_v4_cleanannot` | **Promoted (canonical)** |
| M2-S | `m2s_v4_cleanannot` | **Promoted (alternative)** |
| M3-S | `m3_v1` | Best general novel-site ranker (research) |
| M3-S v1.1 | `m3s_v1_1_confirmed` | Tier 1 confirmed-only retrain — marginally worse than v1 (label noise was *not* the ceiling) |
| M3-anchor | `m3s_anchorpos` | Disease-anchor fold (5% budget) — improves held-out SF3B1 (D2 R@20 0.86) with no D1 cost; not yet promoted (single chromosome split) |
| M3-R | `m3r_candidate_refiner` | Honest negative — not promoted; global-AUC triage repurposable |
| M4 | `m4_fewshot` (event-level benchmark, no model promoted) | Research. The event-level benchmark is a parked baseline for a different task, grading events that are already known. The current direction is position-level: junction read counts for all 232 HepG2 knockdowns are built and checked ([the data](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/position_level/01a_knockdown_data.md)), the per-position labels are built for every sample ([the label](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/position_level/01_usage_labels.md)), and the model is designed and not yet built ([the model](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/position_level/02_model_architecture.md)) |

Superseded versions (M1-S v1/v2 blends, M2-S v1/v2) are summarized as **version history** on each model page — the design trail is preserved without competing with the current numbers.

---

## Pages

- **[M1 — Canonical splice sites](m1_canonical.md)** — M1-P baseline and the promoted M1-S sequence model.
- **[M2 — Alternative splice sites](m2_alternative.md)** — the OOD problem and the M2-S alternative-site result.
- **[M3 — Novel splice sites](m3_novel.md)** — the M3-v1 ranker and the M3-R candidate-refiner milestone.
- **M4 — Perturbation response** (on GitHub): the [event-level benchmark](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/event_level/fewshot_benchmark.md) and the position-level pages: [the knockdown data and the checks on it](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/position_level/01a_knockdown_data.md), [the label](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/position_level/01_usage_labels.md) and [the model design](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/position_level/02_model_architecture.md).

**Sources.** Curated write-ups in [`examples/meta_layer/docs/<variant>/`](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/) (`m1/`, `m2/`, `m3/`, `m4/`); machine-readable metrics under `output/meta_layer/<model>/`.
