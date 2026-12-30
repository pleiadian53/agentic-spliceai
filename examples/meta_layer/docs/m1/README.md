# M1: canonical splice sites

Notes and results for **M1**, which asks where the splice sites are that a curated annotation (MANE) describes. This is the question a conventional splice-site predictor answers, so the base model is already strong here and the meta layer's job is to remove what errors remain.

> Docs for the [`examples/meta_layer/m1/`](../../m1/) scripts. Training and evaluation of the sequence model are shared across M1 to M3 and live in [`examples/meta_layer/shared/`](../../shared/).

**Current numbers are on the [M1 results page](../../../../docs/results/meta_layer/m1_canonical.md).** The pages below are dated records of individual runs. Their PR-AUC values were computed on a 1% background sample and are higher than the exact values now reported there, so read them for what was tried and what was learned.

## Pages

| Page | What it records |
|---|---|
| [`m1p_fullgenome_results.md`](m1p_fullgenome_results.md) | M1-P, the position-level XGBoost baseline: scripts and outputs. The results are on the [documentation site](../../../../docs/results/meta_layer/m1p_tabular_baseline.md) |
| [`m1s_v2_logit_blend_results.md`](m1s_v2_logit_blend_results.md) | The decision to blend base and meta scores in logit space. Superseded as a result; kept as the record of that architecture choice |
| [`m1s_ablation_study.md`](m1s_ablation_study.md) | Which evidence channels the M1-S sequence model relies on, by zeroing each at inference |

## Scripts

| Script | Purpose |
|---|---|
| `m1/01_xgboost_baseline.py` | train and evaluate M1-P |
| `m1/02_calibration_analysis.py` | probability calibration of the position-level model |
| `m1/03_modality_ablation.py` | channel ablation for M1-S |
| `shared/01_train_sequence_model.py`, `shared/02_evaluate_sequence_model.py` | train and evaluate M1-S |
