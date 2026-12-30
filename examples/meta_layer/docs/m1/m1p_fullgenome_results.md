# M1-P full-genome results

The results of M1-P, the per-position tabular baseline, are now on the documentation site: [M1-P: a tabular baseline, and which evidence matters](../../../../docs/results/meta_layer/m1p_tabular_baseline.md).

That page reports the four sets of evidence (base scores only, plus conservation, everything but junction reads, the full stack) with errors counted at each model's own best threshold, the share of each kind of evidence in the model's decisions, and the calibration of its probabilities.

## Scripts and outputs

| Script | What it does | Output folder |
|---|---|---|
| [`m1/01_xgboost_baseline.py`](../../m1/01_xgboost_baseline.py) `--ablation` | trains the full model and three reduced feature sets on the SpliceAI chromosome split | `output/meta_layer/m1p_xgb_fullgenome_<tag>/` (`metrics.json`, `ablation_comparison.json`, the model, the gene split) |
| [`m1/03_modality_ablation.py`](../../m1/03_modality_ablation.py) | leave-one-modality-out with SHAP, on four chromosomes | `output/meta_layer/m1p_modality_ablation_<tag>/` |
| [`m1/02_calibration_analysis.py`](../../m1/02_calibration_analysis.py) | reliability of the base model against M1-P | `output/meta_layer/m1p_calibration_<tag>/` |
| [`shared/ops_rerun_tabular_models.sh`](../../shared/ops_rerun_tabular_models.sh) | runs all of the above against one folder of feature tables | the folders above, with `TAG` as the suffix |

All three training scripts stop on genes held out of the training set, never on the test chromosomes.
