# M2: alternative splice sites

Notes and results for **M2**, which asks which splice sites are used in one context and not another. The target is the set of sites in a broader annotation (Ensembl) that the curated one (MANE) leaves out: competing donors and acceptors, minor isoforms, tissue-specific sites. A model trained only on MANE has never seen them, which is where context stops being optional.

> Docs for the [`examples/meta_layer/m2/`](../../m2/) scripts. Training of the sequence model is shared across M1 to M3 and lives in [`examples/meta_layer/shared/`](../../shared/).

**Current numbers are on the [M2 results page](../../../../docs/meta_layer/results/m2_alternative.md).** They were corrected in December 2026, when the evaluator began scoring alternative sites against every background position. The pages below are dated records; PR-AUC values in them that are not marked as exact are on the earlier metric and are higher than the corrected ones.

## Pages

| Page | What it records |
|---|---|
| [`ood_generalization.md`](ood_generalization.md) | Why a MANE-trained model degrades on sites it never saw, and what that says about training data. Start here |
| [`alternative_site_evaluation_results.md`](alternative_site_evaluation_results.md) | The alternative-site evaluation protocols (Ensembl and GENCODE) and the first results under them |
| [`m2s_ensembl_trained_results.md`](m2s_ensembl_trained_results.md) | Training M2-S directly on Ensembl labels. Its early versions are superseded; the banner at the top gives the current result |
| [`architecture_and_inductive_bias_lessons.md`](architecture_and_inductive_bias_lessons.md) | What an architecture search taught: every fusion mechanism reaches the same ceiling, so the leverage is in features and labels |

## Scripts

| Script | Purpose |
|---|---|
| `m2/01_evaluate_alternative_sites.py` | the alternative-site evaluation, against all background positions |
| `m2/02_evaluate_tissue_stratified.py` | the same evaluation split by tissue |
| `m2/03_verify_evaluation_stats.py` | checks on the evaluation's counts |
| `m2/04_feature_redundancy_analysis.py` | the redundancy analysis behind the architecture note |
| `shared/01_train_sequence_model.py` | train M2-S |
