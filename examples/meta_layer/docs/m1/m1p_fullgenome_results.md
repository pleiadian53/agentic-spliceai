# M1-P Full-Genome Results: Position-Level Meta-Layer Baseline

**Date**: 2026-12-30
**Model variant**: M1-P (position-level XGBoost, 3-class: donor / acceptor / neither)
**Base model**: OpenSpliceAI (GRCh38 / MANE)
**Split**: SpliceAI chromosome holdout (Jaganathan et al., 2019)
**Data**: 6.27M sampled positions across 24 chromosomes, 19,174 genes

> **Note**: This is the position-level (M1-P) baseline. For the sequence-level
> model (M1-S), see `m1s_ablation_study.md` and the evaluation results in
> `output/meta_layer/m1s/`.

---

## Headline Results

The multimodal meta-layer reduces splice site prediction errors by **64% (FN)
and 64% (FP)** compared to base model scores alone, demonstrating that
conservation, epigenetic, junction, and other evidence modalities carry
substantial information beyond what the base model captures.

---

## Experimental Setup

### Chromosome Split

Following the SpliceAI convention (Jaganathan et al., 2019):

| Set | Chromosomes | Genes | Positions |
|-----|------------|-------|-----------|
| Train | chr2,4,6,8,10-22,X,Y | 12,294 | 3,851,063 |
| Val | 10% holdout from train genes | 1,365 | 420,736 |
| Test | chr1,3,5,7,9 | 5,515 | 1,993,415 |

Val set used for XGBoost early stopping only.  Test set never seen during
training.

### Feature Set

103 numeric features across 9 modalities:

| Modality | Columns | Description |
|----------|---------|-------------|
| base_scores | 43 | OpenSpliceAI scores + derived features |
| genomic | 4 | Positional features, GC content |
| conservation | 9 | PhyloP, PhastCons + context statistics |
| epigenetic | 12 | H3K36me3, H3K4me3 (ENCODE, 5 cell types) |
| junction | 12 | GTEx v8 RNA-seq (353K junctions, 54 tissues) |
| rbp_eclip | 8 | ENCODE eCLIP RBP binding (K562, HepG2) |
| chrom_access | 12 | ATAC-seq + DNase-seq accessibility |
| sequence | (excluded) | 501nt DNA window (used only by deep models) |
| fm_embeddings | (pending) | Foundation model PCA features (GPU extraction) |

### XGBoost Configuration

- `n_estimators=500`, `max_depth=6`, `learning_rate=0.1`
- Inverse-frequency class weighting
- `tree_method="hist"`, `early_stopping_rounds=20`
- Training time: about 5.5 minutes for the full stack on 7 CPU cores

---

## Ablation: How Much Does Each Modality Help?

### Summary Table

| Configuration | Features | Accuracy | PR-AUC (D) | PR-AUC (A) | FN | FP |
|--------------|----------|----------|-----------|-----------|------|-------|
| Base scores only | 50 | 99.15% | 0.9917 | 0.9866 | 1,474 | 15,393 |
| + conservation | 59 | 99.40% | 0.9960 | 0.9916 | 1,063 | 10,910 |
| Full stack minus junction | 91 | 99.43% | 0.9961 | 0.9916 | 1,166 | 10,189 |
| **Full stack (all 9)** | **103** | **99.69%** | **0.9984** | **0.9958** | **532** | **5,583** |

### Error Reduction: Base Scores Only -> Full Stack

| Metric | Base only | Full stack | Change | Reduction |
|--------|-----------|-----------|--------|-----------|
| Total FN | 1,474 | 532 | -942 | **-64%** |
| Donor FN | 750 | 271 | -479 | -64% |
| Acceptor FN | 724 | 261 | -463 | -64% |
| Total FP | 15,393 | 5,583 | -9,810 | **-64%** |
| Donor FP | 6,351 | 1,808 | -4,543 | -72% |
| Acceptor FP | 9,042 | 3,775 | -5,267 | -58% |

### What Each Modality Group Contributes

**Conservation alone** (9 features, added to base scores):
- FN: 1,474 -> 1,063 (**-28%**).  Evolutionary constraint identifies real
  splice sites that the base model underscores.
- FP: 15,393 -> 10,910 (**-29%**).  Non-conserved positions are less likely
  to be functional splice sites, filtering out false predictions.

**Epigenetic + RBP + chromatin** (adding 32 features beyond conservation):
- FP: 10,910 -> 10,189 (**-7%** incremental).  Histone marks and chromatin
  accessibility provide modest additional FP filtering.
- FN: 1,063 -> 1,166 (+10%).  Slight FN increase — these features add noise
  without junction evidence to anchor them.

**Junction reads** (adding 12 features on top of everything else):
- FN: 1,166 -> 532 (**-54%**).  Direct RNA-seq evidence rescues more than
  half of the remaining false negatives.
- FP: 10,189 -> 5,583 (**-45%**).  Junction non-support is strong negative
  evidence, cutting false positives nearly in half.

### Key Takeaways

1. **Junction reads are the single most impactful modality** — adding them
   cuts both FN and FP by ~50%.  This is `junction_has_support` being
   the #3 feature by importance (20.7% gain).

2. **Conservation is the second most impactful** — PhyloP/PhastCons add
   28% FN reduction and 29% FP reduction with only 9 features.  This is
   consistent with the known biology: functional splice sites are under
   purifying selection.

3. **The meta-layer does NOT introduce net FPs** — this was a concern.
   Every modality addition reduces FPs.  The full stack has 64% fewer FPs
   than base scores alone.  Multimodal evidence is discriminative, not noisy.

4. **FN rescue is substantial** — 64% of the base model's false negatives
   are recovered.  These are real splice sites that the sequence-only
   model missed but that conservation, junction support, and epigenetic
   marks correctly identify.

5. **FN rescue is the same for both site types (64%), FP reduction is not.** Donor false positives fall by 72% and acceptor false positives by 58%. Acceptors start with more false positives under base scores alone (9,042 against 6,351) and keep about twice as many in the full stack (3,775 against 1,808), so acceptors remain the harder type.

---

## Top 25 Feature Importances (Full Stack)

| Rank | Feature | Gain | Modality |
|------|---------|------|----------|
| 1 | acceptor_diff_p1 | 0.2776 | base_scores |
| 2 | type_signal_difference | 0.2193 | base_scores |
| 3 | junction_has_support | 0.2067 | junction |
| 4 | donor_second_derivative | 0.0997 | base_scores |
| 5 | donor_diff_p1 | 0.0856 | base_scores |
| 6 | acceptor_second_derivative | 0.0736 | base_scores |
| 7 | acceptor_prob | 0.0138 | base_scores |
| 8 | splice_neither_logodds | 0.0084 | base_scores |
| 9 | splice_neither_diff | 0.0051 | base_scores |
| 10 | acceptor_diff_p2 | 0.0019 | base_scores |
| 11 | donor_is_local_peak | 0.0017 | base_scores |
| 12 | acceptor_weighted_context | 0.0006 | base_scores |
| 13 | donor_acceptor_diff | 0.0006 | base_scores |
| 14 | neither_prob | 0.0005 | base_scores |
| 15 | splice_probability | 0.0004 | base_scores |
| 16 | acceptor_diff_m1 | 0.0004 | base_scores |
| 17 | donor_weighted_context | 0.0003 | base_scores |
| 18 | score_difference_ratio | 0.0002 | base_scores |
| 19 | donor_signal_strength | 0.0002 | base_scores |
| 20 | donor_acceptor_logodds | 0.0002 | base_scores |
| 21 | junction_tissue_variance | 0.0001 | junction |
| 22 | acceptor_diff_m2 | 0.0001 | base_scores |
| 23 | distance_to_gene_end | 0.0001 | genomic |
| 24 | distance_to_gene_start | 0.0001 | genomic |
| 25 | acceptor_is_local_peak | 0.0001 | base_scores |

**Reading the top of the list.** `acceptor_diff_p1` is the acceptor score minus the score one nucleotide downstream, and the second-derivative columns compare a position with its two immediate neighbours. A splice site is a one-nucleotide spike whose neighbours score almost zero, so these columns are nearly the score itself, and gain is shared among several columns that carry the same information. The columns are explained in [Reading the score-derived columns](../../../../docs/multimodal_feature_engineering/02a_score_derived_columns.md).

**Caveat**: XGBoost gain importance underestimates the contribution of conservation and epigenetic features. Gain measures how much variance a feature explains *given the tree structure*; SHAP measures counterfactual impact. In the leave-one-modality-out run (`m1/03_modality_ablation.py`, train chr19 and chr20, test chr21 and chr22), conservation holds 0.4% of the gain and 5.3% of the SHAP importance, about 13 times more; junction holds 5.2% and 10.7%.

---

## A Smaller Split Gives the Same Picture

The leave-one-modality-out run uses four chromosomes only (`m1/03_modality_ablation.py`): train on chr19 and chr20, test on chr21 and chr22.

| Metric | chr19-22 split | Full genome |
|--------|----------------|-------------|
| Train positions | 311,583 | 3,851,063 |
| Test positions | 154,659 | 1,993,415 |
| Features | 100 | 103 |
| Accuracy, base scores only | 99.55% | 99.15% |
| Accuracy, full stack | 99.71% | 99.69% |
| PR-AUC (donor), full stack | 0.9986 | 0.9984 |
| PR-AUC (acceptor), full stack | 0.9963 | 0.9958 |
| Split | chr19-20 train / chr21-22 test | SpliceAI chromosome holdout |

The full stack reaches nearly the same accuracy on both (99.71% and 99.69%), although the full-genome test set is 13 times larger and lies on five other chromosomes, so the model generalizes across chromosomes.

---

## Implications for M2/M3

The M1 task (canonical splice site classification) is near-saturated — the
base model alone achieves 99.15% and the full stack pushes to 99.69%.  The
more telling signal is in the *error reduction pattern*:

- **Junction reads** are the strongest single predictor beyond base scores.
  For M3 (novel site prediction), junction becomes the *target* — the model
  must predict junction support without it.  The 54% FN reduction from
  junction tells us how much information M3 needs to recover from other
  modalities.

- **Conservation** provides 28% FN reduction independently.  This is the
  primary feature M3 can use as a substitute for junction evidence.  If a
  position is strongly conserved but has no annotation, it may be a novel
  splice site.

- **FP reduction is the main clinical value** for alternative site evaluation (Eval-Ensembl-Alt).
  Base scores alone produce 15K FPs on 2M test positions.  The meta-layer
  cuts this to 5.6K — fewer false calls mean higher clinical specificity.

---

## Reproducibility

All outputs saved to `output/meta_layer/m1p_xgb_fullgenome_2026-12/`:

| File | Contents |
|------|----------|
| `xgb_m1_baseline.ubj` | Trained XGBoost model |
| `metrics.json` | Accuracy, PR-AUC, confusion matrix, top features |
| `gene_split.json` | Exact train/val/test gene assignments |
| `ablation_comparison.json` | All four ablation configurations |

To reproduce:
```bash
python examples/meta_layer/m1/01_xgboost_baseline.py \
    --ablation --plot --output-dir output/meta_layer/m1p_xgb_fullgenome_2026-12
```

The leave-one-modality-out run, the calibration analysis and this baseline can be
run together against one folder of feature tables:

```bash
TABLES_DIR=data/mane/GRCh38/openspliceai_eval/analysis_sequences TAG=<tag> \
    bash examples/meta_layer/shared/ops_rerun_tabular_models.sh
```
