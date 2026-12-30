# M1-P: a tabular baseline, and which evidence matters

M1-P answers the same question as [M1-S](m1_canonical.md), "is this position a splice site of the reference transcript?", with a much simpler model. It does not read a sequence. It reads one row of a table: about a hundred numbers that describe a single position, from the base model's scores to conservation and junction reads. A gradient-boosted tree model (XGBoost) turns that row into three probabilities: donor, acceptor, or neither.

It is not meant as a predictor to use in practice. Its value is that it is cheap to train and easy to take apart, so it is the quickest way to ask a question the sequence models make expensive: **which kinds of evidence help, and by how much?**

!!! info "These numbers are not comparable with M1-S"
    M1-S is scored on every position of its test genes. M1-P is scored on a **feature table**, which holds every position the base model scores above 0.01 and one in two hundred of the rest. The table contains 102,617 of the 108,036 annotated splice sites of the test genes. The other 5% are sites the base model scores below 0.01, and no model working from this table can be credited with finding them or charged with missing them. Read the numbers below as comparisons between sets of evidence, not as genome-wide accuracy.

## What was measured

**The split.** Chromosomes are held out as in the SpliceAI paper, and a gene is never split between sets.

| Set | Chromosomes | Genes | Positions |
|---|---|---:|---:|
| Train | 2, 4, 6, 8, 10 to 22, X, Y | 12,294 | 3,851,063 |
| Validation | one tenth of the training genes, used only to decide when to stop training | 1,365 | 420,736 |
| Test | 1, 3, 5, 7, 9 | 5,515 | 1,993,415 |

The test positions hold 51,527 donor sites and 51,090 acceptor sites.

**Four sets of evidence.** The same model is trained four times on the same genes, each time with a different set of columns. Columns are grouped by the kind of evidence they carry, described in [the nine modalities](../../multimodal_feature_engineering/02_the_nine_modalities.md).

| Set | Columns | What the model sees |
|---|---:|---|
| Base scores only | 50 | the base model's three scores, the [columns computed from them](../../multimodal_feature_engineering/02a_score_derived_columns.md), and where the position sits in its gene |
| + conservation | 59 | the above, plus how conserved the position is across species |
| Everything but junction reads | 91 | the above, plus histone marks, chromatin accessibility and RBP binding |
| Full stack | 103 | the above, plus RNA-seq junction reads |

**How errors are counted.** Each model is read at its own best threshold, the one where its F1 score is highest, separately for donors and acceptors. A splice site scored below the threshold is a miss. Any other position scored at or above it is a false call. PR-AUC, which needs no threshold, is given beside the counts.

## Result

![Four rows, one per set of input columns, each with two bars: splice sites missed and false calls, counted at that model's own best-F1 threshold. Base scores only: 5,185 missed and 4,515 false calls. Adding conservation: 3,873 and 3,448. Everything except junction reads: 3,635 and 3,630. The full stack: 1,588 missed and 3,133 false calls.](../../images/m1p-errors-by-feature-set.svg)

***Figure 1.** Errors on the held-out chromosomes with four sets of evidence, donors and acceptors added together. Conservation removes about a quarter of both kinds of error. Histone marks, accessibility and RBP binding change little on top of it. Junction reads then remove more than half of the remaining misses.*

| Set | PR-AUC, donor | PR-AUC, acceptor | Sites missed | False calls | All errors |
|---|---:|---:|---:|---:|---:|
| Base scores only | 0.9917 | 0.9866 | 5,185 | 4,515 | 9,700 |
| + conservation | 0.9960 | 0.9916 | 3,873 | 3,448 | 7,321 |
| Everything but junction reads | 0.9961 | 0.9916 | 3,635 | 3,630 | 7,265 |
| **Full stack** | **0.9984** | **0.9958** | **1,588** | **3,133** | **4,721** |

**The full stack makes half as many errors as the base scores alone**: 4,721 against 9,700. The gain is uneven. Misses fall by 69%, from 5,185 to 1,588. False calls fall by 31%, from 4,515 to 3,133.

Taking the steps one at a time:

- **Conservation** (9 columns) removes 25% of the misses and 24% of the false calls. A real splice site is usually conserved across species, and a look-alike usually is not.
- **Histone marks, chromatin accessibility and RBP binding** (32 columns) add almost nothing once conservation is there: all errors go from 7,321 to 7,265.
- **Junction reads** (12 columns) remove 56% of the misses that are left and 14% of the false calls. Reads that span an intron are direct evidence that a site is used, which is why this is the strongest single kind of evidence, and why it helps recover missed sites far more than it removes false calls.

## Which evidence the model relies on

Counting errors shows what a kind of evidence adds. A second view asks how much of each decision it carries. SHAP values measure this: for every prediction, they divide the model's output among its input columns.

![One bar divided by share of SHAP importance: base scores 71.5 percent, junction reads 12.6, gene position and GC content 5.0, conservation 4.4, histone marks 3.7, and chromatin accessibility with RBP binding 2.7.](../../images/m1p-shap-share.svg)

***Figure 2.** How the full model's decisions are divided among the kinds of evidence. This comes from a smaller run, trained on chromosomes 19 and 20 (with a tenth of their genes set aside to decide when to stop) and tested on 21 and 22. The base scores carry most of each decision, and junction reads are the largest of the rest.*

The same run removes one kind of evidence at a time and trains again:

| Model | PR-AUC, donor | PR-AUC, acceptor |
|---|---:|---:|
| Full stack | 0.9986 | 0.9965 |
| Without histone marks | 0.9985 | 0.9963 |
| Without conservation | 0.9982 | 0.9958 |
| Without junction reads | 0.9973 | 0.9938 |
| Without gene position and GC content | 0.9964 | 0.9822 |
| Base scores, gene position and GC content only | 0.9959 | 0.9919 |
| Without the base scores | 0.8722 | 0.8542 |

Three readings follow.

- **Nothing replaces the base scores.** Every kind of measured evidence together, without the base model, reaches 0.87 for donors and 0.85 for acceptors. The evidence refines a sequence model; it does not stand in for one.
- **Removing one group usually costs less than the group is worth alone**, because the groups overlap. Conservation removes a quarter of the errors when it is added to the base scores (Figure 1), yet taking it out of the full stack barely moves the PR-AUC, since junction reads and the other columns cover much of the same ground.
- **The four columns that place a position in its gene are an exception.** Without them the full stack does worse on acceptors than the base scores do with them (0.9822 against 0.9919). The other evidence seems to need to know where in a gene it is being read. This has been seen on this small split only and has not been examined further.

One caution on reading importance. XGBoost also reports a "gain" for each column, and gain gives conservation well under 1% where SHAP gives it 4.4%. Gain is spread thinly whenever several columns carry the same information, which is the case for the columns computed from the base scores. SHAP is the fairer measure here.

## Are the probabilities trustworthy?

A model can rank positions well and still report probabilities that are off. Two measures separate these. The **Brier score** is the mean squared distance between the probability and the truth, and rewards both good ranking and honest probabilities. The **expected calibration error** asks only whether, among positions given a probability of about *p*, a fraction *p* really are sites. Lower is better for both. The run trains on chromosome 19, with a tenth of its genes set aside to decide when to stop, and tests on 21 and 22.

| Class | Brier, base model | Brier, M1-P | Calibration error, base model | Calibration error, M1-P |
|---|---:|---:|---:|---:|
| Donor | 0.00258 | 0.00096 | 0.00128 | 0.00086 |
| Acceptor | 0.00284 | 0.00194 | 0.00178 | 0.00186 |

M1-P's probabilities are closer to the truth overall, with a lower Brier score for both site types. That improvement comes from better ranking. Calibration on its own improves for donors and not for acceptors.

## What this says about the other models

- **M3 has to work without its best evidence.** Junction reads are the strongest evidence here, and for [novel sites](m3_novel.md) they are the target and cannot be an input. The gap between the last two rows of the table is a measure of what M3 gives up.
- **Conservation is the best evidence that needs no experiment on the sample.** It is the natural substitute where junction reads are unavailable.
- **Evidence that marks a region changes little at a single position.** Histone marks, accessibility and RBP binding add almost nothing here once conservation is present. The same pattern appears, for a different reason, in the [M3 results](m3_novel.md): these tracks say what kind of locus this is more than which nucleotide matters.

## Reproducing this

```bash
# The four sets of evidence on the SpliceAI split
python examples/meta_layer/m1/01_xgboost_baseline.py \
    --ablation --plot --output-dir output/meta_layer/m1p_xgb_fullgenome

# The smaller run with SHAP and leave-one-out, and the calibration analysis
python examples/meta_layer/m1/03_modality_ablation.py --output-dir output/meta_layer/m1p_modality_ablation
python examples/meta_layer/m1/02_calibration_analysis.py --plot --output-dir output/meta_layer/m1p_calibration
```

All three, against one folder of feature tables:

```bash
TABLES_DIR=data/mane/GRCh38/openspliceai_eval/analysis_sequences TAG=<tag> \
    STAGES="m1p loo calibration" bash examples/meta_layer/shared/ops_rerun_tabular_models.sh
```

The model is XGBoost with at most 500 rounds, depth 6, learning rate 0.1, and classes weighted by the inverse of their frequency. `ablation_comparison.json` holds the table above, with the threshold, precision and recall behind every count. The base model is OpenSpliceAI on GRCh38 with the MANE annotation.

## Related

- [M1 results](m1_canonical.md): the sequence model for the same question, scored on every position
- [What carries the M2 result](m2_ablation.md): the same question about evidence, asked of a sequence model
- [Building feature tables](../../multimodal_feature_engineering/03_building_feature_tables.md): where the table comes from and how positions are sampled
