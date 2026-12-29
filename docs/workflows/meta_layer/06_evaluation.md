# Stage 6: Evaluation

**Where this sits:** training → **evaluation** → reporting

Evaluation measures the one thing the meta layer exists to do: **improve on the base model.** Every metric here is reported as *meta vs base* on held-out chromosomes, so the output answers "did refining help, and where?" rather than a standalone accuracy number.

!!! abstract "What this stage reads and writes"
    **Reads:** a trained checkpoint (`best.pt` + `config.pt`) and a `.npz` test cache. **Writes:** `eval_results.json` (M1-S / M2-S yardstick), `m2a_eval_results.json` (M2-S alt sites).

---

## How the numbers are computed

Read this once before any result. The task is a needle search, and its metrics mean nothing without it.

**Every position counts.** The evaluator scores every nucleotide of every test gene, with no sampling. For the donor score, the positives are the real donor sites and the negatives are everything else: all the background, and the acceptor sites too. The acceptor score is computed the same way.

**PR-AUC is the average precision at each real site.** Sort all positions by score, best first, and walk down the list. Each time a real site is reached, note what fraction of the positions called so far were real. PR-AUC is the average of those readings.

![Ten positions sorted by score with real sites at ranks 2 and 5. Precision is 0.50 at the first and 0.40 at the second, so PR-AUC is 0.45. A second panel shows that a random ordering has the same precision at every depth, equal to how common the sites are](../../images/pr-auc-walk.svg)

***Figure 1.** How PR-AUC is computed, on ten positions of which two are real sites. Left: walk down the list from the highest score and note the precision each time a real site is reached; PR-AUC is the average of those readings. Right: a random order finds sites at the rate they occur at any depth (2 in 10 here), so that rate is the floor. For real splice sites the floor is about 1 in 6,800.*

Two consequences follow, and both are easy to get wrong.

- **The floor is not 0.5.** A model that ranked positions at random would find sites at the rate they occur, at every depth, so its PR-AUC equals that rate. Real donor sites are about 1 position in 6,800 on the canonical test set, and alternative sites about 1 in 17,200. Read every PR-AUC against a floor near zero.
- **The background cannot be sampled.** Background positions never raise the score; they only sit among the calls and pull precision down. Leave some out and every reading improves without the model changing. That is why the evaluator counts all of them.

The reported **macro PR-AUC** is the mean of the donor and acceptor values. The "neither" class is stored and left out of that mean, since it is near 1 for any model.

**Each model is scored at its own threshold.** A base model and a meta model refined from it produce differently shaped scores, so one shared cutoff flatters whichever it happens to suit. Error counts are reported at each model's own best-F1 threshold, found by searching every score. Counts at a fixed 0.5 are not used: with sites this rare it is not a meaningful cutoff.

To hold all of this in memory for hundreds of millions of positions, the evaluator keeps counts of positives and negatives in fine bins of score, one gene at a time, instead of the scores themselves.

---

## M1-S (and the M2-S yardstick)

[`examples/meta_layer/shared/02_evaluate_sequence_model.py`](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/shared/02_evaluate_sequence_model.py) runs the streaming held-out evaluation on the SpliceAI test split (chr1, 3, 5, 7, 9 by default):

```bash
# Build the test cache once, then it is reused on subsequent runs
python examples/meta_layer/shared/02_evaluate_sequence_model.py \
    --checkpoint output/meta_layer/m1s_v4_cleanannot/best.pt \
    --build-cache \
    --bigwig-cache <bigwig-cache-dir>
# → output/meta_layer/m1s_v4_cleanannot/eval_results.json
```

`config.pt` is read automatically from the checkpoint's directory. The evaluator streams one gene at a time (`StreamingEvaluator` in [`src/…/splice_engine/eval/streaming_metrics.py`](https://github.com/pleiadian53/agentic-spliceai/blob/main/src/agentic_spliceai/splice_engine/eval/streaming_metrics.py)), so memory stays flat across the genome.

Run the **same command on the M2-S checkpoint** to get its canonical yardstick. This is the standard M1-vs-M2 comparison on the shared MANE test set.

### What `eval_results.json` contains

For both the meta model and the base model, aggregated over the test gene set:

- **Per-class PR-AUC** (donor, acceptor, neither) over every position, and **macro PR-AUC**, the mean of donor and acceptor. This is the primary metric.
- **Per-class precision / recall / F1** at the default call (the highest-scoring class). These describe the default call only; see the note below before quoting them.
- **`fn_count` / `fp_count`** and **`fn_reduction_pct` / `fp_reduction_pct`**, also at the default call.
- **Top-k accuracy** at k = 0.5, 1, 2, 4 × (number of true sites): the SpliceAI-style ranking metric, computed per gene.
- With `--sweep-thresholds`: a **`threshold_sweep`** block holding precision, recall and error counts at a grid of thresholds, and **`f1_optimal`**, each model's best-F1 threshold with the counts there. These are the error counts to report.

!!! tip "Read the metrics honestly"
    Splice sites are extremely imbalanced, so judge models by **PR-AUC and top-k at matched recall**, and report precision/recall at an **F1-optimal** or matched-recall threshold, never raw FP/FN counts at a fixed 0.5 cutoff. The `--sweep-thresholds` and `--calibrate-temperature` options (below) exist precisely so you don't have to lean on 0.5.

---

## M2-S alternative sites (the metric that matters for M2)

The aggregate yardstick understates M2-S because most test positions are canonical. The point of M2-S is the **alternative sites** (Ensembl `\` MANE), evaluated by [`examples/meta_layer/m2/01_evaluate_alternative_sites.py`](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/m2/01_evaluate_alternative_sites.py):

```bash
python examples/meta_layer/m2/01_evaluate_alternative_sites.py \
    --checkpoint output/meta_layer/m2s_v4_cleanannot/best.pt \
    --annotation-source ensembl \
    --base-scores-dir data/ensembl/GRCh38/openspliceai_eval/precomputed \
    --build-cache \
    --cache-dir output/meta_layer/gene_cache_ensembl_cleanannot
# → m2a_eval_results.json  (overall + alternative_sites sub-dicts)
```

It builds the MANE reference set, subtracts it from the Ensembl sites to isolate the alternative sites, and reports two blocks:

- **`overall`**: all Ensembl sites against every background position.
- **`alternative_sites`**: the alternative sites against every background position. Sites shared with MANE are set aside, counting as neither positive nor negative. This block also carries **`recall_at_f1_optimal`**: the share of alternative sites each model finds at its own best-F1 threshold from the overall block.

`--annotation-source gencode` (with a `--gtf`) gives the GENCODE `\` MANE protocol instead.

### Tissue-stratified recall (M2-S)

Because alternative splicing is context-dependent, alternative-site recall can be stratified by the **GTEx tissue whose junctions support each site**. `m2/02_evaluate_tissue_stratified.py` does this over the 5 DNase-matched tissues (brain cortex, heart, lung, muscle, liver): it derives the alternative sites, builds a per-tissue junction-support index from the GTEx v8 by-tissue table, and reports per-tissue recall for base and M2-S.

Base recall runs locally from the precomputed base scores; **M2-S recall needs the neural eval**, so `m2/01_evaluate_alternative_sites.py --dump-site-outcomes` writes a per-site parquet during the alt-site eval (`chrom`, `position`, `splice_type`, whether each model called the site at its default call, and each model's score for the site's own class, so recall at any threshold can be recomputed later), which `m2/02_evaluate_tissue_stratified.py --meta-outcomes` consumes:

```bash
# on a pod (dense features): m2/01 dumps per-site outcomes, then m2/02 stratifies
m2/01_evaluate_alternative_sites.py … --dump-site-outcomes site_outcomes.parquet
m2/02_evaluate_tissue_stratified.py --models base,meta --tissues dnase5 \
    --meta-outcomes site_outcomes.parquet
# → tissue_stratified.json  (per tissue: n_alt_sites, base_recall, meta_recall)
```

!!! warning "Evidence-stratified, not tissue-conditioned"
    M2-S is tissue-agnostic: it emits one prediction per site. So per-tissue differences reflect *which alternative sites carry junction support in each tissue and how detectable they are*, not tissue-specific prediction. Read it as **recall by tissue of junction support**. The recall it reports is at each model's default call, which for M2-S comes with many false calls, so use it to compare tissues with one another and not as a headline. A tissue-agnostic model should look nearly uniform across tissues, and it does. The Bio Lab UI renders this ([Stage 7](07_reporting.md#see-the-result-in-the-lab-ui)).

---

## Slicing the results: genome-wide, per-chromosome, per-gene

By default `shared/02_evaluate_sequence_model.py`/`m2/01_evaluate_alternative_sites.py` report a **single genome-wide aggregate** over the test gene set. To slice:

| Granularity | How |
|-------------|-----|
| Genome-wide | default (SpliceAI test chroms) |
| Per-chromosome | re-run with `--test-chroms chr1` (one chrom at a time) |
| Per-gene inference | `--genes BRCA1 TP53 CFTR` |

Note that true **per-gene precision@k / recall@k** (a ranking metric per gene) is the design of the M3 novel-site evaluator (`m3/01_evaluate_m3_novel.py`), not of `shared/02_evaluate_sequence_model.py`/`m2/01_evaluate_alternative_sites.py`. For M1-S/M2-S, per-gene means running inference on named genes, not a per-gene metric breakdown.

---

## Diagnostics (optional)

| Goal | Command / flag |
|------|----------------|
| Sweep the decision threshold | `shared/02_evaluate_sequence_model.py … --sweep-thresholds` |
| Temperature-calibrate probabilities | `shared/02_evaluate_sequence_model.py … --calibrate-temperature --val-cache-dir <dir>` → `eval_results_calibrated.json` |
| Channel ablation (zero out a modality) | `shared/02_evaluate_sequence_model.py … --zero-channels <group>` → `eval_ablation_<group>.json` |
| Score arbitrary FASTA | `shared/02_evaluate_sequence_model.py … --fasta <file> --output-format parquet` → `fasta_predictions.parquet` |
| Base-score / calibration studies | `m1/02_calibration_analysis.py`, `m1/03_modality_ablation.py` (tabular `-P` line) |

!!! note "Calibration is a claim that needs evidence"
    Only describe a model as "calibrated" when you have the reliability curve / ECE from the calibration path to back it up. Temperature scaling produces `eval_results_calibrated.json` and a fitted temperature; cite those, don't assume calibration from a high PR-AUC.

---

**Reference:** the exhaustive evaluation walkthrough (all modes, cache building, FASTA inference, threshold and calibration flags) is [`examples/meta_layer/docs/shared/evaluation_tutorial.md`](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/shared/evaluation_tutorial.md), with the four-mode framing in [`evaluation_hierarchy.md`](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/shared/evaluation_hierarchy.md).

---

**Next: [Stage 7: Reporting and promotion](07_reporting.md)**
