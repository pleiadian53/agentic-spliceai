# Stage 11: Evaluating M3

**Where this sits:** training M3 → **evaluating M3** → reporting (Stage 7)

The evaluation in [Stage 6](06_evaluation.md) scores a model against an annotation. That cannot work for M3. Its whole purpose is to find sites that are not in any annotation, so an annotation has nothing to score it against. This stage uses a different test, built on three ideas: truth that comes from somewhere other than the training labels, chromosomes the model never trained on, and ranking inside each gene.

!!! abstract "What this stage reads and writes"
    **Reads:** a trained M3-S or M3-R model ([Stage 10](10_training_m3.md)), the two truth sets and the mask of known sites ([Stage 9](09_m3_label_curation.md)), and an evaluation cache.

    **Writes:** `m3_eval_metrics.json` and a readable table, `m3_eval_summary.md`, in `output/meta_layer/m3_eval_d1/`.

## What the test measures

### Independent truth

![Two ways to score the same model. The circular route scores it against the annotation it was trained from. The other route scores it against long-read junctions and curated disease sites, collected separately, with every annotated position removed first.](../../images/m3-anticircular-truth.svg)

***Figure 1.** Two ways to score a discovery model. Scoring it against the annotation it was trained from measures how well it reproduces its labels. Scoring it against evidence collected separately, with every annotated position removed first, measures discovery. The two truth sets are described below the comparison.*

The model is scored against the two truth sets from Stage 9, restricted to the held-out chromosomes 1, 3, 5, 7 and 9:

| Truth set | What it is | Sites on the held-out chromosomes |
|---|---|---:|
| **D1** | novel junction ends seen in long reads | 131,820 |
| **D1, high confidence** | the same, seen in at least two biosamples | 53,956 |
| **D2** | novel cryptic sites from disease studies | 171 |

They are spread over 4,956 genes.

### Ranking inside a gene

Picture how the model would be used: someone opens a gene and asks for its most likely unannotated splice sites. What matters to them is whether the top few suggestions are real. So the test works gene by gene.

Take a gene with three novel donor sites in the truth set. The model scores every position in the gene. Positions an annotation already lists are removed, since they are not discoveries. The rest are sorted by score, and the top five are compared with the truth:

| Rank | Position | In the truth set? |
|---:|---|---|
| 1 | A | yes |
| 2 | B | no |
| 3 | C | yes |
| 4 | D | no |
| 5 | E | no |

Two of the five are real, so **precision at 5** is 2/5 = 0.40. Two of the gene's three true sites were found, so **recall at 5** is 2/3 = 0.67. The same is done for the top 10 and the top 20, for donors and acceptors, in every gene that has truth sites, and the results are averaged over genes.

Removing the known sites before ranking is part of the measure, not a clean-up step. Without it, the top of every list would be filled with canonical sites and the test would be measuring something else.

## Running it for M3-S

[`examples/meta_layer/m3/01_evaluate_m3_novel.py`](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/m3/01_evaluate_m3_novel.py) splits the work into three steps, so that only the one step that needs the track cache has to run on a pod.

```bash
# 1. On a laptop: list the held-out genes that contain truth sites
python examples/meta_layer/m3/01_evaluate_m3_novel.py --mode emit-universe
# writes eval_genes.txt and eval_genes.parquet

# 2. On a pod: build the evaluation cache for those genes
python examples/meta_layer/m3/01_evaluate_m3_novel.py --mode build-cache \
    --gene-list output/meta_layer/m3_eval_d1/eval_genes.txt \
    --cache-dir output/meta_layer/m3_eval_d1/gene_cache \
    --bigwig-cache <track-cache-dir> --device cuda

# 3. On a laptop: score the models on the cache
python examples/meta_layer/m3/01_evaluate_m3_novel.py --mode eval \
    --cache-dir output/meta_layer/m3_eval_d1/gene_cache
```

Step 3 scores the base model and every meta model it finds a directory for, all on the same genes and the same candidate positions, so every row of the output can be compared with the base model's row. It stops at once if the base scores are missing, because a run with placeholder base scores would produce numbers that mean nothing.

Two flags keep step 3 quick:

| Flag | What it does |
|---|---|
| `--models base,M3-v1` | Scores only the named models. The names are listed in `DEFAULT_MODELS` at the top of the script. |
| `--device mps` | Uses the GPU of an Apple Silicon laptop. Scoring three models takes about an hour this way, against most of a day on the CPU. |

!!! note "A warning you can ignore"
    With `--device mps`, PyTorch prints a warning about batch normalisation. It concerns training. For scoring, the results are identical to the CPU's.

## Running it for M3-R

[`examples/meta_layer/m3/04_evaluate_candidate_classifier.py`](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/m3/04_evaluate_candidate_classifier.py) puts M3-R through the same test. It ranks each gene's candidates once by the base model's score and once by M3-R's, and scores both lists with the same code that scores M3-S.

```bash
python examples/meta_layer/m3/04_evaluate_candidate_classifier.py \
    --universe output/meta_layer/m3_eval_d1/eval_genes.parquet
# writes m3r_eval_metrics.json
```

## Comparing two versions of M3-S

To compare the standard model with one trained with disease sites added ([Stage 10](10_training_m3.md#optional-teach-m3-s-from-disease-sites)), name both:

```bash
python examples/meta_layer/m3/01_evaluate_m3_novel.py --mode eval \
    --cache-dir output/meta_layer/m3_eval_d1/gene_cache \
    --output-dir output/meta_layer/m3_eval_d1 \
    --models base,M3-v1,M3-anchor --device mps
```

Read the two truth sets together. D2 shows whether adding disease sites helped on disease sites the model did not train on. D1 shows whether that help cost anything on novel sites in general. A change is worth keeping only if D2 improves and D1 holds.

## Check the result

`m3_eval_summary.md` holds one table per truth set. For the three models named above, a run on the standard tables gives:

| Truth set | Model | P@5 | R@20 |
|---|---|---:|---:|
| D1 | base | 0.277 | 0.315 |
| D1 | M3-v1 | 0.335 | 0.367 |
| D1 | M3-anchor | 0.333 | 0.364 |
| D2 | base | 0.061 | 0.506 |
| D2 | M3-v1 | 0.108 | 0.791 |
| D2 | M3-anchor | 0.120 | 0.859 |

If your base-model row matches, the truth sets, the mask and the cache are all in order. What these numbers mean, and what follows from them, is on the [M3 results page](../../results/meta_layer/m3_novel.md).

Two more things to confirm in `m3_eval_metrics.json`: the test chromosomes are 1, 3, 5, 7 and 9, and no genes were skipped.

## Look at one gene

The averages say how the model does across thousands of genes. The Lab UI shows what it does in one.

```bash
conda run -n agentic-spliceai python -m server.bio.app   # then open http://localhost:8005/novel/TPR
```

For the gene in the address, the page lists M3-S's top unannotated candidates. Each row shows M3-S's score, the base model's score and rank at the same position, the two intron letters beside the site, and badges for independent support: long reads (with the number of biosamples) and disease catalogs (with the mechanism).

Two design choices keep the page consistent with this stage. Only genes on the held-out chromosomes can be opened, so every gene shown is one the model never trained on. And the sources M3-S was trained from are not shown as support, because agreeing with your own training data is not evidence. `TPR` is a good first gene to open.

The page and this stage's scripts rank sites with the same code, [`splice_engine/eval/novel_site_ranking.py`](https://github.com/pleiadian53/agentic-spliceai/blob/main/src/agentic_spliceai/splice_engine/eval/novel_site_ranking.py), so what the page shows is what the test measured.

**Next:** write the results up and register the model as in [Stage 7](07_reporting.md).
