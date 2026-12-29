# Stage 2: Base scores

**Where this sits:** labels → **base scores** → evidence → training → evaluation

The meta layer does not predict splice sites from scratch. It starts from what a base model already says about each nucleotide and improves on it. So before anything is trained, the base model is run once across every gene and its output is saved. Training and evaluation then read the saved scores, which means the base model never has to run inside the training loop.

!!! abstract "What this stage reads and writes"
    **Reads:** the reference genome and the gene coordinates from an annotation.

    **Writes:** `data/<source>/<build>/<model>_eval/precomputed/predictions_{chrom}.parquet`, one file per chromosome, holding three probabilities for every nucleotide inside a gene: donor, acceptor and neither.

## The base model is a slot

Any model can serve as the base model if it returns those three probabilities for every nucleotide. SpliceAI and OpenSpliceAI both do, and so does a splice-site predictor built on a genomic foundation model such as SpliceBERT. The meta layer never looks inside the base model. It only reads the three numbers.

![Several base models on the left, a small table of per-nucleotide donor, acceptor and neither probabilities in the middle, and the parts of the system that read that table on the right.](../../images/base-model-slot.svg)

***Figure 1.** The base model is a slot. Any model that returns a donor, acceptor and neither probability for every nucleotide can fill it. Everything on the right reads that same table, so adding a base model is a registration step and nothing downstream has to change. One caveat: a meta model learns from one base model's scores, so pairing it with a different base model means retraining it.*

The [base-layer pages](../../base_layer/README.md) describe the registered models and how to add one. The commands on this page use OpenSpliceAI, which is the base model behind the results reported in this documentation. To use another, change `--model` here and keep the same choice at every later stage. A meta model learns from one base model's scores, so it has to be trained and evaluated with the same one.

## The command

The driver is [`examples/base_layer/05_genome_precomputation.py`](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/base_layer/05_genome_precomputation.py).

=== "For M1-S (MANE genes)"

    ```bash
    python examples/base_layer/05_genome_precomputation.py --all
    # writes data/mane/GRCh38/openspliceai_eval/precomputed/predictions_chr1.parquet … chrY
    ```

=== "For M2-S (Ensembl genes)"

    ```bash
    python examples/base_layer/05_genome_precomputation.py --all \
        --annotation-source ensembl
    # writes data/ensembl/GRCh38/openspliceai_eval/precomputed/predictions_chr1.parquet … chrY
    ```

=== "One chromosome, to try it"

    ```bash
    python examples/base_layer/05_genome_precomputation.py --chromosomes chr22
    ```

Each chromosome is saved as soon as it finishes, so only one chromosome is held in memory at a time and a crashed run loses at most one chromosome of work.

| Flag | What it does |
|---|---|
| `--all` or `--chromosomes chr21 chr22` | Which chromosomes to score. One of the two is required. |
| `--annotation-source {mane,ensembl}` | Which annotation supplies the gene coordinates. Defaults to the one the base model was trained on. |
| `--model {openspliceai,spliceai}` | Which base model to run. |
| `--resume` | Skips chromosomes whose file already exists. |
| `--chunk-size <n>` | Genes processed per batch. The default is 500 for MANE and 100 for Ensembl, whose genes span more sequence. Lower it if memory is tight. |

A full run is long. On a laptop, score a chromosome or two to learn the pipeline, and run the whole genome on a GPU ([Stage 8](08_gpu_pods.md)).

## Why M2-S needs a second set of scores

M2-S uses the same base model as M1-S. What changes is the set of gene regions that get scored.

The base model is run gene by gene, over the stretch of genome each gene covers. MANE and Ensembl disagree about that stretch in two ways. Ensembl lists about twice as many genes as MANE, and for a gene both include, Ensembl's version often extends further because one of its extra transcripts starts earlier or ends later. A site that only Ensembl lists can therefore fall outside every region that was scored for MANE.

So the base model is run a second time over Ensembl's gene regions, which gives a second directory:

| Model | Base scores it reads |
|---|---|
| M1-S | `data/mane/GRCh38/openspliceai_eval/precomputed/` |
| M2-S | `data/ensembl/GRCh38/openspliceai_eval/precomputed/` |

Training and evaluation are pointed at the right one with `--base-scores-dir` ([Stage 5](05_training_m2s.md)).

## What a score file holds

One row per nucleotide inside a gene:

| Column | Meaning |
|---|---|
| `chrom`, `position`, `strand` | where the nucleotide is |
| `gene_id`, `gene_name`, `gene_start`, `gene_end` | the gene region it was scored in |
| `donor_prob`, `acceptor_prob`, `neither_prob` | the base model's three probabilities, which sum to 1 |

These rows are used twice later. The network receives the three probabilities directly as one of its inputs. And [Stage 3](03_feature_engineering.md) derives further columns from them for the feature tables, such as the scores of neighbouring positions and whether a position is a local peak.

## Check the result before moving on

Two things are worth confirming: every chromosome has a file, and the three probabilities sum to 1.

```python
from pathlib import Path
import polars as pl

d = Path("data/mane/GRCh38/openspliceai_eval/precomputed")
print(len(sorted(d.glob("predictions_*.parquet"))), "chromosomes")

one = pl.read_parquet(d / "predictions_chr22.parquet")
total = one["donor_prob"] + one["acceptor_prob"] + one["neither_prob"]
print(f"chr22: {one.height:,} positions in {one['gene_id'].n_unique():,} genes; "
      f"scores sum to {total.min():.3f} .. {total.max():.3f}")
```

A complete MANE run prints:

```
24 chromosomes
chr22: 17,638,834 positions in 423 genes; scores sum to 1.000 .. 1.000
```

!!! warning "A missing file does not stop training"
    If a chromosome has no score file, the training cache fills in equal thirds for every position on it and carries on. The model then trains on genes where the base model appears to know nothing. Count the files before starting Stage 4.

**Next: [Stage 3: Evidence and features](03_feature_engineering.md)**
