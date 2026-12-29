# 6. Preparing data from the command line

A base model needs two things for each gene before it can run: where the gene is, and its sequence. Evaluation needs a third: where the known splice sites are. The command `agentic-spliceai-prepare` pulls all three out of an annotation file and a reference genome and writes them as plain tables.

You do not have to run it before predicting. The prediction commands extract what they need for themselves. Use it when you want the tables as files: to look at them, to hand them to another tool, or to build the splice-site table for a whole annotation once and keep it.

**Before this page:** [running a base model](01_running_a_base_model.md).

## A first run

```bash
agentic-spliceai-prepare --genes DGCR6 --output data/prepared/dgcr6/
```

This takes about ten seconds and writes four files:

| File | What it holds |
|---|---|
| `genes.tsv` | one row per gene: where it is |
| `sequences.tsv` | one row per gene: the same, plus its DNA sequence |
| `splice_sites_enhanced.tsv` | one row per splice site per transcript |
| `preparation_summary.json` | what was asked for, what was written, and counts |

The run ends by printing the counts. For DGCR6: one gene, eight splice sites, four donors and four acceptors.

## What is in each file

### `genes.tsv`

| Column | Example | Meaning |
|---|---|---|
| `gene_id` | `gene-DGCR6` | the identifier used in the annotation |
| `gene_name` | `DGCR6` | the gene symbol |
| `chrom` | `chr22` | the chromosome |
| `start`, `end` | 18906320, 18912088 | first and last base, 1-based and inclusive |
| `strand` | `+` | the strand the gene is on |

A `seqname` column repeats `chrom`, for older code that expects that name.

### `sequences.tsv`

The same columns, with `sequence` in place of `seqname`: the gene's DNA in capital letters. For a gene on the reverse strand the sequence is reverse-complemented, so it always reads in the direction of transcription. This is the form the models take as input.

### `splice_sites_enhanced.tsv`

| Column | Meaning |
|---|---|
| `chrom`, `position`, `strand` | where the site is; `position` is the edge base of the exon ([page 4](04_positions_and_coordinates.md#what-position-means)) |
| `start`, `end` | the same position, repeated so the file can be read as intervals |
| `splice_type` | `donor` or `acceptor` |
| `gene_id`, `gene_name`, `gene_biotype` | the gene |
| `transcript_id`, `transcript_biotype` | the transcript the site belongs to |
| `exon_id`, `exon_number`, `exon_rank` | the exon whose edge it is |

A site used by several transcripts appears once for each.

!!! note "With `--genes`, this file covers the whole annotation"
    When you ask for particular genes, `genes.tsv` and `sequences.tsv` hold only those genes, but `splice_sites_enhanced.tsv` holds every splice site in the annotation, and the printed counts are for your genes. Filter on `gene_name` to get their rows. With `--chromosomes`, the file holds only the sites on those chromosomes.

## Choosing what to extract

One of `--genes` or `--chromosomes` selects the targets. Leaving both off means everything in the annotation.

```bash
agentic-spliceai-prepare --genes BRCA1 TP53 UNC13A --output data/prepared/three_genes/
agentic-spliceai-prepare --chromosomes 21 22 --output data/prepared/chr21_22/
```

Three flags leave parts out:

| Flag | Effect | When to use it |
|---|---|---|
| `--skip-sequences` | no `sequences.tsv` | you only need positions; sequences are the largest output |
| `--skip-splice-sites` | no splice-site table | you only need genes and sequences |
| `--splice-sites-only` | only the splice-site table | building the table for a whole annotation |

## Choosing the annotation and the genome

By default the command uses GRCh38 with the MANE annotation.

| Flag | Default | Options |
|---|---|---|
| `--build` | `GRCh38` | `GRCh38`, `GRCh37`, `GRCh38_MANE` |
| `--annotation-source` | `mane` | `mane`, `ensembl`, `gencode` |
| `--gtf <path>` | from the registry | any annotation file; overrides the two flags above |
| `--fasta <path>` | from the registry | any reference genome; overrides the two flags above |

Pick the pair that matches the base model you will run. `openspliceai` and `splicebert_classifier` were trained on GRCh38 with MANE, and `spliceai` on GRCh37.

```bash
# your own annotation and genome
agentic-spliceai-prepare --genes BRCA1 \
    --gtf /path/to/annotation.gtf --fasta /path/to/genome.fa \
    --output data/custom/
```

## Output options

| Flag | Effect |
|---|---|
| `--output <dir>`, `-o` | where to write. Required. |
| `--format {tsv,parquet,both}` | TSV files are always written. `parquet` or `both` adds a Parquet copy of each, which is smaller and faster to load. |
| `--force` | extract again even if the files exist |
| `--verbosity {0,1,2}` | how much to print |

Without `--force`, an existing splice-site table in the output directory is reused. Extracting splice sites for a whole annotation is the slow part, so this saves time on repeated runs.

## The same thing from Python

```python
from agentic_spliceai.splice_engine.base_layer.data import (
    prepare_gene_data,
    prepare_splice_site_annotations,
)

genes = prepare_gene_data(genes=["DGCR6"])        # one row per gene, with its sequence

result = prepare_splice_site_annotations(output_dir="data/prepared/dgcr6", genes=["DGCR6"])
sites = result["splice_sites_df"]
```

## Preparing a whole build

To set up everything a base model and the later stages need for one genome build (gene tables, splice sites, and checks that they are consistent), there is a separate command, `agentic-spliceai-ingest`, with `prepare`, `status` and `validate` steps. The [data preparation application page](../applications/genomic_data_preparation/README.md) covers it. For the label table the meta layer trains on, see [Stage 1 of the workflow](../workflows/meta_layer/01_data_preparation.md).

## If something goes wrong

| What you see | What to do |
|---|---|
| the annotation or genome file is not found | put the files where the registry expects them ([resource management](../system_design/resource_management.md)), or name them with `--gtf` and `--fasta` |
| a gene is not found | check the symbol, and that the annotation you chose lists it; MANE has about 19,000 genes and Ensembl many more |
| memory runs short | process one chromosome at a time with `--chromosomes`, and add `--skip-sequences` if you do not need them |

Back to the [base-layer overview](README.md).
