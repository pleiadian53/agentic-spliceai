# Stage 1: Labels

**Where this sits:** annotation and genome → **labels** → base scores → evidence → training

A model that predicts splice sites needs to be told where the known splice sites are. This stage produces that answer key: one table listing every donor and acceptor site in an annotation, with its chromosome, position and strand. Every later stage reads it.

Nothing here involves a model. The stage reads the annotation file and writes a table.

!!! abstract "What this stage reads and writes"
    **Reads:** an annotation file. MANE for M1-S; MANE and Ensembl for M2-S.

    **Writes:** `data/<source>/<build>/splice_sites_enhanced.tsv`, one row per splice site per transcript. For example `data/mane/GRCh38/` and `data/ensembl/GRCh38/`.

## Where a splice site comes from

Annotation files do not list splice sites. They list exons, each with a start, an end and a strand. A splice site is the edge of an exon that touches an intron, so the builder derives the sites from the exon edges.

Take a transcript on the forward strand with three exons:

| Exon | Start | End | Sites it contributes |
|---|---:|---:|---|
| 1 | 1,000 | 1,200 | a donor at 1,200 |
| 2 | 1,800 | 1,950 | an acceptor at 1,800 and a donor at 1,950 |
| 3 | 2,400 | 2,700 | an acceptor at 2,400 |

A **donor** is where an exon ends and an intron begins. An **acceptor** is where an intron ends and the next exon begins. The first exon has no acceptor and the last has no donor, because nothing is spliced onto the outer ends of a transcript.

On the reverse strand the transcript runs right to left, so the roles swap: the exon's start coordinate is its donor and its end coordinate is its acceptor. Getting this swap wrong is the classic mistake at this stage, which is why the check at the end of the page is split by strand.

Every position that is not listed as a donor or an acceptor counts as "neither". The table does not list those positions. They are filled in later, when training turns the table into one label per nucleotide ([Stage 4](04_training_m1s.md#labels)).

## The command

The builder is [`examples/data_preparation/04_generate_ground_truth.py`](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/data_preparation/04_generate_ground_truth.py).

=== "For M1-S (MANE)"

    ```bash
    python examples/data_preparation/04_generate_ground_truth.py \
        --output data/mane/GRCh38/
    # writes data/mane/GRCh38/splice_sites_enhanced.tsv
    ```

=== "For M2-S (MANE and Ensembl)"

    ```bash
    # M2-S needs both tables: run the MANE command, then this one
    python examples/data_preparation/04_generate_ground_truth.py \
        --output data/ensembl/GRCh38/ \
        --annotation-source ensembl
    # writes data/ensembl/GRCh38/splice_sites_enhanced.tsv
    ```

The builder works out the genome build and the annotation source from the `--output` path when you leave the flags off, so `data/mane/GRCh38/` means MANE on GRCh38. Two more flags are worth knowing:

| Flag | What it does |
|---|---|
| `--gtf <path>` | Reads an annotation file you name, instead of the one the registry would pick. Use it for another assembly or another species. |
| `--force` | Rebuilds the table even if one already exists. Without it, an existing table is kept. |

The folder also holds `01_prepare_gene_data.py` and `02_prepare_splice_sites.py`, which do the same job for a few named genes (they require `--genes`), and `03_full_data_pipeline.py`, which adds gene sequences. For genome-wide labels use `04`.

## What the table looks like

`splice_sites_enhanced.tsv` has 14 columns:

```
chrom, start, end, position, strand, splice_type,
gene_id, transcript_id, gene_name, gene_biotype, transcript_biotype,
exon_id, exon_number, exon_rank
```

`splice_type` is `donor` or `acceptor`. `position` is the 1-based coordinate of the exon's edge base: the last base of the exon for a donor, the first base of the exon for an acceptor, both read in the direction of the transcript.

A site shared by several transcripts appears once per transcript. That is why the row counts are larger than the number of distinct sites:

| Annotation | Rows | Distinct sites |
|---|---:|---:|
| MANE | 369,918 | about 367,000 |
| Ensembl 112 | 2,829,398 | about 619,000 |

MANE keeps close to one transcript per gene, so the two numbers nearly match. Ensembl lists many transcripts per gene, and most of them reuse the same sites.

## What M2-S adds at this stage

| | M1-S | M2-S |
|---|---|---|
| Label tables needed | MANE | MANE and Ensembl |
| Extra work | none | run the builder a second time with `--annotation-source ensembl` |

The alternative sites themselves (in Ensembl, not in MANE) are not computed here. That subtraction happens at evaluation, in [Stage 6](06_evaluation.md). Here you only need both tables to exist.

## Check the result before moving on

Nearly every intron begins with the letters `GT` and ends with `AG`. That gives a check that needs no model: look up the two intron bases next to each site and count how often they are the expected pair. A table with the strand handled correctly scores about 99% in all four groups. A table with a strand error scores near chance in the two reverse-strand groups while the forward-strand groups still look perfect, which is why the groups must be reported separately and never pooled.

```python
import polars as pl
from pyfaidx import Fasta

sites = pl.read_csv("data/mane/GRCh38/splice_sites_enhanced.tsv", separator="\t",
                    schema_overrides={"chrom": pl.Utf8}).filter(pl.col("chrom").is_in(["chr22", "22"]))
genome = Fasta("data/mane/GRCh38/Homo_sapiens.GRCh38.dna.primary_assembly.fa")
complement = str.maketrans("ACGT", "TGCA")

def intron_pair(chrom, pos, strand, kind):
    # the intron lies after a donor and before an acceptor, in transcript direction
    after = (kind == "donor") == (strand == "+")
    lo = pos + 1 if after else pos - 2
    seq = str(genome[chrom.removeprefix("chr")][lo - 1:lo + 1]).upper()
    return seq if strand == "+" else seq.translate(complement)[::-1]

distinct = sites.unique(["position", "strand", "splice_type"])
for (kind, strand), grp in distinct.group_by(["splice_type", "strand"]):
    want = "GT" if kind == "donor" else "AG"
    hits = sum(intron_pair(c, p, strand, kind) == want for c, p in zip(grp["chrom"], grp["position"]))
    print(f"{kind:8s} {strand}  {hits / grp.height:.1%} {want}  (n={grp.height:,})")
```

On chromosome 22 of the MANE table this prints:

```
donor    +  99.4% GT  (n=1,888)
donor    -  99.1% GT  (n=1,886)
acceptor +  99.9% AG  (n=1,888)
acceptor -  99.8% AG  (n=1,886)
```

The few sites that miss are real: a small share of introns use other letter pairs.

For annotation files from other assemblies or species, see the [guide to labels for custom genomes](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/data_preparation/docs/ground_truth_custom_genomes.md).

**Next: [Stage 2: Base scores](02_base_scoring.md)**
