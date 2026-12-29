# Stage 3: Evidence and features

**Where this sits:** base scores → **evidence and features** → training → evaluation

A base model reads DNA sequence and nothing else. The meta layer adds measurements: how conserved a position is across species, what the chromatin around it looks like, whether RNA sequencing has seen a splice junction there, and whether RNA-binding proteins attach nearby. This stage collects those measurements and puts them in the two forms the models need.

!!! abstract "What this stage reads and writes"
    **Reads:** the base scores from [Stage 2](02_base_scoring.md) and public evidence data (conservation and ENCODE tracks, GTEx junction counts, ENCODE eCLIP peaks).

    **Writes:** two things.

    1. **Evidence files on local disk**: a cache of track files, a junction table and a protein-binding peak table. The sequence-level models (M1-S, M2-S, M3-S) read these.
    2. **Feature tables**: `…/openspliceai_eval/analysis_sequences/analysis_sequences_{chrom}.parquet`, one row per sampled position. The position-level models and the M3 candidate model read these.

## One set of measurements, two forms

The two forms exist because the two kinds of model look at the genome differently.

A sequence-level model reads a stretch of several thousand nucleotides at once, so it needs each measurement as a continuous track: one value at every nucleotide. It gets nine of them.

![Nine tracks aligned under a window of DNA that contains the end of an exon and its donor site. Conservation tracks are high over the exon, histone and accessibility tracks form broad humps, the two junction tracks are empty except for a sharp mark at the donor site, and the protein-binding track shows blocks near the site.](../../images/meta-layer-evidence-channels.svg)

***Figure 1.** The nine evidence channels, drawn over one stretch of DNA that contains the end of an exon and its donor site. Junction reads mark a single base, while histone and accessibility signals spread over hundreds of bases. M1-S and M2-S read all nine. M3-S reads seven, because the two junction rows (in red) are its training label and it must not see them. Shapes are schematic.*

| Channel | What was measured | Read from |
|---|---|---|
| `phylop_score`, `phastcons_score` | conservation across species | track cache |
| `h3k36me3_max`, `h3k4me3_max` | two histone marks, the highest value across tissues | track cache |
| `atac_max`, `dnase_max` | how open the chromatin is, the highest value across tissues | track cache |
| `junction_log1p`, `junction_has_support` | RNA-seq reads that span a splice junction ending at this position | junction table |
| `rbp_n_bound` | how many RNA-binding proteins have a binding peak over this position | peak table |

A position-level model looks at one position at a time, so it needs each position summarised as a row of numbers: the value at the position, the average nearby, whether it is a local peak, and so on. That is what a feature table holds, about a hundred columns per row.

If you are only training the sequence-level models, part A below is the part you need. Part B is still worth running once, because its completeness check is the easiest way to find an evidence source that failed to download.

## Part A: put the evidence on local disk

Three commands, each run once.

```bash
# 1. Track cache: conservation, histone-mark and accessibility tracks (about 17 GB)
bash scripts/data/download_bigwig_cache.sh
# writes data/cache/bigwig/   (set BIGWIG_CACHE=<dir> to put it elsewhere)

# 2. Junction table: GTEx junction read counts, summarised across tissues
python scripts/data/aggregate_gtex_junctions.py
# reads  data/GRCh38/junction_data/raw/   (the two GTEx v8 files named in the script header)
# writes data/GRCh38/junction_data/junctions_gtex_v8.parquet

# 3. Peak table: ENCODE eCLIP binding peaks for RNA-binding proteins
python scripts/data/aggregate_eclip_peaks.py --output data/mane/GRCh38/rbp_data/
# writes data/mane/GRCh38/rbp_data/eclip_peaks.parquet
```

The tracks can also be streamed over the network instead of cached, which is fine for a few genes. For a genome-wide training cache, streaming is far too slow, so download them.

The training script finds all three by itself. It takes the track cache location from `--bigwig-cache` (or from `cache.bigwig_dir` in the project settings), and it looks for the junction and peak tables in the locations shown above. If a second peak table named `eclip_peaks_neuronal.parquet` is present, which adds neuronal cell lines to the two ENCODE cell lines, it is used in preference. The [RNA-binding-protein guide](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/features/docs/rbp_eclip/rbp-eclip-tutorial.md) describes how that table is built.

## Part B: build the feature tables

The driver is [`examples/features/06_multimodal_genome_workflow.py`](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/features/06_multimodal_genome_workflow.py). It takes a profile, a small YAML file that lists which kinds of evidence to compute.

```bash
python examples/features/06_multimodal_genome_workflow.py \
    --config examples/features/configs/full_stack.yaml \
    --chromosomes all \
    --resume
# writes data/mane/GRCh38/openspliceai_eval/analysis_sequences/analysis_sequences_chr1.parquet … chrY
```

If the base scores for a chromosome are missing, the workflow runs the base model for that chromosome first.

### Profiles

Adding or removing a kind of evidence is an edit to the profile's `pipeline.modalities` list. No code changes.

| Profile | What it computes | Use it for |
|---|---|---|
| `default.yaml` | base scores, annotation, genomic position (3 groups) | a quick run that needs no downloaded data |
| **`full_stack.yaml`** | all 9 groups | the standard feature tables |
| `isoform_discovery.yaml` | 8 groups (junction reads off), with a lower score cutoff and a 50-nucleotide margin around candidates | studying weak and competing sites |
| `meta_m3_novel.yaml` | 6 groups (junction reads left out, because they are M3's label) | novel-site work |

The nine groups and how many columns each adds: `base_scores` 43, `annotation` 3, `sequence` 3, `genomic` 4, `conservation` 9, `epigenetic` 12, `junction` 12, `rbp_eclip` 8 and `chrom_access` 12. That is 106 feature columns, and each file has 116 columns once the identifying columns are counted. Every column is described in the [feature catalog](../../multimodal_feature_engineering/feature_catalog.md).

!!! note "The tables do not hold every position"
    A chromosome has tens of millions of positions inside genes, and almost all of them are plainly not splice sites. `full_stack.yaml` therefore keeps every position the base model scores above 0.01, plus a small random sample of the rest, and does this *before* looking up any evidence. That makes the run about a hundred times faster and loses none of the candidate sites.

### Useful flags

| Flag | What it does |
|---|---|
| `--chromosomes chr22` | One chromosome, for a first run. |
| `--resume` | Continues an interrupted run. |
| `--augment` | Adds groups that are missing from existing tables, without recomputing the rest. |
| `--refresh <group>` | Drops one group's columns and recomputes them. |
| `--dry-run` | Prints what would be done. |
| `--memory-limit <GB>` | Watches memory use and exits cleanly before passing the limit. About 4 to 6 suits a 16 GB laptop. |

Two sibling scripts cover special cases. `06a_ephemeral_genome_workflow.py --ephemeral` deletes each chromosome's base scores after its feature table is written, for machines with little disk. `04_genome_scale_workflow.py` is an older version driven by command-line flags instead of a profile.

## Check the result before moving on

Two read-only checks cover the feature tables.

```bash
# Are rows, labels and scores aligned, and are values in range?
python examples/features/verify_feature_alignment.py --chromosomes all

# Which chromosomes, groups and columns are present, missing or empty?
python examples/features/check_modality_completeness.py --chromosomes all --suggest
```

The second is the more useful of the two. A source that failed to download does not raise an error here: it produces a column that is empty for every row. With `--suggest`, the check prints the exact `--augment` or `--refresh` command that fills each gap it finds.

For the evidence files of part A, the check comes at the start of [Stage 4](04_training_m1s.md): the training script refuses to continue if any of the nine channels is zero across the whole cache.

The [feature engineering guide](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/features/docs/feature-engineering-guide.md) has the data sources for each group and more profile recipes.

## Optional: scores from a foundation model

A tenth group, `fm_embeddings`, adds a few columns computed from a genomic foundation model such as Evo2 or SpliceBERT. Run [`examples/features/07_streaming_fm_scalars.py`](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/features/07_streaming_fm_scalars.py) after the main workflow. It reads the model's embedding at each sampled position, reduces it to a handful of numbers, and discards the embedding, so the multi-gigabyte embeddings are never stored. Then `06 --augment` merges the new columns into the tables. This group is off in every profile by default and is not used by the sequence-level models.

**Next: [Stage 4: Training M1-S](04_training_m1s.md)**
