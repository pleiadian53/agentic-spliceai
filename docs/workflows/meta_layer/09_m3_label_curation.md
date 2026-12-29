# Stage 9: Labels for the novel-site model

**Where this sits:** stages 1 to 3 → **labels for M3** → training M3 → evaluating M3

M3 answers the third question: where are the splice sites that no annotation lists? That question creates a problem the first two models did not have. M1-S and M2-S get their labels from an annotation. A novel site is, by definition, not in one. So M3's labels have to be assembled from evidence that a site is real: sequencing reads that span it, long reads that contain it, studies of disease that report it.

This stage assembles them. It involves no model and no GPU. It reads public data sets and writes five tables.

!!! abstract "What this stage reads and writes"
    **Reads:** GTEx junction counts, the SpliceVault catalog, ENCODE long-read transcript models, three disease catalogs, and the GENCODE and RefSeq annotations.

    **Writes:** four tables under `data/mane/GRCh38/m3_labels/` and one under `data/encode_longread/GRCh38/`.

The reasoning behind each choice is on the [M3 method page](../../meta_layer/methods/06_m3_novel_site_formulation.md). This page is the order to run things in and what each table is for.

## Five tables, two purposes

The tables fall into two groups that must be kept apart: those the models learn from, and those kept aside to test them.

![Five rows, each showing a source, the table built from it and its role. Three tables are used in training: positives, a mask of known sites, and candidate labels. Two are held out as truth: novel junctions from long reads and cryptic sites from disease studies. A truth site is never used as a training negative.](../../images/m3-label-tables.svg)

***Figure 1.** The five tables built for M3. Three are used in training and two are kept aside as truth. A truth site is never used as a training negative.*

Two models are trained from these tables at [Stage 10](10_training_m3.md):

- **M3-S** reads a whole gene and scores every position, like M1-S and M2-S. It is the main novel-site model.
- **M3-R** is a smaller, second approach. It takes positions the base model already scores above a low cutoff and decides, for each one, whether it is a real site or a false alarm.

And two truth sets are used to test them at [Stage 11](11_m3_evaluation.md):

- **D1** is breadth: novel junctions seen in long-read sequencing.
- **D2** is disease relevance: cryptic sites reported in studies of splicing disorders.

| Table | What it holds | Rows | Role | Built by |
|---|---|---:|---|---|
| `positives_pooled.parquet` | sites with read support that no annotation lists, each flagged if long reads confirm it | 154,113 | M3-S positives | `01` to `04` |
| `annotation_mask.parquet` | sites that GENCODE or RefSeq already list | 825,746 | set aside for M3-S (see below) | `09` |
| `candidate_labels.parquet` | positions the base model proposes, labelled real or not | 52,320 | M3-R training | `11` |
| `longread_truth_novel.parquet` | novel junction ends seen in long reads | 681,809 | truth set D1 | `10` |
| `disease_anchors.parquet` | cryptic sites from three disease catalogs | 6,351 | truth set D2 | `05` to `08` |

All the scripts are in [`examples/data_preparation/m3/`](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/data_preparation/m3/), and none needs arguments for a standard run.

!!! info "What 'set aside' means for the annotation mask"
    A known site and a novel site look the same in sequence. If M3-S were trained to call known sites "not a site", it would be taught something false about what a splice site looks like. So known sites are neither positives nor negatives during training: the loss skips them. Later, when the model makes calls, the same table is used to remove any call that lands on a known site, so that what remains is novel. One table, two uses.

## Step 1: the positives

Most novel positives come from **SpliceVault**, a catalog of the cryptic sites that RNA sequencing has observed in use across several hundred thousand samples. A much smaller set comes from GTEx junction reads whose ends are in no annotation.

```bash
# the small GTEx arm: junction ends found in no annotation
python examples/meta_layer/shared/03_junction_coverage_audit.py
python examples/data_preparation/m3/01_cross_annotation_audit.py
python examples/data_preparation/m3/02_build_positive_pool.py      # writes positives_gtex_novel.parquet

# the main arm: SpliceVault
python examples/data_preparation/m3/03_ingest_splicevault.py       # writes positives_splicevault.parquet

# combine the two
python examples/data_preparation/m3/04_merge_positives.py          # writes positives_pooled.parquet
```

The last script also removes any site that an annotation lists, so that everything left is novel, and it adds the `longread_confirmed` flag. About half of the positives carry it (77,879 of 154,113).

## Step 2: the disease sites (truth set D2)

Three catalogs are read and combined: cryptic sites that appear when the splicing factor SF3B1 is mutated, sites that appear when RNA-binding proteins are knocked down in ENCODE experiments, and sites that appear when TDP-43 is lost.

```bash
python examples/data_preparation/m3/05_ingest_sf3b1_anchors.py
python examples/data_preparation/m3/06_ingest_encode_kd_anchors.py
python examples/data_preparation/m3/07_ingest_tdp43_anchors.py
python examples/data_preparation/m3/08_finalize_anchors.py         # writes disease_anchors.parquet
```

The last script does two things. It marks which disease sites are absent from every annotation (the `is_novel` column; 563 of the 6,351 are). And it removes every disease site from `positives_pooled.parquet`, so the model is never trained on a site it will later be tested on.

## Step 3: the mask of known sites

```bash
python examples/data_preparation/m3/09_build_negatives.py          # writes annotation_mask.parquet
```

This writes the mask described above. It also writes `negatives.parquet`, a table of positions that carry a `GT` or `AG` pair and are not splice sites. The current training recipe does not read that table, because M3-S treats every unlabelled position in a gene as "neither" and so has all the negatives it needs.

## Step 4: the long-read sites (truth set D1)

```bash
python examples/data_preparation/m3/10_build_longread_truth.py     # writes longread_truth_novel.parquet
```

Long-read sequencing reads an RNA molecule from end to end, so a junction seen in a long read belongs to a complete transcript and is unlikely to be an alignment error. The script collects junction ends from ENCODE long-read transcript models and keeps the ones no annotation lists.

This is what makes D1 an independent test. The positives in step 1 come from short reads. D1 comes from a different technology, in different samples.

## Step 5: candidates for M3-R

```bash
python examples/data_preparation/m3/11_build_candidate_labels.py --confirmed-only --neg-ratio 3
# writes candidate_labels.parquet
```

This step needs the feature tables from [Stage 3](03_feature_engineering.md), part B. It builds a table of positions the base model scores above a low cutoff:

- **Real**: positives from step 1 that long reads confirm (`--confirmed-only`).
- **Not real**: three times as many other positions (`--neg-ratio 3`) that are in none of the tables above.

The negatives are chosen to have the same spread of base scores as the positives. Without that, a model could separate the two groups by base score alone and learn nothing new.

## How the test stays fair

Three rules keep the truth sets from leaking into training.

1. **Disease sites are removed from the positives** (step 2).
2. **No truth site is ever used as a negative.** Step 5 excludes D1 and D2 when it picks its "not real" positions. A real site labelled as false would teach the model the opposite of the truth and then be counted against it.
3. **Testing uses chromosomes that training never saw.** Some training positives are also in D1, since a site with both short-read and long-read support is the best kind of positive. What keeps the test fair is that models are trained on one set of chromosomes and scored on another (1, 3, 5, 7 and 9), so no site is both learned from and scored.

## Check the result before moving on

```bash
python -c "
import polars as pl
d = 'data/mane/GRCh38/m3_labels/'
for name in ['positives_pooled', 'annotation_mask', 'candidate_labels', 'disease_anchors']:
    print(f'{name:20s} {pl.scan_parquet(d + name + \".parquet\").select(pl.len()).collect().item():>9,}')
print(f'{\"longread_truth_novel\":20s} {pl.scan_parquet(\"data/encode_longread/GRCh38/longread_truth_novel.parquet\").select(pl.len()).collect().item():>9,}')
"
```

A standard run prints:

```
positives_pooled       154,113
annotation_mask        825,746
candidate_labels        52,320
disease_anchors          6,351
longread_truth_novel   681,809
```

Several of these scripts run the `GT` and `AG` check from [Stage 1](01_data_preparation.md#check-the-result-before-moving-on) on what they build, split by strand, and stop if it fails. The [M3 training data notes](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m3/m3_training_data.md) record the sources and filters in detail.

**Next: [Stage 10: Training M3](10_training_m3.md)**
