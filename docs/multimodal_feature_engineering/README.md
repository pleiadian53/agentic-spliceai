# Measured evidence: multimodal features

A base model reads DNA letters and nothing else. But the cell leaves many other traces around a splice site: the site is conserved across species, RNA-sequencing reads are spliced exactly there, particular proteins bind nearby. This part of the system collects those traces for every position and hands them to the meta layer.

Each kind of trace is called a **modality**. There are nine in regular use, plus one optional.

![Nine rows on a shared genomic axis for the gene TARDBP: the base model's scores, two conservation scores, two histone marks, two measures of open chromatin, RNA-seq junction reads and bound RNA-binding proteins. Dashed lines mark the annotated splice sites.](../images/evidence-along-a-gene.svg)

***Figure 1.** Measured evidence along one gene, drawn from the data the system uses. Each row is one kind of measurement at every position of TARDBP. Conservation rises over the exons, junction reads fall exactly on splice sites, and the promoter marks sit at the start of the gene.*

## Two forms of the same evidence

The evidence is stored in two forms, because two kinds of model read it.

![Left: a feature table with one row per chosen position and about a hundred summary columns. Right: dense channels with nine numbers at every nucleotide of a gene.](../images/feature-two-forms.svg)

***Figure 2.** The same evidence in two forms. A feature table summarises the evidence around chosen positions in about a hundred columns. Dense channels keep one number per measurement at every nucleotide, for the sequence models.*

| Form | What it holds | Who reads it | Page |
|---|---|---|---|
| **Feature table** | one row per chosen position, 106 feature columns | tabular models, feature-importance analysis, the novel-site candidate tables | [3. Building feature tables](03_building_feature_tables.md) |
| **Dense channels** | nine numbers at every nucleotide of a gene | the sequence models (M1-S, M2-S, M3-S, and the M4 design) | [4. Evidence for the sequence models](04_evidence_for_sequence_models.md) |

## Pages

| Page | What you will learn |
|---|---|
| [1. Evidence around one gene](01_evidence_around_one_gene.md) | What each measurement looks like on a real gene, and what it says about a splice site. |
| [2. The nine modalities](02_the_nine_modalities.md) | What each modality measures, why it bears on splicing, and where the data comes from. |
| [2a. Reading the score-derived columns](02a_score_derived_columns.md) | What the 43 columns computed from the base model's scores mean, with one example worked by hand |
| [3. Building feature tables](03_building_feature_tables.md) | The pipeline that adds each modality's columns to a table, and how to run and check it. |
| [4. Evidence for the sequence models](04_evidence_for_sequence_models.md) | How the same evidence becomes nine channels aligned with the sequence. |
| [Feature catalog](feature_catalog.md) | Reference: every column, by modality. |

Read pages 1 and 2 for the ideas, then page 3 or 4 depending on which form you need.

## Where this sits

The base layer produces a score for every position ([base layer](../base_layer/README.md)). This part adds what has been measured about those positions. The meta layer then learns from both ([meta layer](../meta_layer/README.md)).
