# 4. Metrics Dashboard

The other pages look at one gene. This one summarises a model over every held-out gene, and always shows a meta model next to the base model it refines.

## What the page shows

At the top is one tab per registered meta model. Selecting a tab shows:

| Part | What it tells you |
|---|---|
| **Summary tiles** | recall, PR-AUC and missed sites, base then meta |
| **Recall and PR-AUC by site type** | the same, split into donors and acceptors |
| **Counts** | sites found, false calls and missed sites |
| **Top-k accuracy** | how many true sites are among the model's highest-scoring positions |
| **Alternative sites by tissue** (M2-S) | the alternative sites grouped by the tissues whose sequencing reads support them |
| **Operating points** | each model's own best threshold, and the precision and recall there |

For M2-S there are two views: the alternative sites only, and all annotated sites.

## Where the entries come from

- **Meta models** are listed from the model registry. A model appears here only if it is registered, and it is always compared with the base model named in its registry entry.
- **Base-model runs** are read from saved evaluation runs of the base layer, where there are any. They appear in a second section of the page.

The novel-site model is not listed, because it is judged by ranking within each gene and has its own [page](03_novel_sites.md).

## Know what a model was built from

Each entry carries a few facts about the model. Read them before comparing two entries.

| Field | Example | What it tells you |
|---|---|---|
| `variant` | `M2-S` | which question the model answers |
| `arch` | `concat_fusion` | the network design |
| `corpus` | `cleanannot` | the version of the training data |
| `train_annotation` | `ensembl` | which annotation it learned from |
| `eval_protocol` | `alt_sites` | which set of sites its headline number is measured on |

`train_annotation` is the one most often skipped. M1-S learned from MANE and M2-S from Ensembl, so their numbers answer different questions and are not to be compared with each other.

## Which numbers to quote

!!! warning "Do not quote false calls or missed sites at threshold 0.5"
    Fewer than one position in two hundred is a splice site, so 0.5 is not a meaningful cutoff, and the base and meta models respond to it very differently. Quote PR-AUC, which needs no threshold, or counts at each model's own best threshold, and say which.

For anything that will be cited, use the [results pages](../meta_layer/results/README.md). They state how each number was measured.

**Next: [Reading the numbers](05_reading_the_numbers.md)**
