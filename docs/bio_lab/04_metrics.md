# 4. Metrics Dashboard

The other pages look at one gene. This one summarises a model over every held-out gene, and always shows a meta model next to the base model it refines.

![The Metrics Dashboard with the M1-S tab selected: three summary tiles (recall, PR-AUC, missed sites), then charts of recall and PR-AUC by site type, counts, and top-k accuracy, each comparing the base model with the meta model.](../images/bio_lab/metrics-dashboard.png)

***Figure 1.** The Metrics Dashboard, with the canonical-site model (M1-S) selected. Every tile and chart puts the base model (grey) next to the meta model (green), measured on the same held-out genes.*

## What the page shows

At the top is one tab per registered meta model. Selecting a tab shows:

| Part | What it tells you |
|---|---|
| **Summary tiles** | recall, PR-AUC and missed sites, base then meta. For alternative sites, the first tile is the share each model finds at its own best threshold. |
| **Recall and PR-AUC by site type** | the same, split into donors and acceptors |
| **Counts** | sites found, false calls and missed sites |
| **Top-k accuracy** | how many true sites are among the model's highest-scoring positions |
| **Alternative sites by tissue** (M2-S) | the alternative sites grouped by the tissues whose sequencing reads support them |
| **Operating points** | each model's own best threshold, and the precision and recall there |

For M2-S there are two views: the alternative sites only, and all annotated sites.

## Where the entries come from

- **Meta models** are listed from the model registry. A model appears here only if it is registered, and it is always compared with the base model named in its registry entry. The entry also names the evaluation whose numbers are shown.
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

The tiles and charts hold two kinds of number, and they are not equally safe to repeat.

| Kind | Where | Safe to quote? |
|---|---|---|
| Needs no threshold | PR-AUC, top-k accuracy | yes |
| At each model's own best threshold | the first tile for alternative sites, and the operating-points panel | yes, saying which threshold |
| One fixed rule for both models | the recall tile, the missed-sites tile, the counts chart | no |

!!! warning "Why the fixed-rule numbers mislead"
    Fewer than one position in two hundred is a splice site, and the base and meta models spread their scores differently. Under one shared rule the meta model finds far more sites and also makes far more false calls, so its recall looks better than it is and its false calls look worse than they are. Each model's own best threshold gives the fair comparison.

For anything that will be cited, use the [results pages](../meta_layer/results/README.md). They state how each number was measured.

**Next: [Reading the numbers](05_reading_the_numbers.md)**
