# The Bioinformatics Lab

The Lab is the part of Agentic-SpliceAI you open in a browser. It lets you pick a gene, run a splice-site model on it, lay a meta model over the base model, look for sites no annotation lists, and score a single-letter change. It calls the same library as the command line, so what you see is what the models produce.

```bash
conda run -n agentic-spliceai python -m server.bio.app
# then open http://localhost:8005/
```

## Five pages, five questions

![Five cards, one per page of the Lab: Genes, Genome, Novel Sites, Variant Effect and Metrics, each with the question it answers. The first four look at one gene at a time; Metrics covers all held-out genes.](../images/lab-pages.svg)

***Figure 1.** The pages of the Lab. Four of them look at one gene at a time. The Metrics page is the exception: it summarises the models over every held-out gene.*

| Page | Address | What you use it for |
|---|---|---|
| [Gene Browser](01_gene_browser.md) | `/` | find a gene, by symbol or by the name people use for it, and see which annotation you are looking at |
| [Genome View](02_genome_view.md) | `/genome/{gene}` | see a model's scores along a gene, and compare a meta model with its base model |
| [Novel Site Explorer](03_novel_sites.md) | `/novel/{gene}` | rank the positions that no annotation lists |
| [Variant Effect](06_variant_effect.md) | `/variant` | see what one changed nucleotide does to the scores around it |
| [Metrics Dashboard](04_metrics.md) | `/metrics` | compare models over all held-out genes |

## Where to start

1. **[Getting started](00_getting_started.md).** Launch the Lab and learn which features need data prepared in advance.
2. **[Gene Browser](01_gene_browser.md)**, then **[Genome View](02_genome_view.md).** The Genome View is the main workspace and has the worked example.
3. **[Reading the numbers](05_reading_the_numbers.md).** Read this before quoting a number from any page. It covers the two easy mistakes: treating 0.5 as the cutoff, and reading a score without knowing which annotation it was checked against.

## What lives elsewhere

- **Training and evaluation** are in the [meta-layer workflow](../workflows/meta_layer/README.md). The Lab uses trained models; it never trains one.
- **The numbers to cite** are on the [results pages](../results/meta_layer/README.md). What the per-gene pages show is for exploring.
- **The scripts that prepare the Lab's data** are in [`examples/UI_integration/`](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/UI_integration/).
