# 1. Gene Browser

The first page is a table of protein-coding genes. It does two jobs: it gets you to a gene, and it makes clear which annotation you are looking at.

![The Gene Browser: selectors for model, annotation, chromosome and search above four summary tiles and a table of genes with their coordinates and number of splice sites.](../images/bio_lab/gene-browser.png)

***Figure 1.** The Gene Browser. The selectors at the top choose the model and the annotation. Each row is a gene; its name opens the Genome View.*

## Model and annotation are two separate choices

- **Model** chooses a base model. It also sets which annotation is shown *by default*, because each model was trained on one. Choosing `openspliceai` shows MANE.
- **Annotation** overrides that default. Browsing genes needs no model at all, only a gene list.

| Annotation | Genome build | Protein-coding genes listed | What it is |
|---|---|---|---|
| MANE v1.3 | GRCh38 | 19,288 | one transcript per gene |
| Ensembl 112 | GRCh38 | 20,089 | all transcripts |
| GENCODE v47 | GRCh38 | 20,092 | close to Ensembl for protein-coding genes; most of what it adds is elsewhere |
| Ensembl 87 | GRCh37 | 20,356 | the older genome build, used with the SpliceAI base model |

!!! warning "Genome builds do not mix"
    A coordinate on GRCh37 means a different place on GRCh38. If you choose an annotation on one build while the model is on the other, the page shows a notice and the gene names stop being links. It will not hand a gene to a model that would read the wrong letters.

The first time an annotation is opened, its gene list is read from the annotation file, which can take up to a minute. After that it loads at once.

## Search by the name people use

A gene's official symbol is often not what it is called. The protein everyone knows as TDP-43 is filed under the symbol *TARDBP*. So search looks in four places: symbol, gene ID, other names, and description.

![The Gene Browser after searching for TDP-43: one row, the gene TARDBP.](../images/bio_lab/gene-browser-search.png)

***Figure 2.** Searching for a protein name. "TDP-43" is not a gene symbol, but it is recorded as another name for TARDBP, so the search finds it.*

| You type | It matches through | You get |
|---|---|---|
| `TARDBP` | the symbol | TARDBP |
| `TDP-43` | another name for the gene | TARDBP |
| `TAR DNA binding` | the description | TARDBP |
| `TDP` | part of a symbol | 31 genes, led by TDP1 and TDP2 (different genes) |

**Results are ordered by how well they match:** an exact symbol first, then an exact other name, then symbols that start with or contain what you typed, and last, genes that only mention it in their description. That ordering matters. Search for `BRCA1` and ten genes match, because BARD1, BAP1 and others mention BRCA1 in their descriptions. BRCA1 itself is listed first.

!!! tip "If a gene is not found"
    Search matches the letters you type. It does not understand meaning, so a question such as "genes involved in mRNA decay" finds nothing. Use a symbol, a known alias, or words from the gene's description.

## The splice-site column changes with the annotation

The last column counts the gene's splice sites *in the annotation you selected*. For TARDBP it reads 10 in MANE and 40 in Ensembl. Those thirty extra sites belong to transcripts that MANE leaves out, and they are what the next page is about.

**Next: [Genome View](02_genome_view.md)**
