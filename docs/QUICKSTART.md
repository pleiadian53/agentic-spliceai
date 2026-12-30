# Quick start

A first splice-site prediction, a look at it in the browser, and a research report. This assumes the package is installed and the reference genome, annotation and model weights are in place; the [setup page](SETUP.md) covers both.

![Six numbered steps, each with the command to type and what comes back. Steps 1 to 4 use the base layer: predict one gene, do the same from Python, score the predictions against the annotation, and run a whole chromosome in chunks. Step 5 starts the Lab UI and draws the scores along a gene. Step 6 asks the research agent for a cited literature report.](images/quickstart-path.svg)

***Figure 1.** The six steps of this page. The first four run a base model, the part of the system that scores every nucleotide of a gene as a donor site, an acceptor site or neither. Step 5 shows the same scores in the browser, and step 6 uses the research agent. Each step stands on its own, so you can stop after any of them.*

## 1. Predict splice sites for a gene

```bash
agentic-spliceai-predict --genes TP53 --output-dir output/quickstart
```

One gene takes about a quarter of a minute on an Apple Silicon laptop, most of it reading the annotation and loading the model. The base model is a choice, not a fixed part of the system. The default is OpenSpliceAI on GRCh38 with the MANE annotation; `--base-model spliceai` selects the original SpliceAI on GRCh37. A third registered model, a classifier built on SpliceBERT embeddings, runs through `agentic-spliceai-base predict --predictor splicebert_classifier`, and `agentic-spliceai-base list-predictors` shows everything that is registered.

The run writes several tables to the output directory. The one to open first is `full_splice_positions_enhanced.tsv`, with one row for each position that scores above 0.1 as a donor or an acceptor:

```
gene_name  chrom  position  strand  splice_type  donor_score  acceptor_score
TP53       chr17  7669690   -       acceptor     0.000002     0.902327
TP53       chr17  7670609   -       donor        0.849657     0.000001
TP53       chr17  7670715   -       acceptor     0.000000     0.997945
```

Each position carries three scores that sum to one: donor, acceptor and neither. Coordinates are 1-based on the genome build of the base model.

![The 19 kilobases of TP53 on chromosome 17, with its eleven exons as dark boxes on a line. Donor scores rise above the line as blue bars and acceptor scores hang below it as red bars, one bar for each of the twenty positions in the output table. Every bar stands at the edge of an exon. Most score above 0.97; the lowest is the donor of the first exon at 0.72.](images/quickstart-tp53-scores.svg)

***Figure 2.** The table for TP53, drawn along the gene. It has twenty rows, and they are exactly the twenty splice sites of the annotated transcript: a donor at the end of each exon and an acceptor at the start of the next. The model was given the DNA sequence alone and found every exon boundary. The three rows shown above are the three leftmost bars.*

## 2. The same thing from Python

```python
import polars as pl
from agentic_spliceai.splice_engine.api import quick_predict

results = quick_predict(genes=["TP53"])
positions = results["positions"]          # a polars DataFrame

confident_donors = positions.filter(pl.col("donor_score") > 0.9)
print(confident_donors.select("gene_name", "chrom", "position", "strand", "donor_score"))
```

`results` is a dictionary. Besides `positions` it holds `gene_manifest` (which genes were processed) and `paths` (where the tables were written).

## 3. Score the predictions against the annotation

```bash
agentic-spliceai-predict --genes BRCA1 TP53 --evaluate --output-dir output/quickstart_eval
```

`--evaluate` compares the predictions with the annotated splice sites. Splice sites are a tiny fraction of positions, so read precision and recall, not accuracy.

## 4. A whole chromosome, in chunks

```bash
agentic-spliceai-predict --chromosomes 21 --chunk-size 500 --output-dir output/chr21
```

`--chunk-size` processes the genes in groups and saves after each one, which keeps memory bounded. If a run is interrupted, repeat the command with `--resume` and the same `--output-dir`.

## 5. Look at a gene in the browser

```bash
python -m server.bio.app
```

Open <http://localhost:8005>. The gene browser lists and filters genes; clicking one opens the genome view, which runs a prediction on demand and draws the donor and acceptor scores along the gene against its annotated sites. Three more pages build on it: a novel site explorer, a variant effect page and a metrics dashboard. Once a trained meta model is in place, the genome view also draws its scores beside the base model's. The pages are described in the [Bioinformatics Lab UI guide](bio_lab/README.md).

![The Genome View for TP53: a row of controls for the base model, an optional meta model and the threshold; a row of gene facts; a classification summary reading 20 true positives, no false positives and no false negatives; then four bands on one genomic axis showing donor scores, acceptor scores, the classification of each site, and where each annotation places a splice site.](images/bio_lab/genome-view-tp53.png)

***Figure 3.** The genome view for TP53. The two upper bands are the donor and acceptor scores of Figure 2, computed on demand. The third band marks each annotated site as found or missed at the chosen threshold, and the bottom band compares annotations: the reference transcript has 20 sites, and a broader annotation lists 10 more that belong to alternative transcripts.*

## 6. A literature report on a splicing question

This step calls hosted language models, so it needs an API key in `.env` ([setup page](SETUP.md#api-keys)).

```bash
nexus "Cryptic splice sites activated by TDP-43 loss" --length brief
nexus "Alternative splicing mechanisms in cancer" --pdf
```

The research agent plans the report, searches the literature, drafts and edits. `--length` takes `brief`, `standard`, `comprehensive` or `technical-paper`; `--pdf` also renders a PDF, which needs the [LaTeX setup](getting_started/LATEX_SETUP.md). A web interface is available with `nexus-server` at <http://localhost:8006>.

## Where next

| To | Go to |
|---|---|
| Understand the prediction options in full | [Running a base model](base_layer/01_running_a_base_model.md) |
| Prepare data for your own genes or build | [Data preparation CLI](base_layer/06_data_preparation_cli.md) |
| See the evidence that is combined with these base scores | [Multimodal evidence](multimodal_feature_engineering/README.md) |
| See what the meta layer adds to these base scores | [Results and findings](results/meta_layer/README.md) |
| Train and evaluate a meta model end to end | [Meta-layer workflow](workflows/meta_layer/README.md) |
| Find the script behind a step or a result | [`examples/`](https://github.com/pleiadian53/agentic-spliceai/tree/main/examples) |
| See what is done and what comes next | [Roadmap](ROADMAP.md) |

## If something fails

- **A genome, annotation or weights file is not found.** The paths and file names are listed on the [setup page](SETUP.md#reference-data). `python scripts/setup/verify_setup.py` reports which ones are missing.
- **A command is not found.** Activate the environment (`mamba activate agentic-spliceai`); if it still fails, run `pip install -e ".[dev]"` again.
- **A port is already in use.** The Lab UI uses 8005, the research agent 8006 (`NEXUS_PORT` changes it).
