# Agentic-SpliceAI

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21696681.svg)](https://doi.org/10.5281/zenodo.21696681)
[![Documentation](https://img.shields.io/badge/docs-mkdocs-indigo)](docs/README.md)

Agentic-SpliceAI finds RNA isoforms that gene annotations do not contain. The splice sites annotations leave out, those specific to a disease, induced by a variant, or used in only one tissue, are a large and under-explored space of candidate drug targets. Finding them takes more than a better sequence model. It takes evidence from many sources, and a judgment about what that evidence supports.

<p align="center">
  <img src="docs/images/agentic-spliceai-hidden-isoforms.svg" width="860" alt="An iceberg-style picture of one gene. Above a waterline sit the two isoforms a gene annotation contains. Below it, in deepening blue, lie many more isoforms the annotation leaves out; three are lit: a disease-specific one with a cryptic exon, a variant-induced one with a shifted splice site, and a tissue-specific one with an alternative exon. On the right, six sources of evidence converge on a single point of judgment, which casts light across the hidden isoforms and lifts one above the waterline as a candidate drug target."/>
</p>

***Figure 1.** Most of a gene lies below the waterline. Annotations chart the few isoforms above it; the disease-specific, variant-induced and tissue-specific ones stay submerged until evidence from many sources is weighed together and one of them is brought to the surface as a candidate drug target.*

So the system is built as an **agentic AI system with hierarchical multi-task prediction**. Foundation models score the sequence; one shared multimodal representation combines those scores with conservation, chromatin and RNA-seq evidence; four task heads sit on that representation, one per question asked about a site; and a layer of agents checks each candidate against evidence published and measured since the model was trained.

<p align="center">
  <img src="docs/images/agentic-spliceai-architecture.svg" width="860" alt="A five-band architecture stack read bottom to top. RNA sequence and six evidence tracks feed a pluggable base layer of splice-site predictors. Their scores join the evidence in one shared multimodal representation, on which four task heads sit: M1 canonical, M2 alternative, M3 novel, M4 perturbation-induced, each asking a different question about the same site. The heads pass candidate sites up to an agentic layer of literature, expression, clinical and structure agents, which sends evidence back down. The output is validated novel isoforms, prioritized targets and reclassified variants."/>
</p>

***Figure 2.** The system, read from the bottom up. The dashed arrow is the part that makes it agentic: evidence flows back down, so a candidate's standing is re-scored as more of it arrives.*

Three ideas carry the design.

**One representation, many tasks.** Canonical, alternative, novel and perturbation-induced splice sites are not four separate problems. They share a substrate: the same sequence, the same chromatin state, the same conservation. The system learns that substrate once (as the wide bar in Figure 2) and puts a task-specific head on top of it. Evidence that a site is real is reusable; what differs between tasks is which sites count as the answer.

**Four questions, not four difficulty levels.** The heads are not a ladder someone set out to climb. Each asks a different question about a splice site, and the questions come from the biology. M1 asks where the sites are that a curated annotation describes, which is the question a conventional splice-site predictor answers. M2 asks which sites are used in one context and not another, which is the point at which context stops being optional. M3 asks what is there that nobody has written down, so the evidence has to come from reads rather than from a catalogue. M4 asks what changes when the cell's regulatory state changes, which no annotation can answer even in principle, because the answer is a measurement rather than a catalogue entry.

That the four happen to get harder in that order is a consequence, not the reason for them. The further a question sits from what has been recorded, the thinner and noisier the labels available to answer it. Building and testing each before the next is a methodological choice on top of that, so a gain can be attributed to the step that produced it.

<p align="center">
  <img src="docs/images/agentic-spliceai-task-hierarchy.svg" width="860" alt="The same four-exon gene drawn four times, once per question. M1 marks the splice sites a curated annotation already contains. M2 adds an alternative acceptor inside an exon, present in a broader annotation but scored low by the base model. M3 adds a cryptic exon sitting in an intron, absent from every annotation and visible only as RNA-seq junction reads. M4 adds a site silent in control cells and used only after a regulator is knocked down. Down the four rows the question sits further from what any annotation records, so the evidence that can answer it gets thinner."/>
</p>

***Figure 3.** One locus, four questions, and what each contributes to finding targets. **M1** sharpens the sites an annotation already lists, which fixes the reference that anything unusual is measured against. **M2** finds sites used in one tissue or condition and not another, the raw material for isoform-selective targets. **M3** ranks candidate sites that no annotation contains, which is where disease-specific cryptic exons sit, so the ones most worth following up come first. **M4** asks which sites appear or vanish when a regulator is lost, tying a site to a mechanism a therapy could act on.*

**Evidence that does not stand still.** What is known about splicing changes with the experiments. A site no dataset supported last year may be supported by one published since, and a variant's clinical standing is revised as submissions accumulate. A prediction scored once and filed is out of date by construction, so the top band of Figure 2 is not a reporting step: the agents gather current literature, expression and clinical evidence, weigh it, and state what it supports.

<p align="center">
  <img src="docs/images/agentic-spliceai-evidence-over-time.svg" width="860" alt="Two candidate splice sites tracked left to right as agents gather evidence. Both start at a similar score from the model. A cryptic exon in a patient gene rises as a published report, then patient RNA-seq, then a clinical association support it. A site that looked disease-specific falls instead: the expression agent finds the same junction in healthy controls and no clinical association is found."/>
</p>

***Figure 4.** Why validation is a re-scoring step and not a reporting one. Evidence cuts both ways, and the second candidate is the reason the layer is worth building: without it, a plausible-looking site stays plausible.*

## The four questions

| | The question it asks | Status | Go deeper |
|---|---|---|---|
| **M1** | Where are the sites a curated annotation describes? | built, benchmarked | [notes](examples/meta_layer/docs/m1/README.md) · [code](examples/meta_layer/m1/) · [results](docs/meta_layer/results/m1_canonical.md) |
| **M2** | Which sites are used in one context and not another? | built, benchmarked | [notes](examples/meta_layer/docs/m2/README.md) · [code](examples/meta_layer/m2/) · [results](docs/meta_layer/results/m2_alternative.md) |
| **M3** | What is here that nobody has written down? | a first ranker of candidate sites is built; still work in progress, with the current focus on M4 | [notes](examples/meta_layer/docs/m3/README.md) · [code](examples/meta_layer/m3/) · [results](docs/meta_layer/results/m3_novel.md) |
| **M4** | What changes when the regulatory state changes? | active research | [notes](examples/meta_layer/docs/m4/README.md) · [code](examples/meta_layer/m4/) · [labels](examples/data_preparation/m4/README.md) |

The models share one training script and one architecture, described in [model variants](docs/meta_layer/methods/00_model_variants_m1_m4.md) and under [`examples/meta_layer/shared/`](examples/meta_layer/shared/).

Measured results for all four are on the [results pages](docs/meta_layer/results/README.md), which carry the evaluation protocol alongside each number. The short version: the base and meta layers are built and benchmarked, the agentic layer is the current frontier, and isoform discovery is what the rest is for.

## Where to start

| | |
|---|---|
| **[Vision](docs/vision.md)** | What novel isoform discovery is for, and why annotations being incomplete is a drug-discovery problem |
| **[Capabilities](docs/capabilities.md)** | What runs today, component by component |
| **[Architecture](docs/architecture/README.md)** | The layers in detail, with the [five-band workflow](docs/architecture/workflow.md) and the directory structure |
| **[Results and findings](docs/meta_layer/results/README.md)** | Measured performance for M1 to M3, with evaluation protocols |
| **[Quick start](docs/QUICKSTART.md)** | First predictions, the Bioinformatics Lab UI, the research agent |
| **[Roadmap](docs/ROADMAP.md)** | Phases, deliverables and what is planned next |

## Get started

```bash
git clone https://github.com/pleiadian53/agentic-spliceai.git && cd agentic-spliceai
mamba env create -f environment.yml    # or: conda env create -f environment.yml
conda activate agentic-spliceai
pip install -e ".[dev]"
```

```bash
# predict splice sites for a few genes
agentic-spliceai-predict --genes BRCA1 TP53 UNC13A

# browse genes, inspect predictions, compare models (http://localhost:8005)
python -m server.bio.app

# a literature report on a splicing question
nexus "Alternative splicing mechanisms in cancer" --pdf
```

Agent and LLM features need API keys: copy `.env.example` to `.env` and fill in what you plan to use. Full setup, including GPU pods, is in the [setup guide](docs/SETUP.md).

## What is in the repository

| Path | Contents |
|---|---|
| `src/agentic_spliceai/` | The package: splice engine (base and meta layers), agents, analysis, server |
| `src/nexus/` | The research agent: planner, researcher, writer, editor |
| `examples/` | Real development scripts per topic, numbered in run order within each folder |
| `server/bio/` | The Bioinformatics Lab UI: gene browser, genome view, metrics dashboard |
| `foundation_models/` | An experimental sub-project with its own environment ([experiments](docs/foundation_models/experiments.md)) |
| `docs/` | The documentation site |

## Related projects

**Where this came from.**

- [Meta-SpliceAI](https://github.com/pleiadian53/meta-spliceai), the predecessor by the same author, holds the base and meta-layer research this grew out of.
- [Agentic AI Lab](https://github.com/pleiadian53/agentic-ai-lab) holds the Nexus research agent and the agentic workflows.

**Sibling labs asking M4's question on other data.** M4 asks what changes when a cell's regulatory state is perturbed. Two sibling projects ask the same kind of question about gene expression, each developing a different method for it.

| Project | What it develops | The link to M4 | Where to look |
|---|---|---|---|
| [ssl-lab](https://github.com/pleiadian53/ssl-lab) | Generative models built on self-supervised representations: a representation learned without labels is given a prior and a decoder, so it can generate the dataset an experiment would have produced | Both predict the outcome of a perturbation nobody has measured: there a population of cells, here the splice sites that change | [generating perturbed cell populations](https://github.com/pleiadian53/ssl-lab/tree/main/examples/perturbation_response) · [the method](https://github.com/pleiadian53/ssl-lab/blob/main/docs/generative_jepa/index.md) |
| [tabular-icl-lab](https://github.com/pleiadian53/tabular-icl-lab) | Tabular foundation models that learn in context: given a few measured examples, they predict the rest in one forward pass, with no training or tuning | The same few-shot setting M4 faces for a regulator with only a handful of measured effects | [in-context learning of genetic interactions](https://github.com/pleiadian53/tabular-icl-lab/tree/main/examples/perturbation_response) |

What carries across all three: hold out whole perturbations rather than rows, and describe a perturbation by features that can be computed for one never seen in training.

## Citation

If you use Agentic-SpliceAI, please cite the archived release. The concept DOI always resolves to the latest version.

> Chiu, Po-Hsiang (Barnett). (2026). *Agentic-SpliceAI: An open-source framework for adaptive splice-site prediction and novel isoform discovery*. Zenodo. https://doi.org/10.5281/zenodo.21696681

<details>
<summary>BibTeX</summary>

```bibtex
@software{chiu_agentic_spliceai_2026,
  author  = {Chiu, Po-Hsiang (Barnett)},
  title   = {{Agentic-SpliceAI}: An open-source framework for adaptive
             splice-site prediction and novel isoform discovery},
  year    = {2026},
  doi     = {10.5281/zenodo.21696681},
  url     = {https://github.com/pleiadian53/agentic-spliceai},
  note    = {ORCID: 0000-0001-8816-9799}
}
```

</details>

## License and acknowledgments

MIT License; see [LICENSE](LICENSE).

Base and foundation models: [SpliceAI](https://github.com/Illumina/SpliceAI) (Illumina), [OpenSpliceAI](https://github.com/Kuanhao-Chao/OpenSpliceAI) (Chao et al., Johns Hopkins), [Evo2](https://github.com/ArcInstitute/evo2) (Arc Institute). The Nexus research agent comes from [Agentic AI Lab](https://github.com/pleiadian53/agentic-ai-lab). LLM workflows run on the OpenAI and Anthropic APIs.

Questions and bug reports: GitHub Issues, or barnettchiu@gmail.com.
