# The base layer

The base layer is where splice-site prediction starts. It takes a stretch of DNA and returns, for every nucleotide, how likely that nucleotide is to be a donor site, an acceptor site, or neither. Everything else in the system builds on that table of scores: the meta layer improves on it, variant analysis compares it before and after a change, and the Lab UI draws it.

## The base model is a slot

The base layer is not one model. It is a place where a model plugs in, and any model fits if it keeps one promise:

> For every nucleotide, return a donor probability and an acceptor probability. (Whatever is left over is the probability of "neither".)

![Several base models on the left, a small table of per-nucleotide donor, acceptor and neither probabilities in the middle, and the parts of the system that read that table on the right.](../images/base-model-slot.svg)

***Figure 1.** The base model is a slot. Any model that returns a donor, acceptor and neither probability for every nucleotide can fill it. Everything on the right reads that same table, so adding a base model is a registration step and nothing downstream has to change. One caveat: a meta model learns from one base model's scores, so pairing it with a different base model means retraining it.*

Three models are registered today, and they are quite different inside:

| Name | What it is | Genome build | Trained on |
|---|---|---|---|
| `openspliceai` | a convolutional network, five models averaged (PyTorch) | GRCh38 | MANE |
| `spliceai` | the original convolutional network, five models averaged (TensorFlow) | GRCh37 | GENCODE canonical transcripts |
| `splicebert_classifier` | a genomic foundation model (SpliceBERT) with a small classifier on top | GRCh38 | MANE |

The first two read DNA directly. The third first turns DNA into the foundation model's internal representation and then classifies that. From the outside they look the same: the same command runs them, and the same table comes back.

Here is one small gene scored by two of them.

![The gene DGCR6 with its five exons. Two panels show the scores OpenSpliceAI and the SpliceBERT-derived predictor give at the gene's eight annotated splice sites. All eight score well above 0.5 in both, and no other position does.](../images/base-layer-one-gene-two-models.svg)

***Figure 2.** The gene DGCR6 scored by two base models. Each stem is the score at one of the gene's eight annotated splice sites. Both models find all eight, and neither gives any other position in the gene a score above 0.5.*

The numbers in the results pages of this documentation were produced with OpenSpliceAI as the base model. That is one choice for the slot, not a property of the system.

## How the pieces fit

![A request names a predictor. The registry finds it. Shared steps extract gene sequences, cut them into windows with context, run the model and map the output to genome coordinates. The result is one table that the meta layer, evaluation and the Lab UI read.](../images/base-layer-components.svg)

***Figure 3.** The base layer on one page. A request names a model, the registry finds it, shared steps turn a gene into scores, and everything downstream reads one table. For a whole genome, a chunked workflow repeats the shared steps a few hundred genes at a time and can resume after a stop.*

## Pages in this section

Read them in order the first time. Each one says what you need to have read before it.

| Page | What you will learn |
|---|---|
| [1. Running a base model](01_running_a_base_model.md) | The commands and the Python calls, with one gene worked through from start to finish. |
| [2. How a prediction is computed](02_how_a_prediction_is_computed.md) | What happens between a gene name and a table of scores, and how the same steps scale to a whole genome. |
| [2a. Gene span, transcript span and pre-mRNA](02a_gene_span_and_transcript_span.md) | A supplement to page 2: what the model is given when a gene has several transcripts, and which scores that changes. |
| [3. Adding a base model](03_adding_a_base_model.md) | The promise a model has to keep, and the two ways to register one. The SpliceBERT-derived predictor is the worked example. |
| [4. Positions and coordinates](04_positions_and_coordinates.md) | What the `position` column means, how strand is handled, and how to check that scores land on the right base. |
| [5. When recall is low](05_when_recall_is_low.md) | The two reasons a base model can seem to miss sites, and how to tell them apart. |
| [6. Preparing data from the command line](06_data_preparation_cli.md) | Reference for the command that extracts genes, sequences and splice sites from an annotation. |

## Related pages

- [The meta-layer workflow](../workflows/meta_layer/README.md) uses the base layer at its second stage, where base scores are computed for every gene.
- [M1 to M4: four questions about a splice site](../meta_layer/methods/00_model_variants_m1_m4.md) explains what is built on top of the base scores.
- [Base-layer architecture](../system_design/base_layer_architecture.md) lists the modules and what each is responsible for.
