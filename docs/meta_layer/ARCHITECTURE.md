# Meta-layer system architecture

This page shows the meta layer as a system: what goes in, what is computed once and reused, how one network serves several questions, how results are judged, and where the models are used.

It is the map. For the network itself, with its two encoders and the blend, read [how the meta layer works](../system_design/meta_layer_architecture.md). For what each model asks, read [the four models](methods/00_model_variants_m1_m4.md).

![Five layers read top to bottom: what goes in; two readings of every nucleotide computed once, from a pluggable base model and an evidence extractor; one network asked four questions, M1 to M4; how it is judged; and where it is used](../images/meta-layer-system-architecture.svg)

***Figure 1.** The meta layer as five layers, read from top to bottom. The base model is frozen and its scores are computed once. Layers 3 to 5 all read the same three-score format, so a base model can be swapped without changing their code. M4 is the one model whose output is a change, not a score.*

---

## 1. What goes in

| Input | Role |
|---|---|
| **Genome sequence** | windows of DNA, the one thing every component reads |
| **Annotations** | catalogues of known splice sites (MANE, Ensembl, GENCODE). They supply training labels, and [which one is used is a modelling decision](methods/02_annotation_driven_splice_prediction.md) |
| **Measured evidence** | conservation across species, chromatin state, RNA-seq junction reads, protein binding |
| **Perturbation experiments** | RNA sequencing of treated and control cells, from which the labels for M4 are built |

## 2. Two readings of every nucleotide, computed once

Before any meta model is trained, two things are computed for every position and stored.

**The base model's scores.** A sequence model gives each nucleotide three probabilities: donor, acceptor, neither. The base model is a slot: any model that returns those three numbers can fill it.

![Four base models feeding one output contract of three probabilities per nucleotide, consumed by the meta layer, evaluation, variant scoring and the Lab UI](../images/base-model-slot.svg)

***Figure 2.** The base model is a slot. Any model that returns a donor, acceptor and neither probability for every nucleotide can fill it. Everything on the right reads that same table, so adding a base model is a registration step and nothing downstream has to change. One caveat: a meta model learns from one base model's scores, so pairing it with a different base model means retraining it.*

**The evidence channels.** An extractor aligns each measured track to the sequence, giving nine values per nucleotide.

Both are written, with the sequence and the labels, to a **gene cache**: one file per gene, packed into larger shards for training. The base model is frozen, so its scores never need recomputing while meta models are trained and compared.

| Component | Code |
|---|---|
| Base-model contract and registry | `src/agentic_spliceai/applications/base_layer/` |
| Evidence extractor | `src/agentic_spliceai/splice_engine/features/dense_feature_extractor.py` |
| Gene cache and shards | `src/agentic_spliceai/splice_engine/meta_layer/data/` |

## 3. One network, four questions

A single small network reads the sequence, the base scores and the evidence channels, and returns refined scores in the base model's own format. It is trained separately for each question.

| Model | Question | Labels |
|---|---|---|
| **M1** | is this a site every reference lists? | MANE |
| **M2** | is this a site outside the reference transcript? | Ensembl |
| **M3** | is this a site in no annotation? | RNA-seq junction reads |
| **M4** | how does splicing change under a perturbation, and which sites does it induce? | paired experiments |

M1 to M3 share the three-score output. M4 predicts a change in usage instead and takes the cause of the change as an extra input, which is why it is drawn apart.

| Component | Code |
|---|---|
| The network | `src/agentic_spliceai/splice_engine/meta_layer/models/meta_splice_model_v3.py` |
| Loading a trained model | `src/agentic_spliceai/splice_engine/meta_layer/models/loader.py` |
| Training | `examples/meta_layer/shared/01_train_sequence_model.py` |

→ [How the network works](../system_design/meta_layer_architecture.md) · [what each model asks](methods/00_model_variants_m1_m4.md) · [M4K-S](methods/07_m4_perturbation_response.md)

## 4. How it is judged

Four rules apply to every reported number.

- **Every position counts.** Scores are computed over all nucleotides of the test genes, with no sampling of the background.
- **Each model at its own operating point.** A base model and a meta model are compared at their own best thresholds, never at a shared fixed cutoff.
- **Held-out genes.** Test genes sit on chromosomes never used in training, and genes with close sequence relatives in the training set are removed.
- **Independent truth for discovery.** A model that looks for unannotated sites is scored against evidence it never trained on.

| Component | Code |
|---|---|
| Streaming evaluation | `src/agentic_spliceai/splice_engine/eval/streaming_metrics.py` |
| Operating points | `src/agentic_spliceai/splice_engine/eval/operating_points.py` |
| Novel-site ranking | `src/agentic_spliceai/splice_engine/eval/novel_site_ranking.py` |

→ [How the numbers are computed](../workflows/meta_layer/06_evaluation.md) · [results](../results/meta_layer/README.md)

## 5. Where it is used

| Consumer | What it does with the scores |
|---|---|
| **Lab UI** | shows base and meta scores along a gene, ranks candidate novel sites per gene, and reports metrics |
| **Variant scoring** | scores a reference sequence against an altered one |
| **Agentic layer** | takes candidate sites and gathers outside evidence about them |

Because layers 3 to 5 all read the same three-score format, none of them needs to know which base model produced the scores underneath.

## Three decisions that shape the whole system

| Decision | Consequence |
|---|---|
| **Freeze the base model** | its scores are computed once; any base model can be swapped in; the meta layer stays small |
| **Keep the base model's output format** | evaluation, variant scoring and the interface work on base and meta scores alike |
| **One network, trained per question** | the role of a piece of evidence can differ between questions, as junction reads do between M2 and M3 |

## Where to go next

| To | Read |
|---|---|
| understand the network and the blend | [how the meta layer works](../system_design/meta_layer_architecture.md) |
| see what was measured | [results](../results/meta_layer/README.md) |
| train or evaluate a model | [workflow series](../workflows/meta_layer/README.md) |
| follow the reasoning behind the design | [design discussions](discussion/README.md) |
