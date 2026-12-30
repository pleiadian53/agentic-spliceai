# Architecture

Agentic-SpliceAI is built in layers. A base model scores every nucleotide of a sequence. A meta layer refines those scores with measured evidence. An agentic layer checks the resulting candidates against what has been published and measured. This page shows how the layers fit together and where to read about each one.

!!! warning "The agentic layer is drawn as designed, not as built"
    The Nexus research agent and the shared language-model infrastructure exist. The literature, expression and clinical agents that would check candidates are planned. See [agentic layer architecture](../system_design/agentic_layer_architecture.md).

![A five-band architecture stack read bottom to top: RNA sequence and evidence tracks, a pluggable base layer of splice-site predictors, a shared multimodal representation carrying four heads (M1 canonical, M2 alternative, M3 novel, M4 perturbation-induced), an agentic layer of literature, expression, clinical and structure agents that sends evidence back down, and validated novel isoforms as the output.](../images/agentic-spliceai-architecture.svg)

***Figure 1.** The system, read from the bottom up. A base model scores the sequence; one shared representation combines those scores with conservation, chromatin and RNA-seq evidence; four heads sit on it, one per question asked about a site; and agents check each candidate against evidence published and measured since the model was trained.*

## The layers

| Layer | What it does | What it hands on | Status | Read |
|-------|--------------|------------------|--------|------|
| **Base layer** | Scores every nucleotide as donor, acceptor or neither, from the DNA sequence alone, with whichever registered model fills the slot | Per-nucleotide scores | Done | [Base layer](../base_layer/README.md), [design](../system_design/base_layer_architecture.md) |
| **Multimodal evidence** | Gathers what has been measured at each position: conservation, histone marks, chromatin accessibility, junction reads, RBP binding, and columns computed from the base scores | Feature tables per position, and channels along a sequence window | Done | [Multimodal evidence](../multimodal_feature_engineering/README.md) |
| **Meta layer** | Refines the base scores with the evidence. Four model families, one for each question about a site: canonical, alternative, novel, and changed by a disturbance | Refined scores and ranked candidates | Active research | [Meta layer](../meta_layer/README.md), [system view](../meta_layer/ARCHITECTURE.md), [design](../system_design/meta_layer_architecture.md) |
| **Agentic layer** | Checks candidates against literature, expression and clinical data, and reports the reasoning | Validated candidates with their evidence | Planned | [Design and status](../system_design/agentic_layer_architecture.md) |

Beside the layers sits the **foundation models** sub-project, which is experimental. It extracts embeddings from genomic foundation models and trains classifiers on them, and one of those classifiers is registered as a base model. See [foundation models](../foundation_models/README.md).

Where each layer stands in the plan is on the [roadmap](../ROADMAP.md).

## How data moves

![Genomic resources feed the base layer, where one registered model scores every nucleotide as donor, acceptor or neither. Those scores go two ways: straight to the meta layer, and into the evidence step, which combines them with measured tracks and produces feature tables and channels. The meta layer refines the scores with that evidence. Its refined scores are read directly by the Lab UI, variant analysis and novel site ranking, and are passed to the agentic layer, which is planned and drawn dashed, with a dashed arrow back to the meta layer for new evidence and retraining.](../images/architecture-data-flow.svg)

***Figure 2.** What each layer reads and what it passes on. Solid boxes and arrows exist today. The dashed box and the dashed arrow are the planned agentic layer and its feedback to the meta layer.*

1. **Genomic resources are resolved once, per model.** A reference genome, an annotation and model weights are looked up through a registry, so that each base model is always paired with the genome build and annotation it was trained on. See [resource management](../system_design/resource_management.md).
2. **The base model scores the sequence.** A gene is cut into blocks, each block is shown to the model with its surroundings, and three probabilities come back for every nucleotide. Genome-wide runs are chunked, checkpointed and saved per chromosome. See [how a prediction is computed](../base_layer/02_how_a_prediction_is_computed.md).
3. **Evidence is built in two forms.** The same measurements become per-position feature tables for tabular models and channels aligned with a sequence window for the sequence models. See [evidence for the sequence models](../multimodal_feature_engineering/04_evidence_for_sequence_models.md).
4. **A meta model reads all three inputs:** the sequence window, the base scores and the evidence channels. It blends its own output with the base model's in logit space, so the base model's signal is kept wherever the evidence has nothing to add. See [the meta layer as a system](../meta_layer/ARCHITECTURE.md).
5. **Refined scores are used directly.** The Lab UI draws them along a gene, variant analysis compares them between the reference and the alternate allele, and novel site ranking orders the positions that no annotation lists.
6. **Agents are meant to close the loop.** In the design, candidates go to agents that look for supporting literature and data, and what they find, together with new experimental data, returns to the meta layer as labels and evidence for retraining.

## Design decisions that shape the code

- **The base model is a slot.** Any model that returns a donor, acceptor and neither probability for every nucleotide can be registered, and nothing downstream changes. See [adding a base model](../base_layer/03_adding_a_base_model.md).
- **Evidence enters as modalities behind one protocol.** A new kind of evidence is a new modality: it declares its columns and its inputs, and the pipeline places it. See [the nine modalities](../multimodal_feature_engineering/02_the_nine_modalities.md).
- **Four questions, four purposes.** M1 to M4 share one network design and one set of evidence channels, and differ in their labels and in what they are allowed to see. See [what each model asks](../meta_layer/methods/00_model_variants_m1_m4.md).
- **Models and outputs are registered, not hardcoded.** Active models are named in one settings file, and every output folder carries a manifest that says what produced it. See [output management](../system_design/output_management.md) and [the configuration system](../system_design/configuration_system.md).
- **Results are judged on every position.** Splice sites are rare, so models are compared by precision and recall over all positions of held-out genes, background included. See [results and findings](../results/meta_layer/README.md).

## Where the code lives

| Path | Holds |
|------|-------|
| `src/agentic_spliceai/splice_engine/base_layer/` | Base model loading, prediction, the chunked genome workflow, artifacts |
| `src/agentic_spliceai/splice_engine/features/` | The modality protocol, the feature pipeline and the genome-scale feature workflow |
| `src/agentic_spliceai/splice_engine/meta_layer/` | The meta models, their training and inference, variant scoring |
| `src/agentic_spliceai/splice_engine/eval/` | Metrics, gene splits and novel-site ranking shared by the layers |
| `src/agentic_spliceai/splice_engine/resources/` and `config/` | The resource registry and the settings file |
| `src/agentic_spliceai/applications/` | The packaged command-line applications |
| `src/agentic_spliceai/registry/` | Manifests and the registry of output folders |
| `src/nexus/` | The research agent |
| `server/bio/` | The Bioinformatics Lab UI |
| `foundation_models/` | The foundation-models sub-project, with its own package and environment |
| `examples/` | The working scripts behind the data, models and results, by topic |
| `ops/` | Provisioning and running jobs on remote GPU machines |

The full directory tree is in the [structure guide](STRUCTURE.md), and the reasoning behind the package layout in [package organization](PACKAGE_ORGANIZATION.md).

## Related

- [The five-band workflow](workflow.md): the same system as a path from genomic resources to validated output
- [System design](../system_design/README.md): one page per layer, plus resources, configuration and outputs
- [Capabilities](../capabilities.md): what runs today, component by component
- [Roadmap](../ROADMAP.md): what each phase delivers and where it stands

---

Last updated: December 2026
