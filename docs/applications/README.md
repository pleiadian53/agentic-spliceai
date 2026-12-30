# Applications

An **application** is something a user can do with Agentic-SpliceAI: predict splice sites with a base model, build evidence tables, score a variant, look at a gene in the browser. This page is the ledger of those applications. For each one it says how mature it is, which scripts drive it, and where its specification is.

The [roadmap](../ROADMAP.md) answers "what comes next". The ledger answers a different question: what runs today, and how far can it be trusted. The biology and the translational motivation behind the applications are in [use cases](use_cases.md).

## Three goals

Every application serves one or more of the project's goals, and its specification says which:

1. **Adaptive splice prediction**: go beyond the splice sites of the reference transcripts, using context.
2. **Novel isoform discovery**: find splice sites, and then isoforms, that no annotation lists.
3. **Drug target identification**: turn those discoveries into targets that can be acted on.

## Maturity tiers

| Tier | What it means |
|------|---------------|
| **Incubating** | One or two scripts and a proof of concept, or a design with its data in place |
| **Active** | A workflow of several scripts with results and benchmarks |
| **Mature** | A stable driver, reproducible benchmarks, and other parts of the system that depend on it |
| **Experimental** | A sub-project with its own lifecycle, such as the foundation models |
| **Product** | A deployable commitment with a stable interface. None yet; see [products](../products/README.md) |

An application moves up a tier when the signals listed in its specification are met, and can move down when a benchmark stops reproducing or its driver falls out of use.

## Ledger

| # | Application | Goals served | Tier | Driving scripts | Specification |
|---|-------------|--------------|------|-----------------|---------------|
| 1 | Canonical splice prediction | Adaptive prediction | **Mature** | [`examples/base_layer/`](https://github.com/pleiadian53/agentic-spliceai/tree/main/examples/base_layer) | [canonical_splice_prediction/](canonical_splice_prediction/README.md) |
| 2 | Adaptive splice prediction (M1, M2) | Adaptive prediction | **Active** | [`examples/meta_layer/`](https://github.com/pleiadian53/agentic-spliceai/tree/main/examples/meta_layer) (`shared/`, `m1/`, `m2/`) | [adaptive_splice_prediction/](adaptive_splice_prediction/README.md) |
| 3 | Multimodal feature engineering | All goals | **Active** | [`examples/features/`](https://github.com/pleiadian53/agentic-spliceai/tree/main/examples/features) | [multimodal_features/](multimodal_features/README.md) |
| 4 | Genomic data preparation | All goals | **Active** | [`examples/data_preparation/`](https://github.com/pleiadian53/agentic-spliceai/tree/main/examples/data_preparation) | [genomic_data_preparation/](genomic_data_preparation/README.md) |
| 5 | Variant effect analysis | Adaptive prediction, drug targets | **Active**, paused | [`examples/variant_analysis/`](https://github.com/pleiadian53/agentic-spliceai/tree/main/examples/variant_analysis) | [variant_analysis/](variant_analysis/README.md) |
| 6 | Bioinformatics Lab UI | All goals | **Mature** | [`server/bio/`](https://github.com/pleiadian53/agentic-spliceai/tree/main/server/bio), [`examples/UI_integration/`](https://github.com/pleiadian53/agentic-spliceai/tree/main/examples/UI_integration) | [bioinformatics_lab_ui/](bioinformatics_lab_ui/README.md) |
| 7 | Novel splice site discovery (M3) | Isoform discovery | **Active** | [`examples/meta_layer/m3/`](https://github.com/pleiadian53/agentic-spliceai/tree/main/examples/meta_layer/m3), [`examples/data_preparation/m3/`](https://github.com/pleiadian53/agentic-spliceai/tree/main/examples/data_preparation/m3) | [novel_isoform_discovery/](novel_isoform_discovery/README.md) |
| 8 | Perturbation response (M4) | Adaptive prediction, drug targets | **Incubating** | [`examples/data_preparation/m4/`](https://github.com/pleiadian53/agentic-spliceai/tree/main/examples/data_preparation/m4), [`examples/meta_layer/m4/`](https://github.com/pleiadian53/agentic-spliceai/tree/main/examples/meta_layer/m4) | [M4K-S method](../meta_layer/methods/07_m4_perturbation_response.md) |
| 9 | Agentic validation | All goals | **Incubating** | [`examples/agentic_layer/`](https://github.com/pleiadian53/agentic-spliceai/tree/main/examples/agentic_layer), [`examples/nexus/`](https://github.com/pleiadian53/agentic-spliceai/tree/main/examples/nexus) | [agentic_validation/](agentic_validation/README.md) |
| 10 | Foundation model predictors | Adaptive prediction | **Experimental** | [`examples/foundation_models/`](https://github.com/pleiadian53/agentic-spliceai/tree/main/examples/foundation_models) | [foundation_model_predictors/](foundation_model_predictors/README.md) |

Notes on three rows:

- **Variant effect analysis (5)** works and is used by the Lab UI's variant page. Further development is paused because almost no variants come with a measured, per-position change in splicing to learn from. The [status page](https://github.com/pleiadian53/agentic-spliceai/tree/main/examples/variant_analysis/results/m4_variant_arm_status.md) gives the full account.
- **Novel splice site discovery (7)** covers sites, the first half of isoform discovery. Assembling sites into isoforms is [phase 9 of the roadmap](../ROADMAP.md).
- **Perturbation response (8)** is where M4 development continues: the response of each position to the loss of a splicing regulator. Its labels are built and its model is designed.

An application is named for what it lets a user do, not for a folder. One topic folder under `examples/` can feed several applications, and one application can draw on several folders.

## How to read a specification

Each specification (`docs/applications/<name>/README.md`) follows the same outline, from the [template](_template.md):

- **Problem**: the biological or computational question being answered
- **User-facing functionality**: what the application lets a user do
- **Goals served**: which of the three goals it advances
- **Driving examples**: the scripts under `examples/` that demonstrate it
- **`src/` surface**: the library modules it relies on
- **Evaluation**: benchmarks, baselines and metrics, with links to the results
- **Maturity tier**: the current tier and the signals that support it
- **Graduation signals**: what would move it to the next tier
- **Known limitations**: where it stops and how it fails

## Adding an application

An application gets a ledger entry when a topic under `examples/` has several scripts, a driver that others can run, reproducible benchmarks, and a clear statement of what it lets a user do.

1. Copy the [template](_template.md) to `docs/applications/<name>/README.md`.
2. Fill in each section, linking to the driving scripts, the `src/` modules and the results.
3. Add a row to the ledger above.
4. Link to it from the related pages under the matching topic in `docs/`.

## Promotion to product

No application is being promoted at present. A product is a commitment to users: a stable interface, versioned model files, benchmarked performance, tests on the inference path, and documented limitations. The catalog is at [products](../products/README.md) and is empty.

## See also

- [Use cases](use_cases.md): the biology and the translational motivation
- [Capabilities](../capabilities.md): what runs today, component by component
- [Roadmap](../ROADMAP.md): what each phase delivers and where it stands
- [`examples/`](https://github.com/pleiadian53/agentic-spliceai/tree/main/examples): the working scripts, by topic
