# Products

A **product** is an application that has become a commitment to users: something that can be installed and run, with a stable interface, versioned model files, measured performance and documented limits.

**There are no products yet.** The project's work is at the level of [applications](../applications/README.md), and this page records what it would take for one of them to become a product.

## Applications and products

| | [Application](../applications/README.md) | Product |
|---|---|---|
| **What it claims** | "Here is an approach you could use" | "Here is something you can run" |
| **Where the code lives** | `examples/<topic>/`, with a specification under `docs/applications/<name>/` | `src/agentic_spliceai/applications/<name>/` |
| **Interface** | whatever suits the exploration | stable and public |
| **Tests** | informal | the inference path is covered |
| **Model files** | optional | versioned, with metadata |
| **Comparison with a baseline** | good to have | required |
| **Running it** | may need the training setup | inference runs without any training infrastructure |
| **Maintenance** | best effort | an ongoing commitment |

An application is a bet on a method. A product is a promise to the people who use it.

## What promotion requires

An application becomes a product only when all six of these hold. Each is a yes-or-no gate.

1. **Code.** The implementation lives under `src/agentic_spliceai/applications/<name>/`, not under `examples/`, and has a stable public interface. Changing a signature is a breaking change.
2. **Evaluation.** It is benchmarked against at least one published baseline, and the result can be reproduced from a clean environment with a documented command.
3. **Tests.** The test suite covers the inference path. Covering the training path as well is welcome and not required.
4. **Deployment.** There is a command-line entry point in `pyproject.toml`, or a public function with a stable signature. Inference does not depend on anything used only for training.
5. **Model files.** Trained models are versioned with their metadata: random seed, data version, training configuration, and performance on the benchmark. They are stored outside git.
6. **Documentation.** A page at `docs/products/<name>/README.md` says what the product does and does not do, how to install it and run a first prediction, what performance to expect and how uncertain that figure is, and where it fails. A notebook shows it working end to end on a new input.

## Closest candidates

| Candidate | Tier today | What is missing |
|---|---|---|
| [Canonical splice prediction](../applications/canonical_splice_prediction/README.md) | Mature application | versioned model files, tests on the inference path, product-level documentation |
| [Bioinformatics Lab UI](../applications/bioinformatics_lab_ui/README.md) | Mature application | a stable interface contract, a deployment guide, hosting, tests on the inference path |
| [Variant effect analysis](../applications/variant_analysis/README.md) | Active application, paused | a command-line entry point, versioned model files, tests, and labels to validate against |

None of these is being prepared for promotion. Promotion is a deliberate decision, because it brings a maintenance commitment with it.

## Demotion

A product can go back to being an application. That is the right move when a dataset it depends on changes, when its comparison with a baseline no longer holds, or when a dependency breaks its inference path. A product that has quietly gone stale is worse than an honest demotion.

## Adding a product

When an application meets all six requirements:

1. Check each requirement and write down the evidence for it.
2. Move the implementation into `src/agentic_spliceai/applications/<name>/`, keeping the public interface stable.
3. Add the command-line entry point to `pyproject.toml`.
4. Add tests for the inference path.
5. Version the trained models, each with a manifest of seed, data version, configuration and metrics.
6. Write `docs/products/<name>/README.md` as described above.
7. Add the product to this page.
8. Mark the application's specification as graduated, with a link to the product page.

## See also

- [Applications](../applications/README.md): the ledger of applications and their maturity tiers
- [Roadmap](../ROADMAP.md): what each phase delivers and where it stands
