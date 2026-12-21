# Output & Results Management

A consistent way to put produced artifacts on disk, surface them via a
registry, and keep track of what's active vs superseded — so finding the
right model, eval, or audit never depends on memory.

This page is the **rulebook**. The live state lives in two files:

- [`src/agentic_spliceai/splice_engine/config/settings.yaml`](https://github.com/pleiadian53/agentic-spliceai/blob/main/src/agentic_spliceai/splice_engine/config/settings.yaml)
  — authoritative for the *runtime* (which base models / meta models the
  system loads). Read by `splice_engine/resources/`.
- `output/REGISTRY.md` — authoritative for *discovery* (everything physically
  in `output/`, regardless of whether it's promoted). Tracked locally; the
  rules below define what should be in it.

## Two kinds of "produced" things

The project distinguishes **outputs** from **curated results**:

| | Outputs | Curated results |
|---|---|---|
| **Where** | `output/<topic>/<artifact>/` | `examples/<topic>/results/` |
| **What** | Raw artifacts: model checkpoints, eval JSON, predictions, caches | Narrative summaries (markdown) + small key reference files |
| **Size** | Any (can be large) | Small (intentionally) |
| **Gitignored?** | `output/` is gitignored | Tracked in git |
| **Audience** | Code consumers, the registry | Humans reading the project |
| **Lifecycle** | Long-lived but rotatable | Permanent record of what was found |

An "output" is what a script produced; a "curated result" is the
human-facing story about it. A given finding usually has both.

## The `output/<topic>/<artifact>/` convention

- **Topic** = a major workstream. Current topics: `meta_layer`,
  `m4_benchmarks`, `exon_classifier`, `fm_scalars`, `gpu_runs`,
  `splice_classifier`, `bio_cache`. New workstream → new topic dir.
- **Artifact name** must be self-describing, and every version token must
  name the axis it belongs to. Good: `m1s.concat_fusion.cleanannot`,
  `mutsplicedb_m2s_encode_rbp_r50`. Bad: `experiment2`, `final_run`, `test` —
  and equally bad, a bare ordinal like `m1s_v4` that never says whether the
  `4` is an architecture, a corpus, or a run.
  Full rules: [Naming convention](../meta_layer/methods/naming_convention.md).
  Existing directories keep their historical names (`m1s_v4_cleanannot`);
  the decoder table in that page resolves them.
- For dated runs that are 1-of-N replicates, suffix the date:
  `openspliceai_GRCh38_20260303_141338/`.
- Inside an artifact dir, conventional files: `best.pt`, `config.pt`,
  `final.pt`, `eval_results.json`, `train.log` (training runs);
  `benchmark_metrics.json`, `delta_scores.json` (eval runs); a small
  `MANIFEST.md` is encouraged when the layout isn't obvious.

## Status taxonomy

A **tag**, never a path component. Status changes never move files.

| Tag | Meaning |
|---|---|
| `active` | Current best of its class; referenced by code/docs; promoted in `settings.yaml` (for models). |
| `baseline` | Kept as a historical reference for comparison (e.g. the `encode_rbp` corpus vs `cleanannot`). Not promoted. |
| `experimental` | Trained / produced but not yet plumbed through a runtime protocol. May graduate to `active` or be dropped. |
| `archived` | Kept for reproducibility; not referenced by current code/docs. |
| `placeholder` | Empty / pointer dir; the underlying work moved elsewhere (e.g. to a sibling project). |

`stale` is **not** a tag — it's a deletion candidate. If something is
stale, delete it (and remove its row from the registry).

## The two-layer registry

| Layer | File | What it tracks | Source of truth for |
|---|---|---|---|
| Runtime | `settings.yaml` | Only **active** models (`base_models:` + `meta_models:` blocks) | What the system loads at runtime |
| Discovery | per-artifact `MANIFEST.yaml` → generated `output/REGISTRY.md` | **Everything** in `output/` with a status tag | What's on disk + why |

No duplication: an `active` model appears in both, with the manifest's
`referenced_by` pointing at the `settings.yaml` block. Baselines /
experimental / archived artifacts only appear in the registry layer.

### Why not a single source

The runtime config is consumed by code (`resources/get_meta_model_config()`
returns a dict that's loaded as a model). It should stay small and
canonical. Bloating it with stale history would make the resolution layer
brittle and slow.

The discovery registry is for humans (and future-you in another session)
to find things without remembering. It naturally grows; it doesn't need
to be parseable by the runtime.

### Per-artifact MANIFEST.yaml

Every artifact dir under `output/<topic>/<artifact>/` carries a
`MANIFEST.yaml` describing its status, provenance, and notes. **The
presence of a MANIFEST is what defines a directory as an "artifact"**
— the registry tooling walks `output/` looking for them and stops
descending past each one.

Schema (handled by [`agentic_spliceai.registry.Manifest`](https://github.com/pleiadian53/agentic-spliceai/blob/main/src/agentic_spliceai/registry/manifest.py)):

```yaml
# output/<topic>/<artifact>/MANIFEST.yaml
status: active                # required: active | baseline | experimental | archived | placeholder
produced_by:                  # required: command(s) or script(s) that produced this
  - examples/meta_layer/shared/01_train_sequence_model.py --mode m1
superseded_by: null           # null, or the name of the replacement artifact
created: 2026-05-23           # optional: ISO date
notes: >                      # one-paragraph human description
  Canonical M1-S. Held-out macro PR-AUC 0.991 vs base 0.982, exact over
  every position; at F1-opt, P/R/F1 ≈ 0.97. Promoted in settings.yaml.
tags:                         # optional: free-form labels for filtered views
  - demo:ui_integration
  - corpus:cleanannot
referenced_by:                # optional: code/docs that depend on this path
  - settings.yaml meta_models."m1s.concat_fusion.cleanannot"
  - examples/UI_integration/02_build_showcase_feature_cache.py
```

### Tag conventions

Tags are free-form `namespace:value` strings used for filtered views.
No enforced vocabulary, but the conventions in use:

| Namespace | Examples | What it means |
|---|---|---|
| `demo:` | `demo:ui_integration`, `demo:interview_2026` | Which presentation/demo this artifact appears in. Critical for multi-purpose presentations — `registry list --tag demo:interview_2026` shows only the rows relevant to that scenario. |
| `arch:` | `arch:concat_fusion`, `arch:xattn_fusion` | Which **neural architecture** the artifact embodies or evaluates. |
| `corpus:` | `corpus:cleanannot`, `corpus:neuronal_rbp`, `corpus:encode_rbp` | Which **feature/label build** it was trained or evaluated on. |
| `m3` / `m4` / `data_prep` / `eval` / `explainability` | (single-word) | Workstream or artifact role. |
| `foundation_models:` | `foundation_models:evo2`, `foundation_models:splicebert` | Which foundation model this is associated with. |
| `baseline` / `archived_sample` / `candidate_base_model` | (single-word) | Free-form role tags. |

When you introduce a new presentation or research direction, **mint a
new `demo:` or workstream tag** rather than overloading an existing one
— the registry list filter is the entire point.

!!! warning "Retired: the `meta:vN` tag"

    `meta:v4` / `meta:v3` / `meta:v2` meant "meta-layer model generation", but
    the ordinal tracked the **corpus** while the same ordinals in module names
    (`meta_splice_model_v3.py`, `meta_splice_v4_xattn.py`) tracked the
    **architecture**. Two unrelated axes, one token — and it had already
    produced a wrong label (`m3_v1` was tagged `meta:v1` though its `train.log`
    reads `Arch: v3, variant: M3-S` on the cleanannot corpus).

    Never mint a bare ordinal tag. Use `arch:` and `corpus:`, which name the
    axis they belong to. Full rules:
    [Model naming](../meta_layer/methods/naming_convention.md).

### Tool: `agentic_spliceai.registry`

The registry library + CLI lives at
[`src/agentic_spliceai/registry/`](https://github.com/pleiadian53/agentic-spliceai/tree/main/src/agentic_spliceai/registry/):

```bash
# Regenerate output/REGISTRY.md from all MANIFESTs
python -m agentic_spliceai.registry build

# Validate: every artifact has a MANIFEST; status values valid;
# `status: active` cross-checks against settings.yaml
python -m agentic_spliceai.registry validate

# Add a starter MANIFEST for a new artifact
python -m agentic_spliceai.registry add output/meta_layer/my_new_run \
    --status active \
    --produced-by "examples/meta_layer/shared/01_train_sequence_model.py --mode m1" \
    --tag arch:concat_fusion --tag corpus:cleanannot --tag demo:interview_2026

# Filtered listing — the multi-presentation lever
python -m agentic_spliceai.registry list --tag demo:interview_2026
python -m agentic_spliceai.registry list --status experimental
python -m agentic_spliceai.registry list --topic m4_benchmarks
```

`output/REGISTRY.md` is a **generated artifact** — never hand-edited.
Edit the underlying MANIFEST and re-run `build`.

The library API is importable for hooks/CI:

```python
from agentic_spliceai.registry import (
    Manifest, load_all_manifests, validate, build_registry,
)
```

## Path resolution — never hardcode

Modules and scripts MUST resolve output paths through the resource
manager, not by string-concatenating. Two main entry points:

```python
from agentic_spliceai.splice_engine.resources import (
    get_model_resources,   # base models: spliceai, openspliceai, ...
    get_meta_model_config, # meta models: m1s.concat_fusion.cleanannot, ...
)

# Base model resources (build, GTF, FASTA, weights dir, etc.):
res = get_model_resources("openspliceai")
gtf = res.get_registry().get_gtf_path()

# Meta model config (dir, name, notes, ...):
cfg = get_meta_model_config("m1s.concat_fusion.cleanannot")
checkpoint = Path(cfg["dir"]) / "best.pt"
```

Anything that breaks if you `mv output/meta_layer/m1s_v4_cleanannot ...`
is a violation. If the dir name needs to change, edit `settings.yaml`.

## Common operations

### Adding a new artifact

Two flows depending on how you got here:

**(a) You just ran a training script (or any producer) and a new dir
appeared under `output/<topic>/`.** Stub a starter manifest for it (and
any other unregistered dirs from the same session) with one command:

```bash
python -m agentic_spliceai.registry stub --tag corpus:cleanannot --tag m3
# Found 1 unmanaged dir(s).
#   stubbed: output/meta_layer/m3s_longread_aware/MANIFEST.yaml
#     (status=experimental, created=2026-06-01)
```

The stub writes a `MANIFEST.yaml` with `status: experimental`, today's
date (inferred from directory mtime), and whatever default tags you pass.
Then edit the manifest in place to fill in `produced_by`, `notes`, and
any artifact-specific tags. The intentional friction of editing is what
catches stale defaults.

Producer scripts do NOT write manifests themselves — they should focus
on their job. The stub command is the retroactive contract.

**(b) Targeted creation for a single known artifact:**

```bash
python -m agentic_spliceai.registry add output/<topic>/<name> \
    --status active \
    --produced-by "<script or command>" \
    --tag <namespace>:<value>
```

Then edit the generated `MANIFEST.yaml` to flesh out `notes` and
`referenced_by`.

After either flow:

1. If it's a model that downstream code should load, add it to
   `settings.yaml` under `base_models:` or `meta_models:`.
2. Regenerate the index: `python -m agentic_spliceai.registry build`.

### Promoting a model

1. Add (or update) the entry in `settings.yaml meta_models:`.
2. Edit the new model's `MANIFEST.yaml`: set `status: active`.
3. Edit the previous canonical's `MANIFEST.yaml`: set `status: baseline`
   and `superseded_by: <new-name>`. (Or delete the dir + manifest if you
   don't need it as a baseline.)
4. `python -m agentic_spliceai.registry build` to refresh `REGISTRY.md`.
5. **No file moves.** Anything depending on `get_meta_model_config()`
   keeps working.

### Demoting / superseding

1. Edit the manifest's `status` to `baseline` / `archived` / `placeholder`.
2. Set `superseded_by:` to the replacement name (if applicable).
3. Remove the entry from `settings.yaml` (if it was there).
4. `python -m agentic_spliceai.registry build`.
5. **No file moves.**

### Cleanup heuristic

Anything tagged `archived` and not load-bearing for ~2+ sessions is a
deletion candidate. Delete the directory (which includes its MANIFEST)
in one go, then re-run `build`. Before deleting, `grep -r <artifact_name>`
to confirm no live references.

`baseline` rows stay indefinitely — they exist precisely because we want
to compare against them.

### Validating the registry (CI-ready)

```bash
python -m agentic_spliceai.registry validate
```

Returns nonzero on:

- Any artifact-shaped directory under `output/<topic>/` lacking a MANIFEST
  (the most common case: you produced something and forgot to manifest it).
- A MANIFEST with an invalid status value or unparseable YAML.

Issues a warning (exit 0) on:

- `status: active` for an artifact whose name looks like a meta/base
  model but isn't in `settings.yaml`. Suggests the runtime integration
  is incomplete or the status should be `experimental`/`baseline`.
- `superseded_by:` pointing at an artifact name that doesn't exist.

## Discovery — common queries

The `list` subcommand handles most of these; otherwise, grep the
generated `REGISTRY.md`.

| Question | Command |
|---|---|
| "Where is M1-S?" | `grep m1s output/REGISTRY.md`. In code: `get_meta_model_config('m1s.concat_fusion.cleanannot')`. |
| "What's the pre-cleanannot baseline for comparison?" | `python -m agentic_spliceai.registry list --status baseline` |
| "What's in the interview demo?" | `python -m agentic_spliceai.registry list --tag demo:interview_2026` |
| "What's running for M3?" | `python -m agentic_spliceai.registry list --tag m3` |
| "What experiments did we run on MutSpliceDB?" | Registry → rows under `output/m4_benchmarks/` + `examples/variant_analysis/results/`. |
| "Why does this big `splice_classifier/` dir exist?" | Registry row → tag `experimental`, notes link to a BACKLOG item explaining the integration gap. |
| "What's in a sibling project's domain?" | Registry placeholders → e.g. `output/biomol_design/README.md` points at `protein-ml-lab`. |

## Curated results — `examples/<topic>/results/`

This is the **human-facing narrative layer**. One file per
result-worth-citing. Each file has:

- A title that names the experiment + model version
- A status banner near the top (active / superseded / re-run pending)
- Headline numbers (the 2–4 that matter)
- A pointer to the underlying output dir
- Honest caveats and what was *not* tested

Example: [`examples/variant_analysis/results/m4_benchmark_sweep.md`](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/variant_analysis/results/m4_benchmark_sweep.md)
documents the April 2026 MutSpliceDB + ClinVar sweep, with a 2026-05-31
validation banner at the top pointing at the v4 re-run results.

When a result is re-run with newer models, **don't overwrite the
narrative file** — add a `SUPERSEDED` banner with a pointer to the new
result. The history of how numbers evolved is itself useful.

## Conventions for new findings

When you produce a new finding worth keeping:

1. **Output goes in `output/<topic>/<name>/`** (raw artifacts).
2. **Registry row** added (status, produced-by, notes).
3. **Curated result** added at `examples/<topic>/results/<name>.md` if
   it's a publication-worthy finding (most metric/benchmark results
   qualify; sanity checks usually don't).
4. **If a model is promoted**: `settings.yaml` edit + previous version
   demoted in the registry.
5. **If a script + run produced something interesting that should
   become a reusable utility**: extract to `src/`, leave the
   experimental script as a use-case-driven example in `examples/`.

## What's NOT covered here

This doc is about **artifacts**. Adjacent concerns documented elsewhere:

- **Code organization** ([`../architecture/PACKAGE_ORGANIZATION.md`](../architecture/PACKAGE_ORGANIZATION.md))
- **Directory layout** ([`../architecture/STRUCTURE.md`](../architecture/STRUCTURE.md))
- **Resource resolution** for genomic data inputs (FASTA, GTF, etc.):
  [`resource_management.md`](resource_management.md)
- **Configuration**: [`configuration_system.md`](configuration_system.md)
- **Data inputs** — large reference data (FASTA, GTF, bigWigs) lives
  under `data/<source>/<build>/` with its own conventions.
- **Sessions / tasks** — private development log lives outside the
  repo's public docs.
