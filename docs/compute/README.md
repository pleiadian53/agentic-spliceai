# Compute Resources

Guides for managing compute resources across local development and remote GPU training.

---

## Documents

| Document | Description |
|---|---|
| [`ops/` package](https://github.com/pleiadian53/agentic-spliceai/blob/main/ops/README.md) | GPU cluster tools built on SkyPilot and RunPod (below) |
| [GPU pods workflow](../workflows/meta_layer/08_gpu_pods.md) | Running meta-layer training and evaluation on a pod |
| [remote_training_options.md](remote_training_options.md) | Modal vs SkyPilot vs RunPods — programmatic remote training comparison |

## The `ops/` package

| Script | What it does |
|---|---|
| `ops/compute_check.py` | Report device, VRAM, RAM and free disk, on the laptop or a pod |
| `ops/provision_cluster.py` | Start a reusable GPU cluster for interactive work |
| `ops/stage_data.py` | Copy local data to a running cluster's network volume |
| `ops/run_pipeline.py` | Run one script on a remote GPU (a dry run unless `--execute` is given) |
| `ops/gpu_runner.py` | Library behind `run_pipeline.py` |

Settings are in `ops/configs/gpu_config.yaml`. Pods bill while they run, so tear the cluster down when the outputs are safe: `sky down <cluster-name> -y`.

## Related Resources

| Location | Description |
|---|---|
| [getting_started/RUNPODS_SETUP.md](../getting_started/RUNPODS_SETUP.md) | RunPods first-time setup guide |
| `runpods.example/docs/` | RunPod-specific reference (SSH, rsync, pod env setup) |
| `foundation_models/docs/training/deepspeed_training.md` | DeepSpeed configs for A40/A100 training |

## Development Principle

**Local-first, remote-when-proven.** Always develop and validate the full training workflow locally on small/synthetic data before offloading to remote GPU. Remote compute should only be used when the pipeline is known to work end-to-end. This minimizes wasted GPU cost and debugging-over-SSH friction.
