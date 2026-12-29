# Stage 8: Running on a GPU pod (optional)

**Applies to:** stages 2 to 6 and 9 to 11, when run genome-wide

Every stage in this series runs on a laptop for a few genes. Genome-wide is another matter. Building a training cache reads nine evidence tracks at every nucleotide of more than ten thousand genes, and training then makes dozens of passes over it. That calls for a GPU, tens of gigabytes of local evidence files, and many hours of unattended running.

This project rents that capacity by the hour from RunPod and sets it up with SkyPilot. This page describes the pattern. The model commands themselves do not change from the earlier stages; they are only wrapped in scripts that run them on the rented machine.

!!! info "Set up the accounts first"
    Creating the accounts and installing SkyPilot is covered in [RunPods setup](../../getting_started/RUNPODS_SETUP.md). This page assumes that is done.

## Two terms

A **pod** is a rented machine with a GPU. It is billed while it runs, and everything on its own disk is lost when it is shut down.

A **network volume** is storage that outlives the pod. Anything expensive to produce goes there: base scores, the track cache, training caches, trained models. A new pod mounts the same volume and finds the work of the previous one.

Almost everything on this page follows from that division: compute is temporary, the volume is permanent.

## The pattern

### 1. Start a pod

```bash
python ops/compute_check.py        # what does this machine have? is a pod needed at all?
python ops/provision_cluster.py    # start a pod with the project installed and the volume mounted
```

The first time, upload the reference data to the volume with `python ops/provision_cluster.py --stage-data`. `ops/stage_data.py` copies further directories to a running pod. The [`ops/` README](https://github.com/pleiadian53/agentic-spliceai/blob/main/ops/README.md) lists the options, including larger GPUs.

### 2. Connect the working directory to the volume

The project's scripts use paths such as `data/…` and `output/…`, relative to the directory they are run from. On a fresh pod those directories are empty, because the real files are on the volume. `shared/ops_bootstrap_pod.sh` fixes this by linking `data/` and `output/` to the volume, and then checks that the files a run will need are actually reachable. Every runner below calls it first.

This step matters more than it looks. Without it, a script that cannot find the base scores does not stop. It fills in placeholder values and trains anyway.

### 3. Run detached

A long job is started so that it survives the connection dropping, with its output going to a log file:

```bash
nohup bash examples/meta_layer/m1/ops_train_m1s_pod.sh > <volume>/output/meta_layer/m1s_train.log 2>&1 &
tail -f <volume>/output/meta_layer/m1s_train.log
```

Keep the log on the volume, so it survives the pod. The runners call Python with `-u`, so the log is written line by line and can be followed as the job runs.

### 4. Collect, then shut down

Results are written to `output/meta_layer/…` on the volume. Copy the small files (result files, logs, the model) back to your own machine for [Stage 7](07_reporting.md), then shut the pod down:

```bash
sky down <cluster-name> -y
```

Do this as soon as the outputs are safe. An idle pod costs the same as a busy one.

## The runners

All are under [`examples/meta_layer/`](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/).

| Runner | What it runs | Result |
|---|---|---|
| `m1/ops_train_m1s_pod.sh` | Stage 4: `shared/01_train_sequence_model.py --mode m1` | the M1-S model directory |
| `m2/ops_train_m2s_pod.sh` | Stage 5: the same script with `--mode m2` and the Ensembl base scores | the M2-S model directory |
| `m1/ops_eval_m1s_pod.sh` | Stage 6: `shared/02_evaluate_sequence_model.py --build-cache` | `eval_results.json` |
| `m2/ops_eval_alt_sites_pod.sh` | Stage 6: `m2/01_evaluate_alternative_sites.py`, for either model against Ensembl or GENCODE | the alternative-site results |
| `m2/ops_eval_tissue_pod.sh` | Stage 6: per-site outcomes, then `m2/02_evaluate_tissue_stratified.py` | `tissue_stratified.json` |
| `m1/ops_ablation_m1s_pod.sh`, `m2/ops_ablation_m2s_pod.sh` | the evaluation repeated with groups of evidence removed | `eval_ablation_*.json` |
| `m3/ops_train_m3_pod.sh` | Stage 10: `shared/01_train_sequence_model.py --mode m3` | the M3-S model directory |
| `m3/ops_eval_m3_novel_pod.sh` | Stage 11: the cache-building step of `m3/01_evaluate_m3_novel.py` | the evaluation cache |

The training runners use 50 epochs at most, 100,000 windows per epoch and a patience of 10.

!!! warning "Say `--device cuda` when running a script directly"
    The runners set the device. If you call a training or evaluation script yourself on a pod, pass `--device cuda`. Some of the evaluation scripts default to the CPU, and a job quietly running on the CPU of a GPU machine wastes the whole rental.

## What belongs on the volume

| Kept on the volume | Produced at | Why it is worth keeping |
|---|---|---|
| `…/precomputed/` base scores | [Stage 2](02_base_scoring.md) | hours of base-model inference |
| the track cache | [Stage 3](03_feature_engineering.md), part A | about 17 GB of downloads |
| the junction and peak tables | Stage 3, part A | needed by every cache build |
| training and evaluation caches | Stages 4, 6, 10, 11 | the slowest step of each stage |
| model directories | Stages 4, 5, 10 | the result |

Because these persist, a second run on a new pod skips straight to the step that changed.

## Size the job from the container, not the machine

A pod is a container on a larger machine, and tools such as `free` report the larger machine's memory. The limit that actually applies is the container's, which can be a tenth of that. Before starting many parallel workers, read the real limit:

```bash
cat /sys/fs/cgroup/memory.max    # bytes available to this pod
```

Choosing the number of workers from the wrong figure is the usual reason a cache build is killed partway through.

Back to the [series overview](README.md), or on to [reporting and promotion](07_reporting.md) with the files you collected.
