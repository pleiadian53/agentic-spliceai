# Getting started

This page gets the Lab running and explains the one thing that surprises people: most of it works on any gene straight away, but three features need data prepared first.

## Launch

```bash
conda run -n agentic-spliceai python -m server.bio.app
# then open http://localhost:8005/
```

The same command takes an action word, which is the safe way to restart:

```bash
python -m server.bio.app restart   # stop whatever is running, then start
python -m server.bio.app stop
python -m server.bio.app status    # is it running, and is the process ours?
```

The Lab listens on your own machine only. To open it from another device, start it with `BIO_LAB_HOST=0.0.0.0`. It has no login, so do that only on a network you trust.

??? note "Why not stop it with `kill`?"
    While developing, the server restarts itself when its code changes. To do that it runs as two processes sharing one port, and killing one makes the other start it again. `stop` signals the right one and waits for the port to be free. It also refuses to stop a process that is not the Lab.

## What works straight away, and what needs data first

| Feature | Works on any gene? | What it needs |
|---|---|---|
| Gene Browser | yes | nothing |
| Genome View, base model only | yes | nothing |
| Variant Effect | yes | nothing |
| **Genome View with a meta model laid over** | only prepared genes | one evidence file per gene |
| **Novel Site Explorer** | only held-out genes | the evaluation data of the novel-site model |
| **Annotation rows under the Genome View** | yes, once built | one site table per annotation |

When something is missing, the Lab says so and names the command that builds it. The annotation rows are the exception: without their tables the chart still draws, with no rows under it.

### Prepare a gene for the meta overlay

A meta model reads measured evidence (conservation, chromatin, sequencing reads and so on) as well as sequence. That evidence is collected once per gene and saved. A set of well-known genes is already prepared. To add one:

```bash
python examples/UI_integration/02_build_showcase_feature_cache.py --genes TARDBP
```

The evidence comes from large public track files. Add `--download-tracks` the first time to keep a local copy, which makes later genes faster and removes the dependence on a network connection.

!!! note "A gene is skipped, not saved, if evidence cannot be read"
    If one of the tracks cannot be read while a gene is being prepared, that gene is left out and the log says `SKIPPED on channel-extraction failure`. A file is never written with a gap in it. If a gene you asked for is missing afterwards, look for that line.

### Build the annotation rows

```bash
python examples/data_preparation/05_build_annotation_track_parquets.py
```

This is a one-off and takes seconds.

## Two kinds of saved work

The Lab keeps two different things, and both are loosely called "the cache".

| | Evidence files | Finished predictions |
|---|---|---|
| What is kept | the measured evidence for one gene | a model's scores for one gene |
| Where | on disk | in memory |
| Made by | `02_build_showcase_feature_cache.py` | the first request for that gene |
| Survives a restart | yes | no |

Evidence comes first. Asking for a prediction never creates an evidence file, because the base model does not read evidence at all.

A first request for a gene takes a few seconds while the model runs. After that the same gene returns at once, and moving a threshold slider is immediate: the scores are kept, and only the counting is redone.

## Before showing the Lab to someone

Finished predictions are lost on restart. So start the Lab, load the genes you plan to show, and then leave it running.

```bash
# base model: any gene
for g in BRCA1 TP53 SERPINA1 TARDBP UNC13A STMN2; do
  curl -s "http://localhost:8005/api/genome/$g/predict?model=openspliceai" -o /dev/null
done

# novel-site candidates
for g in DHX29 ATP6V1A TPR; do
  curl -s "http://localhost:8005/api/novel/$g/candidates?top_k=20" -o /dev/null
done

# base and meta together, for the prepared genes
python examples/UI_integration/07_warm_ui_cache.py
python examples/UI_integration/07_warm_ui_cache.py --genes TP53 SOD1   # or a set of your own
```

If the last script reports a failure, read which request failed. A base-model failure means the server or the gene symbol. A meta-overlay failure means the gene has no evidence file, and the script prints the command to build one.

### Check what is loaded

```bash
curl -s http://localhost:8005/api/debug/cache | jq
```

This lists what each store holds, oldest first, and which models are in memory. It answers two things the screen does not: whether the genes you loaded are still there (each store holds a fixed number, and browsing can push an early one out), and whether a model is loaded yet (the first use of a model is the slow part).

!!! note "For development"
    This address reports internal state: gene symbols and model names, no file paths. Start the Lab with `BIO_LAB_DEBUG=0` to remove it.

## A quick check that the pages load

```bash
for p in / /metrics /genome/TARDBP /novel/DHX29 /variant; do
  echo "$p -> $(curl -s -o /dev/null -w '%{http_code}' "http://localhost:8005$p")"
done
```

Five `200`s mean the pages load. They do not mean a given gene has evidence or novel-site data: that is checked per gene, when you ask for it.

**Next: [Gene Browser](01_gene_browser.md)**
