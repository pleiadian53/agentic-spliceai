> Running the experimental foundation-model sub-project. Setup details are in [`foundation_models/README.md`](https://github.com/pleiadian53/agentic-spliceai/blob/main/foundation_models/README.md).

# Foundation model experiments

Explore foundation model embeddings for splice site prediction (experimental sub-project):

```bash
# Check hardware feasibility
python examples/foundation_models/01_resource_check.py

# Run full pipeline with synthetic data (no GPU needed, <30s)
python examples/foundation_models/02_synthetic_training_pipeline.py

# Orchestrate real pipeline (dry-run first)
python examples/foundation_models/05_run_pipeline.py --dry-run
python examples/foundation_models/05_run_pipeline.py --local-only  # synthetic data
python examples/foundation_models/05_run_pipeline.py --execute      # real GPU (costs $)
```

**Cloud deployment** (SkyPilot + RunPod):

```bash
# Extract Evo2 embeddings on A40 GPU
sky launch foundation_models/configs/skypilot/extract_embeddings_a40.yaml

# Train exon classifier
sky launch foundation_models/configs/skypilot/train_classifier_a40.yaml
```

**Hardware requirements:**

| Task | M1 Mac (16GB) | A40 (48GB) | A100 (80GB) |
|------|---------------|------------|-------------|
| Evo2 7B embeddings | ~100 bp/s (INT8) | ~10K bp/s | ~10K bp/s |
| Classifier training | CPU only | Full precision | Full precision |
| Evo2 40B | Not feasible | Tight | Comfortable |

**See**: [`foundation_models/README.md`](https://github.com/pleiadian53/agentic-spliceai/blob/main/foundation_models/README.md) for detailed setup

### Splice Site Prediction
