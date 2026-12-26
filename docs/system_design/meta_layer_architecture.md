# Meta Layer Architecture

**Purpose**: Refine a base model's splice-site scores with sequence and multimodal evidence
**Component**: `splice_engine/meta_layer/`, `splice_engine/features/`, `splice_engine/eval/`
**Status**: M1–M3 implemented; M4 is research, with no trained model yet

---

## The job, in one example

A base model reads DNA and gives every nucleotide three scores: donor, acceptor, neither. It was trained on canonical annotations, so it can score a real alternative site low. The numbers below are illustrative.

| Evidence at one position | Says |
|---|---|
| Base model | donor 0.05: probably not a site |
| DNA around it | a plausible donor motif |
| Conservation | the position is conserved |
| RNA-seq junctions | reads in normal tissues splice here |

The meta layer sees all four and returns the same kind of answer as the base model: one donor / acceptor / neither score per nucleotide. Keeping that format is the central design choice. Anything that consumes base-model scores (evaluation, variant scoring, the Lab UI) can consume meta-layer scores unchanged. M4 is the exception (below).

---

## Four models

| Model | Question | Trained on | Junction evidence is | Status |
|---|---|---|---|---|
| **M1-S** | Is this a canonical site? | MANE annotation | an input | promoted |
| **M2-S** | Is this a site, including alternative ones? | Ensembl annotation | an input | promoted |
| **M3-S** | Is this a site, when junctions may not be used as evidence? | junction-supported sites missing from annotations; annotated sites are masked out of the loss | the label | research |
| **M4** | How does splicing change under a perturbation? | perturbation experiments | the label | research, no model |

`-S` models score every nucleotide of a sequence. `-P` models (such as the M1-P XGBoost baseline) score pre-selected positions from a feature table; they are baselines. See [model variants](../meta_layer/methods/00_model_variants_m1_m4.md) and the [naming convention](../meta_layer/methods/naming_convention.md).

The junction column shows why these are separate models. If M3 received junction reads as input, it could copy its own label. So M3 drops the two junction channels, and novelty is decided afterwards by checking predictions against annotations ([M3 formulation](../meta_layer/methods/06_m3_novel_site_formulation.md)).

---

## Data flow

```mermaid
graph LR
    DNA[DNA window] --> BASE[Base model, frozen]
    BASE --> S[base scores]
    DNA --> M[Meta model]
    S --> M
    T[Multimodal tracks] --> X[DenseFeatureExtractor] --> M
    M --> O["scores [L, 3]"]
    S --> B[blend]
    O --> B --> R["refined scores [L, 3]"]
```

| Stage | Component | Output |
|---|---|---|
| Base scoring | base layer runner | `[L, 3]` scores per gene |
| Feature extraction | `features/dense_feature_extractor.py` | `[L, 9]` channels per window |
| Caching | `meta_layer/data/sequence_level_dataset.py`, `shard_packing.py` | one file per gene, optionally packed into shards |
| Training | `examples/meta_layer/shared/01_train_sequence_model.py` | `best.pt`, `config.pt` |
| Loading | `meta_layer/models/loader.py` | model chosen from the saved config type |
| Evaluation | `splice_engine/eval/` | streaming PR-AUC, operating points, ranking |
| Serving | Bio Lab UI, `meta_layer/inference/variant_runner.py` | genome view, reference vs alternate scoring |

### The nine multimodal channels

| Channels | Evidence |
|---|---|
| `phylop_score`, `phastcons_score` | conservation |
| `h3k36me3_max`, `h3k4me3_max` | histone marks, maximum across tissues |
| `atac_max`, `dnase_max` | chromatin accessibility, maximum across tissues |
| `junction_log1p`, `junction_has_support` | RNA-seq junction reads (dropped for M3) |
| `rbp_n_bound` | number of RNA-binding proteins bound |

### The tenth modality, not used: foundation-model features

A tenth modality, `fm_embeddings`, is implemented and left off. A genomic foundation model gives every nucleotide a long vector; Evo2 7B, the default, gives 4,096 numbers. Storing those for the genome is impractical, so the modality keeps eight numbers per position:

| Feature | Count | Meaning |
|---|---:|---|
| `fm_pca_1` … `fm_pca_6` | 6 | position along the six main directions of variation (PCA, fitted without splice labels) |
| `fm_embedding_norm` | 1 | length of the vector |
| `fm_local_gradient` | 1 | how much the vector differs from its neighbors |

It belongs to the tabular feature set at sampled positions. It was never connected to the dense extractor, so it is not a channel of the M1-S to M3-S models, and no promoted model uses it.

| | |
|---|---|
| Why it is off | left out by choice: extraction is expensive and the benefit is unproven |
| Measured cost | on one GPU, about 33 hours to extract two chromosomes (chr2 and chr3) at sampled positions, after about 17.5 hours to fit the PCA |
| What the PCA keeps | six components explain 30% of the variance on that run |
| What is unknown | whether it improves any model: no comparison with and without it has been reported |

To use it in M1-S to M3-S, it would need dense extraction at every position and new input channels. Extraction script: [`07_streaming_fm_scalars.py`](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/features/07_streaming_fm_scalars.py); [tutorial](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/features/docs/fm_embeddings/fm-embeddings-tutorial.md).

### Dense channels and the feature table

The nine dense channels are not the tabular feature set. The [feature catalog](../multimodal_feature_engineering/feature_catalog.md) describes the larger table used by `-P` models.

---

## The network: `concat_fusion`

The promoted models share one architecture.

| Part | Input | Design |
|---|---|---|
| Sequence encoder | one-hot DNA | 8 residual dilated convolution blocks, receptive field 400 bp |
| Signal encoder | base scores and multimodal channels | 4 blocks |
| Fusion | both encoders, concatenated | 4 blocks, then 3 output scores per position |
| Blend | fused logits and base scores | learned weight, one learned temperature per class |

With hidden width 32, the model has about 367,000 parameters. Windows are 5,001 bp plus context.

**The blend.** With $z$ the fused logits, $b$ the base model's probabilities, $\alpha$ a learned weight between 0 and 1 and $T$ a learned temperature for each class (the division is per class), the output is

$$
p = \mathrm{softmax}\!\left(\frac{\alpha\, z + (1-\alpha)\,\log b}{T}\right).
$$

The base model stays a prior: the network learns a correction and does not relearn splicing from scratch.

`xattn_fusion` is a second registered architecture, kept for comparison. The loader picks the class from the type of the saved `config.pt`, so no caller names an architecture.

---

## Design decisions

| Decision | Reason | Cost |
|---|---|---|
| Freeze the base model | any base model can be swapped in; training needs no 10 kb-context network | cannot correct the base model's internals |
| Same `[L, 3]` output as the base model | evaluation, variant scoring and UI work unchanged | perturbation response (M4) needs a different output |
| Small network, short receptive field | the base model already supplies long context; [larger fusion variants did not help](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m2/architecture_and_inductive_bias_lessons.md) | little capacity for long-range evidence |
| Zero-filled tracks, but failed reads raise an error | "measured zero" and "could not fetch" must not look alike (`strict_channels`) | a network problem stops a run |
| One model per question, not one multi-task model | the role of junction evidence changes between tasks | several checkpoints to maintain |
| Split by chromosome, then remove paralogs | similar genes on both sides of a split inflate results | fewer evaluation genes |
| Report PR-AUC and each model's own F1-optimal threshold | splice sites are rare, so a 0.5 threshold misleads | thresholds differ between models |

Results and the limits of each number are on the [results pages](../meta_layer/results/README.md).

---

## M4: what does not fit yet

M4 asks how splicing changes when something is perturbed. The current work uses RNA-binding-protein knockdowns. The design above does not cover it, for two reasons:

1. **The input has a new part.** The perturbed protein must be an input, described so that unseen proteins can be represented.
2. **The output is different.** A splice-site probability, the usage of a site, and a change in usage are three different quantities.

| Piece | State |
|---|---|
| Event-level corpus and benchmark | done; no learned method beats a simple rule on new proteins and genes |
| Junction counts for HepG2 knockdowns | done and quality-checked |
| Per-position labels | not built |
| Perturbation-conditioned model | not built; output form undecided |

Research notes: [event-level benchmark](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/event_level/fewshot_benchmark.md), position-level [label](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/position_level/01_usage_labels.md), [data](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/position_level/01a_knockdown_data.md) and [model design](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/position_level/02_model_architecture.md), [conditional design](https://github.com/pleiadian53/agentic-spliceai/blob/main/examples/meta_layer/docs/m4/conditional_design.md).

**Variants.** Reference-versus-alternate scoring exists today. It runs M1-S or M2-S on two sequences and is not trained on variant effects. For a single-nucleotide change, the multimodal tracks are the same for both alleles, so only sequence and base scores can differ.

---

## Known limitations

- The tracks are summaries over tissues, so the models are not tissue-specific.
- Predictions are per position; they do not say which donor pairs with which acceptor.
- Scores from different models are not on a common calibrated scale.
- `meta_layer/` also contains earlier model classes (delta predictors, HyenaDNA encoders) from the predecessor project. The promoted models do not use them.

---

**Last Updated**: December 2026
