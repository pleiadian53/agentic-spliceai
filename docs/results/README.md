# Results

Every measured result of the project is reported in this section, organised by layer. A results page says what a model predicts, what it was measured against, and what came out. How a model is built is described elsewhere: under each layer's own section, and in the [workflows](../workflows/README.md).

## Where to look

| Layer | What has been measured | Pages |
|-------|------------------------|-------|
| **Meta layer** | The sequence models M1-S, M2-S and M3, each on held-out genes and against the base model they refine. M1-P, a tabular model, shows which kinds of evidence matter | [Meta-layer results](meta_layer/README.md): [M1, canonical sites](meta_layer/m1_canonical.md) · [M1-P, which evidence matters](meta_layer/m1p_tabular_baseline.md) · [M2, alternative sites](meta_layer/m2_alternative.md) · [which annotations cover what](meta_layer/m2_annotations.md) · [what carries the M2 result](meta_layer/m2_ablation.md) · [M3, novel sites](meta_layer/m3_novel.md) |
| **Variant analysis** | Scoring a variant as reference against alternate, benchmarked on ClinVar and MutSpliceDB for the base model, M1-S and M2-S | [Variant analysis results](variant_analysis/README.md) |
| **Base layer** | The base model is the baseline in every table of this section, measured on the same genes, positions or variants. For a single gene, the Lab UI reports it on demand | [Meta-layer results](meta_layer/README.md), [reading the Lab's numbers](../bio_lab/05_reading_the_numbers.md), [when recall is low](../base_layer/05_when_recall_is_low.md) |
| **Agentic layer** | Nothing yet. The layer is planned | [Status](../applications/agentic_validation/README.md) |

A layer gets its own folder here when its first results page is written.

## How results are reported

The conventions are stated once, on the [meta-layer results index](meta_layer/README.md), and apply throughout:

- **Held-out genes.** A model is scored on genes it never saw in training, split by chromosome.
- **PR-AUC, not accuracy, and every position counts.** Splice sites are a tiny fraction of a gene, so accuracy says little. A result is computed over all positions of the held-out genes, background included.
- **The base model is measured alongside**, on the same positions, so that every number has its comparison beside it.
- **Errors are counted at each model's own best threshold**, not at a fixed 0.5.

## Adding a results page

1. Put the page in the folder of its layer, `docs/results/<layer>/`.
2. Start by reminding the reader what the model predicts, then say what it was measured against, then give the result.
3. State each number once, on that page, and link to it from everywhere else.
4. Add the page to the table above and to the site navigation.
