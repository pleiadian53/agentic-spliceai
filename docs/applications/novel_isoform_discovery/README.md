# Novel splice site discovery (M3)

**Goals served**: isoform discovery (the primary project goal)

**Tier**: Active

**Last updated**: 2026-12

---

## Problem

Annotations are incomplete. What they leave out includes splice sites that are specific to a disease, a tissue or a variant, and these are the ones of most scientific and therapeutic interest. The M3 task is to find **novel splice sites**: positions that no annotation lists but that independent evidence supports.

The difficulty is in the labels. RNA-seq junction reads are the best evidence that a position is used as a splice site, so they are what a novel site is defined by. They therefore cannot also be an input, or the model would be shown the answer. M3 is trained with junction evidence as the **target** and without it as a feature.

Finding sites is the first half of isoform discovery. Assembling them into transcripts is [phase 9 of the roadmap](../../ROADMAP.md).

## User-facing functionality

- Rank the positions of a gene that no annotation lists, by how likely each is to be a real splice site
- See each candidate with its supporting evidence in the Lab UI's [novel site explorer](../../bio_lab/03_novel_sites.md)
- Check a ranking against truth the model never saw: sites confirmed by long-read sequencing, and sites reported in disease

## Driving examples

- Label curation, eleven steps: [`examples/data_preparation/m3/`](https://github.com/pleiadian53/agentic-spliceai/tree/main/examples/data_preparation/m3) (positives pooled from several sources, disease anchors, negatives, long-read truth)
- Training: [`examples/meta_layer/shared/01_train_sequence_model.py`](https://github.com/pleiadian53/agentic-spliceai/tree/main/examples/meta_layer/shared/01_train_sequence_model.py) with `--mode m3`
- Evaluation: [`examples/meta_layer/m3/01_evaluate_m3_novel.py`](https://github.com/pleiadian53/agentic-spliceai/tree/main/examples/meta_layer/m3/01_evaluate_m3_novel.py)
- Follow-up studies: a distance baseline (`m3/02`) and a candidate refiner (`m3/03`, `m3/04`)

The steps are described in order in the meta-layer workflow: [label curation](../../workflows/meta_layer/09_m3_label_curation.md), [training](../../workflows/meta_layer/10_training_m3.md) and [evaluation](../../workflows/meta_layer/11_m3_evaluation.md).

## `src/` surface

- `agentic_spliceai.splice_engine.meta_layer`: the sequence model, its trainer, and the evidence channels with junction channels left out
- `agentic_spliceai.splice_engine.eval.novel_site_ranking`: ranking of novel candidates within a gene, with annotated positions removed
- `agentic_spliceai.splice_engine.features`: the `meta_m3_novel` feature profile for the tabular route
- The trained model is registered as `m3s.concat_fusion.cleanannot` in the settings file

## Evaluation

- **The test is anti-circular.** "Novel" was defined against an annotation, so scoring against that annotation would grade the model on the exercise it was built from. M3 is scored instead against two truth sets it never saw: sites confirmed by long-read sequencing, and splice sites reported in disease.
- **Measure**: precision and recall among the top-ranked novel candidates of each gene.
- **Baselines**: the base model's own score, and M2-S.
- **Findings**: M3 ranks novel sites better than both baselines. Two follow-up studies, one with cleaner labels and one that reranks candidates with a second classifier, did not improve on it; both are recorded as negative results and explain why.
- **Read**: [M3 results](../../results/meta_layer/m3_novel.md), [M3 method](../../meta_layer/methods/06_m3_novel_site_formulation.md)

## Maturity tier and signals

**Current tier**: Active

**Signals supporting the tier**:

- A label-curation workflow of eleven scripts with documented outputs
- A trained and registered model
- An evaluation against independent truth, with baselines, that can be re-run
- A page in the Lab UI that reads the model

## Graduation signals

**To advance to Mature, the application needs**:

- Evidence that separates positions inside a gene, not only loci. The present evidence tracks vary slowly along a gene, which limits ranking within it
- A downstream consumer: isoform assembly, or the agentic validation layer
- A stable command that takes a gene or a region and returns ranked candidates

## Known limitations

- **The evidence is locus-level.** Conservation, chromatin and binding tracks say which locus is worth searching more than which nucleotide is the site. See the [results page](../../results/meta_layer/m3_novel.md) for the analysis.
- **Labels are a negative space.** A novel site is one that is absent from an annotation and present in evidence, so label noise is unavoidable, and a site with low expression can be missed.
- **Tracks are averaged over tissues.** A site used in one tissue only is harder to find than one used widely.

## Related

- [Adaptive splice prediction](../adaptive_splice_prediction/README.md): shares the model and the training code
- [Multimodal feature engineering](../multimodal_features/README.md): the evidence M3 reads
- [Agentic validation](../agentic_validation/README.md): the intended consumer of M3 candidates
- [What each model asks](../../meta_layer/methods/00_model_variants_m1_m4.md): M3 among the four model families
- [Use cases: neurology](../use_cases.md#3-neurology-brain-specific-isoforms), [oncology](../use_cases.md#1-oncology-cancer-specific-isoform-targets)
