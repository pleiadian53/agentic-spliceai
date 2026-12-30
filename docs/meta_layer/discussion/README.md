# Design discussions

Three essays on the thinking behind the meta layer. They are not descriptions of what was built; for that, see the [methods](../methods/00_model_variants_m1_m4.md) and the [results](../../results/meta_layer/README.md).

Each one takes a question that had to be answered before a model could be designed, works through it, and then says what happened afterwards. They were first written in March 2026 and rewritten in December 2026 with the outcomes added.

## Pages

| | Page | The question |
|---|---|---|
| 01 | [Why a yes-or-no label cannot teach where splicing changes](01_variant_effects_and_the_label_gap.md) | What did four failed experiments on variant effects have in common? |
| 02 | [From splice sites to junctions: the pairing problem](02_from_sites_to_junctions.md) | Scores say where a splice site is. What says which two are joined? |
| 03 | [Where labels for induced splicing can come from](03_data_sources_and_related_tools.md) | Which data record a *change* in splicing, and which did the project use? |

They build on one another and are best read in order.

## The thread through all three

Predicting how splicing changes is limited by labels, not by networks.

- The labels that exist for variants say *whether* something changes, not where or how much (page 01).
- Even knowing where is not enough, because splicing joins sites in pairs (page 02).
- So the work turned to data in which the change is measured directly, position by position, which is what knockdown experiments provide (page 03).

That path is how the project arrived at M4 in its current form.

## Source material

Page 01 draws on the experiments of the predecessor project, Meta-SpliceAI. Its original reports and method notes are kept as written in the [Meta-SpliceAI archive](../meta-spliceai-archive/experiments/README.md).
