# M4 Evaluation Settings and Modeling Assumptions

This is the reference definition of the M4 evaluation settings (S0–S3), the support budget k, and the modeling assumptions every M4 result depends on. [Tutorial part 3](03_training_and_evaluation.md) explains the settings with examples; when the two differ, this document is the definition. It applies to both M4 tracks: event-level ΔPSI regression and position-level junction usage (section 6).

---

## 1. The response matrix

Every M4 label is one cell of a matrix whose rows are **events** (position-level: junctions, section 6) and whose columns are **knocked-down regulators**. A cell holds the measured response, signed ΔPSI of the long form = knockdown PSI − control PSI.

```text
              regulator A   regulator B   regulator C
event E1         +0.20          ·            −0.10
event E2           ·          +0.05            ·
event E3         −0.30          ·              ?
```

The matrix is **partially observed**: an event is measured under a median of 53 of the 185 knockdowns. A blank cell is **unknown**, never zero. A setting is defined by which cells a method may use before predicting the target cells.

## 2. The settings

Two things can be new when a prediction is made: the **regulator** (has M4 seen any response to this knockdown?) and the **event's gene** (has M4 seen any response of this gene's events, to any knockdown?).

| Setting | Regulator | Target gene | Response labels a method may use | Analogue | Implemented |
|---|---|---|---|---|---|
| **S0** warm start | seen | seen | everything except the target cells themselves (both the event and the regulator have other measured cells) | filling gaps in a partly measured matrix | no |
| **S1** | seen | new | the target regulator on other genes; other regulators on other genes; nothing on the target gene | a profiled knockdown applied to a new target | no (event-level); first position-level experiment |
| **S2** | new | seen | other regulators on all genes, including the target gene; the target regulator nowhere (except k support examples, section 3) | adding one knockdown to a panel already profiled | yes |
| **S3** | new | new | other regulators on other genes; nothing on the target gene under any regulator; the target regulator nowhere (except k support examples) | an unprofiled knockdown on unprofiled genes | yes (headline) |

There is no S4. "Seen" refers to **response labels** only: in every setting the target event's features (sequence, base scores, conservation, chromatin, GTEx usage, eCLIP binding, out-of-batch control baseline) are available. S3 is "response-unseen", not "nothing known".

**S0 is not in-sample fit.** Scoring a model on cells it was trained on is training error, not a setting. S0 holds out cells whose event and regulator both appear elsewhere in training. (Tutorial part 3 described S0 as "in-sample fit"; this corrects it.)

**Not settings:** the method, the feature set (compact or full), and k. Any method can be scored in any setting.

## 3. The support budget k

k is the number of labelled cells of the target regulator revealed to a method after the pooled fit, all from **training** genes. With k = 0 the method is zero-shot for that regulator. The benchmark uses k ∈ {16, 64, 256} with 3 independent draws each, plus k = 0 for pooled models. Support rows are cells, not genes: several may come from one gene.

k changes how much is known about the regulator; the setting fixes what is known about the target genes. S3 with k = 64 means: 64 examples of the new regulator on training genes, still no response of any target-gene event.

## 4. Implementation contract (event-level benchmark)

Verified in `examples/meta_layer/m4/01_m4_fewshot_benchmark.py` (`--setting S2|S3`):

| Data role | S2 | S3 |
|---|---|---|
| Pooled fit | other regulators' folds × train, validation and test genes | other regulators' folds × train and validation genes |
| Support examples of the target regulator | its rows in training genes only | its rows in training genes only |
| Scored queries | its rows in test genes | its rows in test genes |
| Volatility prior (event's mean response to other regulators) | allowed | not available |

- Genes are split by chromosome (SpliceAI preset: test = chr1, 3, 5, 7, 9; 10% of the remaining genes are validation).
- Regulators are held out in 5 folds, **whole control batches per fold**; fold sizes therefore vary.
- S2 and S3 score the same query rows, so a paired comparison measures what the target events' response history adds for a given method.
- Validation genes enter the pooled fit; there is currently no untouched tuning set.

## 5. Modeling assumptions

| # | Assumption | Consequence |
|---|---|---|
| A1 | Events in one gene share sequence, expression and evidence, so they are not independent | splits group by gene (by chromosome); an event-level random split would overstate generalisation to new genes |
| A2 | Knockdowns that share control libraries share label noise | regulator folds keep whole control batches; the baseline PSI leaves out the row's batch |
| A3 | Only information available before the knockdown is measured may enter X | `psi_kd`, `fdr`, `pvalue`, knockdown counts and the row's own control PSI are excluded ([part 1, section 5](01_training_data.md#5-columns-that-must-never-enter-x)) |
| A4 | The regulator's identity is not an input | regulator information enters only through eCLIP binding (20 columns, null for 81 regulators) or support examples |
| A5 | One cell context: all knockdowns are HepG2 | no claim of transfer to other cell types or tissues |
| A6 | An unmeasured cell is unknown | missing cells are never imputed as 0 |
| A7 | One label per (event, regulator), replicates pooled by rMATS | label noise enters through the significance filter and weights, not a noise model (planned: count likelihood) |
| A8 | Candidate events are supplied (rMATS's A3SS/A5SS calls) | the event-level task does not discover sites |
| A9 | Each (regulator, alternative-site pair) carries total weight 1 | a site pair measured against several flanking exons is not over-counted |
| A10 | Direction is scored only where it is defined | direction accuracy and sign AUROC on prespecified significant events (FDR < 0.05, \|ΔPSI\| ≥ 0.1, ≥ 20 reads per condition), always reported with magnitude error; macro-averaged over regulators |

## 6. Position-level

The position-level task asks: given a genomic region, a perturbation and permitted biological context, at which nucleotide positions does donor or acceptor usage change, and by how much? A target is no longer one cell per event but a per-position profile over the region, and **no candidate sites are supplied**: every position is scored, so a site outside any rMATS event can be found.

The same four settings apply, with "event" read as "position in a gene": S1 predicts a known regulator's profile on held-out chromosomes, S3 a new regulator's profile on held-out chromosomes with no response labels from those genes. Genes are split with the same chromosome preset so the two tracks can be compared. Assumptions A1–A6, A9 and A10 carry over; A7 and A8 change:

- **A7:** labels are changes in site usage computed from junction counts, with per-replicate counts kept so uncertainty can be modelled. A position whose partner sites have fewer than 20 reads in either condition is masked (unknown); a position with no junction reads counts as unchanged only where coverage was sufficient to observe it.
- **A8:** nothing is supplied as a candidate. Annotation, GTEx and control junctions may enter only as input features, and discovery is evaluated by ranking all positions of held-out regions.

The first position-level experiment uses S1, the cheapest setting in which regulator information can show its value.

## Sources

First defined in the M4 benchmark plan (2026-10-16); explained in [tutorial part 3](03_training_and_evaluation.md); implemented for S2/S3 in `examples/meta_layer/m4/01_m4_fewshot_benchmark.py`; results in [m4_fewshot_benchmark.md](m4_fewshot_benchmark.md).
