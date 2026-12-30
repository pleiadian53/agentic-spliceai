# M3 training data & labels

What a single M3 training example is, what the labels mean, how junction
evidence relates to the labels, and the **validation status** of every pool.
Companion to [`m3_design.md`](m3_design.md) (the modeling decisions) and
[`label_audit_A1.md`](label_audit_A1.md) (the A1 audit). Data lives in
`data/mane/GRCh38/m3_labels/`; producing scripts in
[`examples/data_preparation/m3/`](../../../data_preparation/m3/).

> **§1–4** cover the M3 **recognizer** (v1: per-position 3-class). **§5** covers
> the M3-R **candidate refiner** — the current Tier 2 direction (base proposes
> candidates → classify real cryptic vs artifact from multimodal evidence).

> **Status (reconciled 2026-10-17).** This note was written before M3-S was
> trained (2026-05-30). It has been reconciled with what shipped. The main
> correction: **M3-S never trains on `negatives.parquet`.** It trains per gene
> window, so every position that is neither a positive nor annotated is class 2
> automatically (§1, §2). The 154K hard / 154K easy negatives are an analysis
> artifact; the sampled-negative design lives on only in M3-R (§5). The training
> set size and sampling strategy are in §1b.

## 1. Anatomy of an M3 training example

M3 forks the M2-S sequence model (`MetaSpliceModel`, 3-class per position). A
training example is a **gene window**, and every position inside it carries a
label. Each window has:

- **Inputs** (cached per gene on the pod): a 5,001-nt sequence window plus 400
  nt of context padding, base-model (OpenSpliceAI) scores, and **7** multimodal
  channels (conservation, epigenetic, RBP `rbp_n_bound`, chromatin). **The
  `junction` modality is dropped from inputs** (see §3), which is why M3 sees 7
  channels instead of 9.
- **Labels** (one per position, one of 4 values):

| Label | Meaning | Source pool |
|---|---|---|
| `donor` (0) | novel 5′ splice site | positives (donor) |
| `acceptor` (1) | novel 3′ splice site | positives (acceptor) |
| `neither` (2) | everything else in the window | **default for every position that is not a positive and not masked** (`negatives.parquet` is not read) |
| `ignore` (255) | annotated splice site, excluded from the loss | annotation mask |

The label is **categorical** (donor / acceptor / neither), *not* a junction
read count.

Because "neither" is a default and not a curated set, it contains real splice
sites that no pool labels (see "Still open" in §4).

## 1b. Training-set size and sampling

There is no fixed table of examples. The training set is a labeling of every
position in the training genes, sampled into windows on the fly. Numbers from the
`m3_v1` run (`output/meta_layer/m3_v1/train.log`, 2026-05-30):

| Quantity | Value |
|---|---:|
| Gene split (SpliceAI preset, paralogs removed) | 12,491 train / 1,275 val / 5,459 test genes |
| Train / val genes containing at least one positive | 10,871 / 1,149 |
| Genes in the sampler (after dropping genes shorter than a window) | 10,081 train, 1,066 val |
| Positives on non-test chromosomes | 110,591 |
| Positives on held-out chromosomes 1/3/5/7/9 | 43,522 |
| Windows per epoch | 100,000 train, 5,000 val |
| Window | 5,001 positions + 400 context |
| Best epoch | 23 of 50 (patience 10), about 2.3M windows seen |

**Sampling.** `splice_bias = 0.5`: half of the windows are centered on a
positive (random gene that has positives, random positive, jitter of ±W/4), and
half are uniform random windows from a random gene. The "splice sites" used for
centering are the M3 positives only (`labels < 2`); masked annotated sites are
never used as centers. An epoch covers about 500M labeled positions, and about 50K
of its windows contain a positive by construction, so the 50% positive-centered
sampling is the class-imbalance control. There is no negative sampling step.

Positives on held-out chromosomes are never trained on: training builds caches
only for train-chromosome genes, so the split is by gene and chromosome, not by
row.

## 2. The pools (current, on disk, validated 2026-05-27)

| Pool | File | Count | Role |
|---|---|---:|---|
| Positives | `positives_pooled.parquet` | **154,113** | novel sites → `donor`/`acceptor` |
| Negatives | `negatives.parquet` | **308,000** | **not used by M3-S** (154K hard + 154K easy; analysis artifact, see below) |
| Annotation mask | `annotation_mask.parquet` | **825,746** | annotated sites (GENCODE ∪ RefSeq-curated) → loss ignore-index |
| Disease anchors | `disease_anchors.parquet` | **6,351** | **held-out** (Phase D2); anti-joined out of training |

Positives: 93,162 acceptor + 60,951 donor; 78,006 `+` / 76,107 `−`.
Schema (key cols): `chrom, position, strand, splice_type, sources,
in_gtex_novel, in_splicevault, sv_freq_pct, dinuc`.

### Positive provenance

Both arms are derived from split-read (junction) evidence, but neither is our own
read counting. Each is a catalog of junctions that were already observed.

**SpliceVault (~153.4K, the bulk).** SpliceVault (Dawes et al. 2023) is keyed on
**annotated** splice sites. For each one it lists the most common mis-splicing
events seen across 335,663 RNA-seq samples (316,449 SRA, which includes cancer
specimens, plus 19,214 GTEx). An event is a split read with one end on the
annotated site (the anchor) and the other end unannotated: a *cryptic donor*
(`CD`) or *cryptic acceptor* (`CA`), or an exon-skipping event (`ES`). Per
anchor, the top 4 events are kept, ranked by the number of samples with at least
one supporting read. "Cryptic" therefore means *observed mis-splicing relative to
an annotated site, pooled across samples*. It carries no condition or tissue
label. Selection in `03_ingest_splicevault.py`:

1. Keep `CD`/`CA` events; drop `ES`; keep events with frequency ≥ 1.0.
2. Reconstruct the position as anchor ± event offset (strand-aware).
3. Snap to the nearest GT/AG within ±2 nt (the offset has a ±1 convention
   ambiguity); about 0.1% find no match and are dropped.
4. Convert to the project's exonic-base convention, dedup by coordinate keeping
   the max frequency, and require canonical GT/AG (re-validated, gate ≥ 0.97).
5. `04_merge_positives.py` anti-joins against the annotation union.

**GTEx-novel (748).** GTEx v8 junction sides absent from Ensembl, GENCODE and
RefSeq-curated (cross-annotation audit), with summed reads ≥ 100, ≥ 5 tissues, and
a canonical GT/AG dinucleotide (`02_build_positive_pool.py`).

40 sites are in both arms. All positives are annotation-clean.

**Proximity to annotation (measured 2026-10-17).** Distance from each positive to
the nearest annotated site of the same type and strand: median 49 nt; 22% within
10 nt, 51% within 50 nt, 65% within 100 nt, 96% within 500 nt, 99.9% within
1,000 nt. The positives are local competitors of annotated sites, not deep
intronic cryptic exons. (This is distance to the *nearest* annotated site, not
necessarily the SpliceVault anchor.)

**`sv_freq_pct` is not a bounded percentage.** Median 3.0, p90 19; 1,295 of the
153,406 SpliceVault-derived rows exceed 100 (max 988). The paper gives no formula
for the per-event frequency, so treat the field as a relative score until the raw
SpliceVault file is checked.

### Negative composition (`negatives.parquet`, not used by M3-S)
- **Hard (154K):** positions carrying a canonical GT/AG dinucleotide but neither
  annotated nor novel, intended to force the model past the bare dinucleotide.
- **Easy (154K):** random non-canonical gene-body positions.

M3-S does not read these: per-gene-window training makes every non-positive,
non-masked position class 2 already (§1). The file remains as an analysis
artifact. `09_build_negatives.py` is still load-bearing for
`annotation_mask.parquet`.

## 3. Is junction data the label? (the precise answer)

**Junction (split-read) evidence is the *source* of the positive labels, not an
input feature and not the label *value*.**

- Both positive arms are junction-evidence-derived: GTEx-novel = GTEx split-read
  junction sides; SpliceVault = empirically observed mis-splicing junctions
  across 335K samples. So junction evidence is **how we know a position is a
  real novel splice site** → it determines which positions become positive.
- The label assigned is the **categorical** `donor`/`acceptor` (or `neither` /
  `ignore`), **not** a per-position junction count or PSI regression target.
- The `junction` **modality is removed from the model inputs** — including it
  would leak the supervision target. (M1/M2 use junction as an input feature;
  M3 does not.) See [`m3_design.md`](m3_design.md) §2.

This is the sense in which the original prerequisites doc's "junctions as label,
not feature" holds: junction evidence defines the label set; junctions are not
fed to the model.

## 4. Validation status — what IS and ISN'T validated

### Validated ✓ (coordinate / dinucleotide accuracy + set integrity)
The **GT/AG-by-strand dinucleotide oracle** (donor→GT, acceptor→AG,
transcript-oriented, split by strand) is our coordinate-accuracy check. Current
results:

| Check | Result |
|---|---|
| Positives at canonical GT/AG | **1.00 both strands** (filtered to canonical) |
| Hard negatives canonical | 1.00 both strands (canonical-by-construction; file not trained on) |
| Easy negatives canonical | 0.00 both strands (non-canonical-by-construction; file not trained on) |
| SpliceVault offset reconstruction | validated by the oracle → **100% canonical** post-conversion (the snap-to-nearest-canonical step) |
| GTEx junction convention | 97.7% GT/AG both strands (no strand asymmetry) |
| Minus-strand annotation bug | **fixed** (was 0.5–0.6 on `−`; now ~0.98); positives now strand-balanced (78K`+`/76K`−`) |
| Positives ∩ annotation | 0 (genuinely novel) |
| Negatives ∩ (annotation ∪ positives) | 0 |
| Anchors ∩ training pool | 0 (no train/eval leakage) |

So **coordinate accuracy — including the SpliceVault-derived coordinates — is
validated**: every positive sits at a real splice-signal dinucleotide on the
correct strand, and the offset reconstruction was gated on that oracle.

### Functional validation — Phase B3 DONE (2026-05-28)
The dinucleotide oracle only confirms a position *looks like* a splice site. **B3**
closes the functional gap with an **independent ENCODE4 long-read** truth set: 56
tissue-diverse transcriptome GTFs → 1,309,595 canonical long-read splice sites
(120K noisy non-canonical dropped; convention verified offset-0 ≫ ±1). Built by
[`../../../data_preparation/m3/10_build_longread_truth.py`](../../../data_preparation/m3/10_build_longread_truth.py);
outputs in `data/encode_longread/GRCh38/`.

**Positive-pool confirmation (fraction appearing in long-read transcripts):**

| Arm | Confirmed | Read |
|---|---:|---|
| **GTEx-novel** | **667/707 (94.3%)** | strong — within-project novel sites are functionally real |
| GTEx-novel ∩ SpliceVault | 36/37 (97.3%) | strong |
| **SpliceVault** | 77,176/153,369 (50.3%) | **coverage-limited lower bound** — SpliceVault spans 335K short-read samples; our 56 long-read biosamples can't express them all. The confirmed half is validated; unconfirmed = "not seen in these 56 tissues," not "artifact." |
| **Disease anchors** (held-out) | **6,196/6,351 (97.6%)** | strong |
| **Pool total** | 77,879/154,113 (50.5%) | dominated by SpliceVault's coverage-limited rate |

A `longread_confirmed` (bool) + `longread_n_biosamples` (int) column is now on
`positives_pooled.parquet` — usable as a high-confidence training subset
(52,079 confirmed in ≥2 tissues) and for stratified eval.

The **anti-circular D1 eval truth set** = `longread_truth_novel.parquet`
(**681,809** long-read-confirmed sites absent from annotation): M3 will be
scored against these, not against "absent from annotation."

### Still open ⚠️
- **Unlabeled real sites are trained as class 2 (positive-unlabeled labels).**
  In M3-S, every position that is neither a positive nor annotated is "neither",
  and the positives are a catalog (SpliceVault keeps only the top 4 events per
  anchor), so many real cryptic sites are unlabeled. The scale is visible in the
  eval truth: D1 holds 681,809 long-read-confirmed novel sites, but only 77,879
  of them are in the positive pool. By the training code, which reads only the
  positives, the `longread_confirmed` flag, the annotation mask and optional
  anchors, the remaining D1 sites that fall in training genes are labeled class 2
  and push the model the wrong way. **Untested hypothesis:** mask those sites
  (class 255) instead of training them as negatives. This differs from Tier 1,
  which dropped positives but masked nothing.
- **Negative purity** for the M3-R candidate negatives is the same issue in a
  smaller form (§5, "PU noise").

(Cancer-cell-line RBP coverage bias is a separate, documented consideration —
see the RBP tutorial's "What M3 actually uses" note; it's a coverage gap, not a
coordinate-accuracy issue, and the label side is not cancer-derived.)

## 5. M3-R — candidate-refiner training data (Tier 2, current direction)

The §1–4 pools train the **recognizer** (M3 v1): scan every position, is this a
novel splice site. The Tier 0 evaluation showed v1 is the best novel-site ranker
we have, **but its multimodal channels barely help in the genome-scan frame**
(+0.016 P@5 vs zeroing them). **M3-R reframes the task** so the multimodal
evidence can be decisive: the base model *proposes* candidates; a classifier
reranks each **real cryptic vs artifact**. Everything here is **local** (the
peak-preserving feature parquets already hold every candidate's vector) — no pod,
no bigWig streaming. Builder:
[`../../../data_preparation/m3/11_build_candidate_labels.py`](../../../data_preparation/m3/11_build_candidate_labels.py)
→ `data/mane/GRCh38/m3_labels/candidate_labels.parquet`.

### Anatomy of an M3-R example
A **base-proposed candidate** = a `(position, splice_type)` with its full 116-col
multimodal feature vector, pulled from
`data/mane/GRCh38/openspliceai_eval/analysis_sequences/analysis_sequences_chr*.parquet`
(peak-preserving: every position with base prob > 0.01 is kept). Label is
**binary**: `1` = real cryptic, `0` = artifact.

### Labeling
| Class | Definition | Count (confirmed run) |
|---|---|---:|
| real (1) | candidate ∈ `positives_pooled`, **`longread_confirmed`** subset (Tier 1 cleanup) | 13,105 |
| artifact (0) | base-proposed (`max(donor_prob, acceptor_prob) > 0.01`) but **not** a real/eval site, base-matched | 39,215 (~3×) |

- The candidate's `splice_type` comes from the positive's known type (positives)
  or `argmax(donor_prob, acceptor_prob)` (negatives) — **not** the parquet's
  annotation-derived `splice_type`, which is empty for non-annotated positions.

### The crux — base-score-matched hard negatives
Real novel sites are intrinsically **low base score** (median ~0.044 — that is
*why* they are cryptic). If negatives were drawn arbitrarily (as the recognizer's
`negatives.parquet` was — dinucleotide decoys with ~0 base score), a classifier
would just relearn the base score. Instead, negatives are **stratified to match
the positives' base-score histogram per splice type**, so the two classes are
base-score-indistinguishable (verified: donor pos/neg medians 0.044/0.043,
acceptor 0.045/0.044). The base score cannot separate them → the classifier is
**forced** to use conservation / epigenetic / chromatin / RBP.

### Eval-leak guard (what is excluded from negatives)
The negative pool is anti-joined against **`annotation_mask ∪ positives_pooled ∪
D1 (long-read truth) ∪ D2 (disease anchors)`** on `(chrom, position, strand)`, so
**no held-out eval-truth site can ever be labeled an artifact** (that would poison
Phase 2's D1/D2 recall — an eval site trained as fake). D2 anchors (novel *and*
annotated) are all excluded for this reason.

> Note on anti-circularity: positives are **not** anti-joined against D1/D2. The
> `longread_confirmed` positives are a *subset of D1* by construction, so removing
> them would delete the training set. Anti-circularity comes from the
> **chromosome split** (below), not from site-set disjointness — a test-chrom D1
> site is held out because its *gene* is in the test split, exactly as in Tier 0.

### Features
The 116-col multimodal block via `get_feature_columns(df,
exclude_modalities=["junction"])`, additionally dropping the raw base
probabilities (`donor_prob`/`acceptor_prob`/`neither_prob` — used to *propose* and
*base-match* candidates, not as features) and the `cand_*` bookkeeping columns.
Leaky/metadata columns (`splice_type`, `position`, gene ids, …) are excluded by
`EXCLUDE_COLS`. `junction` is dropped as the label-side modality (§3), leaving ~88
features: base-derived shape (43) + conservation + epigenetic + chromatin + RBP +
genomic.

### Hold-out / validation split
Leakage-safe **gene-level SpliceAI split** (`get_gene_split(preset="spliceai")`) —
identical to M1-P and the Tier 0 eval universe:
- **train**: genes on chr2,4,6,8,10–22,X,Y.
- **val**: 10% of train genes (XGBoost early stopping only).
- **test (held out)**: genes on **chr1,3,5,7,9** — never seen in training.

Splitting by **gene** (not by row) prevents within-gene leakage (a gene's
positions are correlated). Because the test chroms match Tier 0, both the Phase 1
held-out AUC and the Phase 2 precision@k eval are anti-circular and comparable to
the recognizer's numbers.

### Phase 0 diagnostic (go/no-go, done)
Logistic AUC(base, 43 feats) **0.537** → base+all-multimodal **0.855 (+0.318)**;
XGBoost **AUC 0.88**, **82% of SHAP importance is non-base** (genomic and
conservation biggest; RBP weak — cell-type mismatch). The reframe works. ⚠️ This is on the *training
label distribution* (PU noise: some "artifacts" may be unlabeled reals) — **Phase 2
(base-vs-M3-R precision@k on D1/D2) is the real, anti-circular test.**

## 6. Next steps
1. ~~Recognizer: B3 truth set / Phase C train / D1+D2 eval~~ **DONE** (Tier 0;
   see [`m3_eval_D_results.md`](m3_eval_D_results.md)).
2. **M3-R Phase 1** — formalize `examples/meta_layer/m3/03_train_candidate_refiner.py`
   (gene-split, XGBoost `binary:logistic`, SHAP + leave-one-modality ablation,
   save model → `output/meta_layer/m3r_candidate_refiner/`).
3. **M3-R Phase 2** — `examples/meta_layer/m3/04_evaluate_candidate_classifier.py`:
   rerank the per-gene candidate pool by M3-R vs base, precision@k/recall@k on
   D1/D1_hiconf/D2 (reuses `m3/_m3_novel_eval.py`). The honest test.

## Related
- Data workflow + run order: [`../../../data_preparation/m3/README.md`](../../../data_preparation/m3/README.md)
- Modeling decisions: [`m3_design.md`](m3_design.md) · A1 audit: [`label_audit_A1.md`](label_audit_A1.md)
- Output index: `output/meta_layer/m3_label_audit/README.md`
