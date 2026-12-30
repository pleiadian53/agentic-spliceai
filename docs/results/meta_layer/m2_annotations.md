# Supplement to M2: which annotations cover what

[M2](m2_alternative.md) defines an alternative splice site as one annotated in Ensembl and absent from MANE, then reports how many of them each model finds. That definition hides two assumptions worth unpacking, because they change how the headline numbers should be read:

1. **What a base model was actually trained on.** "One transcript per gene" is a property of a training choice, not of splice references in general.
2. **What MANE covers.** It is a protein-coding catalogue, so roughly half of what Ensembl adds is not an extra transcript of a known gene but an entire class of gene MANE never reaches.

*Supplement to [M2, alternative splice sites](m2_alternative.md). See also [what carries the M2 result](m2_ablation.md).*

---

## 1. One transcript per gene is the norm, not a MANE quirk

Both base models in common use train on a single transcript per gene. They differ in which annotation supplies it.

| | Annotation | Transcript selection | Build |
|---|---|---|---|
| **SpliceAI** | GENCODE V24lift37 | canonical transcripts | GRCh37 |
| **OpenSpliceAI** (the base model here) | RefSeq MANE v1.3 | MANE's one transcript per gene | GRCh38 |

The OpenSpliceAI paper is explicit on both counts. Of its own model: trained "using protein-coding genes annotated in the RefSeq MANE v1.3 database", where "MANE provides a standardized set of human gene annotations covering nearly all known protein-coding genes, **with one transcript per gene**". Of the original: "SpliceAI-Keras ... was trained using the **canonical transcripts** from GENCODE version V24lift37".

Where no MANE transcript is available, the framework falls back to the same convention: "for each gene locus, the longest transcript is selected as the canonical transcript, consistent with the canonical-transcript-labeling approach of SpliceAI."

So the annotation gap M2 addresses is not an artifact of choosing MANE. Picking GENCODE instead would move the gap rather than close it.

## 2. The protein-coding default, and the option that changes it

The MANE annotation used throughout this project is **18,200 genes, every one protein-coding**. There is no lncRNA, no pseudogene.

That is a default rather than a hard limit of the framework. OpenSpliceAI exposes a `--biotype` argument, and the paper states: "By default, the `--biotype` argument is set to `protein-coding`, which means only protein-coding genes are included in the feature set and label set. **Users can change this setting to `all` to include both protein-coding and non-coding genes.**"

Two consequences follow, and they pull in opposite directions:

- The released MANE model, which supplies every base score on these pages, was trained with the protein-coding default. It never saw a non-coding splice site marked as positive.
- A model *can* still score those positions, because it reads whatever sequence it is given. The gap is in supervision, not in applicability.

Retraining a base model with `--biotype all` would be a direct way to test how much of the M2 result is simply the absence of non-coding genes from the base model's training. That has not been run.

## 3. What Ensembl adds on top

| Annotation | Genes | Unique splice sites | Transcripts per gene |
|---|---:|---:|---|
| MANE v1.3 | 18,200 | 366,751 | one, by design (a second, clinical transcript for 64 genes) |
| Ensembl 112 | 39,291 | 619,004 | all that are catalogued (227,977) |
| GENCODE v47 | 54,117 | 755,607 | all that are catalogued (356,707) |

Ensembl adds about 70% more distinct splice sites and more than doubles the genes. The three annotations nest almost exactly: 99.6% of MANE's sites are in Ensembl, and every Ensembl site is in GENCODE. Both kinds of growth matter, and they are close to evenly split in the evaluation set:

| What Ensembl adds | Alternative sites | Share |
|---|---:|---:|
| Extra transcripts of protein-coding genes | 33,670 | 47% |
| **lncRNA genes** | 31,932 | 45% |
| Pseudogene and other classes | 5,321 | 8% |

Counted by gene rather than by site, **54% of the 70,923 alternative sites sit in a gene with no MANE transcript at all**.

## 4. The two populations behave differently

This is the part that matters for reading the M2 headline, because a single pooled number averages over two quite different problems.

| Alternative sites in... | Count | Base model finds | M2-S finds |
|---|---:|---:|---:|
| genes that **do** have a MANE transcript | 32,788 | **13%** | 60% |
| genes MANE does not cover | 38,135 | **35%** | 59% |

The base model's figures move by a factor of nearly three; M2-S's barely move at all.

The asymmetry has a plausible mechanical explanation. Inside a gene that has a MANE transcript, every alternative site sits near a canonical site the model was trained to prefer, and the two compete for the model's attention within the same local window. In a gene MANE never covered there is no canonical competitor, and many of those splice sites carry perfectly ordinary GT/AG sequence context, so a sequence-driven model scores them on their merits.

Both readings are worth keeping in view:

- The base model's weakness on in-MANE-gene alternative sites (13%) is the sharper statement of the annotation problem M2 exists to solve.
- M2-S's flatness across both populations (60% and 59%) suggests it is not simply exploiting the easier half.

## 5. What this means for the headline numbers

The M2 page reports alternative-site PR-AUC rising from 0.224 to 0.453, and the share found at each model's own threshold rising from 25% to 59%. Those are pooled over both populations above.

Three caveats follow:

- **"Alternative splice site" is not a single biological category here.** It is a set difference between two databases, and about half of it is non-coding genes rather than alternative isoforms of coding genes. A reader who assumes the first reading will overstate what the result says about alternative splicing of protein-coding genes.
- **The comparison remains fair.** Both models are scored on exactly the same positions, so the composition does not advantage either one. It does affect what the number *means*.
- **The result is specific to this annotation pair.** Defining "alternative" against GENCODE instead would change both the count and the composition.

## Sources

- Chao et al., *OpenSpliceAI*, for the training annotation, the canonical-transcript convention and the `--biotype` default. A copy is kept with the project's private references.
- Jaganathan et al., *Cell* 2019, for SpliceAI.
- Site composition computed from `output/meta_layer/reeval_exact_prauc_2026-12/m2s_alt/site_outcomes.parquet` joined against `data/ensembl/GRCh38/splice_sites_enhanced.tsv` and `data/mane/GRCh38/splice_sites_enhanced.tsv`.
