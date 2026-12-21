# M4K-S: labels and architecture for a position-level, regulator-conditional usage model

**Status:** design, 2026-12-19. Successor to [`scoping.md`](scoping.md),
which established the question and the data. This note fixes the two things that note left open:
**what exactly the label is**, and **what the model looks like**.

A worked, illustrated version of this note (drawn gene diagrams for the five splicing modes, and two
interactive calculators for the logit shift and for read-count evidence) is available as an artifact.

---

## 1. The label: usage is partner-anchored

A **site** is one nucleotide acting as a donor (5′ end of an intron) or an acceptor (3′ end). Its
usage is undefined until you name the comparison group. The working definition:

> **u(s | p)** — of the reads touching the shared partner `p`, the share that went through site `s`.

A read is *informative* about `s` only if it carries physical evidence of what that molecule did at
`s`. Two kinds qualify: a **split read**, which proves the two positions at the ends of its gap were
joined; and an **unspliced read** crossing `s` with a minimum anchor on both sides, which proves that
molecule did not cut there.

### 1.1 Worked case: the cassette exon

```
E1 ──D1┐         ┌A2── E2 ──D2┐         ┌A3── E3
       └── J1 ────┘            └── J2 ────┘      inclusion
       └──────────── J3 ───────────────────┘      skipping
```

With `J1 = J2 = 140` and `J3 = 60`, PSI = 140 / 200 = 0.70.

| Site | Anchor | Heads | Tails | Usage |
|---|---|---:|---:|---:|
| A2 | D1 (outgoing side) | J1 = 140 | J3 = 60 | **0.70** |
| D2 | A3 (incoming side) | J2 = 140 | J3 = 60 | **0.70** |
| D1 | — | J1 + J3 | nothing incompatible | **1.00** |
| A3 | — | J2 + J3 | nothing incompatible | **1.00** |

A2 and D2 agree because the **same** junction J3 is the tails in both, reached from opposite sides.
They are not the same measurement.

### 1.2 The denominator trap

A tempting rule — *"a junction counts in a site's tails when it shares a partner with that site but
uses a competing site"* — breaks on D1. D1 and D2 share the partner A3, so the rule files J2 as tails:

```
û(D1) = (140 + 60) / (140 + 60 + 140) = 0.59      ← wrong
```

The 140 reads on J2 come from inclusion transcripts, which **also used D1**. They are evidence for
D1, not against it. A constitutive donor would be labelled 59% used, and the model trained to
reproduce that.

### 1.3 The rule to implement: transcript compatibility

A junction belongs in a site's tails only when it is **transcript-incompatible** with that site, i.e.
no single molecule could carry both. Two forms, both checkable on the observed junction graph:

1. **Spliced over** — the site lies strictly inside the junction's intron.
2. **Competing end of the same intron** — the junction shares the partner-side endpoint, uses a
   different site on this side, **and** the two sites cannot co-occur.

The co-occurrence test for two donors `d < d'`: they **can** co-occur iff some observed junction out
of `d` lands at or before `d'`, because that junction supplies the intervening exon. Mirror it for
acceptors.

| Pair | Junction out of upstream site landing before the downstream one? | Verdict |
|---|---|---|
| D1, D2 (cassette) | Yes — J1 = D1→A2, and A2 < D2 | Compatible; J2 is not tails for D1, so û(D1) = 1 |
| D1a, D1b (alt 5′SS) | No — nothing leaves D1a before D1b | Incompatible; the two usages sum to 1 |

Cost is a lookup in each donor's sorted list of landing positions, which the P1 junction tables
already provide per sample.

### 1.4 Three quantities named "usage"

| Quantity | Meaning | Identifiable from junction counts? |
|---|---|---|
| **Conditional u(s \| p)** | Share of the reads at partner `p` that used `s` | **Yes, directly** — this is what a split read measures |
| **Site marginal û(s)** | Conditional usages pooled over partners | Yes, but it averages decisions with different denominators |
| **Molecular inclusion** | Fraction of transcripts containing `s` at all | **No** — needs to know which junctions share a molecule |

The read-weighted marginal over D1's partners gives `(140·1 + 200·0.3)/340 ≈ 0.59` again, because it
treats the competition at A3 as a decision about D1. The marginal is a summary, not a safe default.

**Decision:** make **u(s | p) the primary label**, and derive the site marginal from the model's own
junction distribution rather than from a read-weighted average of labels. This is what promotes the
junction head (§4) from "later work" to part of the design.

### 1.5 Usage signatures of the five splicing modes

| Mode | Signature in the per-position usage track |
|---|---|
| Cassette exon | Flanking sites at 1; one **matched inner pair** at PSI |
| Alternative 5′ site | Two nearby donors summing to 1; shared acceptor at 1 |
| Alternative 3′ site | Mirror image: two acceptors summing to 1 |
| Mutually exclusive exons | Two matched pairs, ≈ PSI and ≈ 1 − PSI. **"Never both" is not expressible per position** |
| Intron retention | No new sites; a **matched drop at both ends** of one intron, visible only if unspliced reads are counted |

Two consequences for the build. First, intron retention needs a boundary-spanning read count that
the junction counter does not produce: it keeps only reads with an `N` in the CIGAR, so a read lying
continuously across a splice site is discarded. Adding those reads is an edit to that loop, a second
pass over the alignments. Second, mutually exclusive exons are the clearest single argument for a
junction-level output.

### 1.6 Anchors, and why the model needs two heads

The conditional usage is a function of two arguments, and the dependence on the second one is not
small. Still in the cassette exon of §1.1:

| Anchor | Reads at that partner | From D1 | u(D1 \| anchor) |
|---|---:|---:|---:|
| A2 | 140 | 140 | **1.00** |
| A3 | 200 | 60 | **0.30** |

Same nucleotide, same sample. A2 and D2 looked unambiguous only because each has exactly one partner
in this locus, which is the common case and not a guarantee.

**The compatibility rule produces an anchor-free per-position number.** Rather than picking a partner,
pool over all of them:

```
heads(s) = every read that splices at s, over all partners
tails(s) = every read incompatible with s, over all partners
û(s)     = heads / (heads + tails)
```

For D1: heads = J1 + J3 = 200, tails = 0, so û(D1) = 1.00. The anchor dependence is not averaged away,
it is dissolved: *incompatible* is a property of the junction and the site alone, with no partner to
choose. That is why this is well posed where the read-weighted average over partners (0.59) is not.

So the two outputs are each unambiguous for a different reason:

| Head | Output | Anchor |
|---|---|---|
| **Site**, O(L) | û(s) | None needed — dissolved by the compatibility rule |
| **Junction**, sparse | u(a \| d), u(d \| a) | Explicit, because the output is indexed by the pair |

**Margins do not determine the matrix**, which is why neither head alone is enough. One intron with two
donors and two acceptors, 200 reads in each condition:

```
control                 knockdown
      A1   A2                 A1   A2
D1    50   50           D1   100    0
D2    50   50           D2     0  100
```

Every row sum and every column sum is unchanged, so every site marginal is 0.50 before and after and
**the per-position usage track is identical**. Yet an uncoupled locus became perfectly coupled, which
is the mutually-exclusive-exon behaviour of §1.5. Only the matrix sees it. This is the formal version
of "never both is not expressible per position".

---

## 2. Backbone: start from M2-S

Three reasons, and one caveat.

1. **It already produces the right object.** `MetaSpliceModel`
   (`src/agentic_spliceai/splice_engine/meta_layer/models/meta_splice_model_v3.py`) maps a 5,001 bp
   window of sequence, 3 base-score channels and 9 multimodal tracks to a per-position representation.
   Everything that changes is downstream of the fusion blocks, and `MetaSpliceConfig`'s `variant`
   field takes an arbitrary string, so a new variant needs no structural change. It cannot be
   `"M4-S"`: that string is already documented on `predict_delta()` for reference-versus-alternate
   variant scoring, which is M4V. The per-nucleotide knockdown model is **M4K-S**, following the
   `<variant>.<arch>.<corpus>` convention, where the letter after M4 names the perturbation type.
2. **It is trained on the sites that can have partial usage.** M1-S learns MANE, where nearly every
   site is constitutive at usage 1. M2-S is trained on Ensembl precisely to catch competing donors and
   minor isoforms.
3. **The architecture question is already answered.** The M2-S search found cat-fusion, local
   cross-attention and wider dilations all tie near PR-AUC 0.80, with global attention worse; the
   leverage was upstream in features and labels
   (`../../m2/architecture_and_inductive_bias_lessons.md`). There is no case for a new fusion mechanism.

**Caveat:** that invariance was measured for a classification target with no conditioning input. It
says fusion is not the lever; it does not promise H = 32 suffices once a regulator embedding must
interact with the position features. Sweep hidden width; do not inherit it.

---

## 3. M4K-S

```
sequence (4 ch) ─────────► sequence encoder ─┐
                                             ├─► fusion trunk ─► h_i ─┬─► site class (aux, 3-way)
signals (3 base + 9 mm                       │   (FiLM-modulated)     ├─► δ_i      (usage shift)
         + eCLIP of R) ───► signal encoder ──┘          ▲             ├─► log φ_i  (dispersion)
                                                        │             └─► pair scorer (§4)
regulator R ─► z_R (motif, ESM, binding) ─► γ(z_R), β(z_R)
```

### 3.1 The regulator enters twice

- **As a per-position track.** Append R's eCLIP signal, aligned to the window, as a tenth multimodal
  channel. Cheapest and most local interaction: *"R binds 40 bp into this intron"* is exactly what the
  convolutional trunk is built to use. Available for 104 of 185 regulators, so missing values need a
  learned missing-data embedding, not a zero fill.
- **As a global modulation.** Compute `z_R` from sources that exist for unseen regulators (sequence
  motif, ESM embedding, binding summary statistics) and emit per-channel scale and shift,
  `h_i ← γ(z_R) ⊙ h_i + β(z_R)`. FiLM is the smallest explicit interaction that touches every channel
  and preserves the trunk; the bilinear `hᵀ W z_R` of
  [`02_model_architecture.md`](../event_level/02_model_architecture.md) §3.2 is the general version.

Apply FiLM to the **last two** of the four fusion blocks. Early modulation makes the regulator rewrite
low-level sequence features, which is harder to fit and biologically backwards.

### 3.2 Heads

| Head | Output | Why |
|---|---|---|
| **δ** | Two scalars per position (donor role, acceptor role). `û^KD = σ(logit(ũ₀) + δ)` | The target. Two, because the competition sets differ by role |
| **log φ** | One scalar | Makes the loss adaptive; doubles as per-prediction confidence for ranking candidates |
| **site class** | The original donor / acceptor / background output | Multi-task anchor with abundant labels; a usage prediction at a non-site is meaningless |
| **pair scores** | §4 | The labels are conditional usages, so junction structure must be represented |

### 3.3 Why δ is a log-odds shift, not a usage change

Beyond the three reasons already in `02_model_architecture.md` §4.1 (feasible predictions, the
built-in ceiling effect, and the odds-ratio reading), two more:

- **Effects compose.** Log-odds is the scale on which independent influences add, so two regulators
  plausibly give `δ₁ + δ₂` — a sensible extrapolation for a conditional model.
- **The gradient is clean.** With `p̂ = σ(z)`, the `p̂(1−p̂)` in `∂L/∂p̂` cancels against `dσ/dz`:

  ```
  ∂L/∂δ = n (p̂ − u_obs)
  ```

  Reads times residual. Nothing divides by anything small, so a site predicted at 0.999 whose reads
  say 0.2 yields a large, finite, correctly-signed gradient. Predicting usage directly and then
  applying a binomial loss reintroduces the division — and induced sites live exactly at the boundary.

### 3.4 Three details that decide whether it works

**Baseline floor.** `logit(0) = −∞`, and measured zeros are the point. Use a Jeffreys-smoothed
baseline `ũ₀ = (k₀ + ½)/(n₀ + 1)`. A site with 0 of 240 control reads gets `ũ₀ ≈ 0.0021`, so
`logit(ũ₀) ≈ −6.2` and reaching 0.35 needs `δ ≈ +6.8` — large but learnable, and honest: the floor
tracks the depth actually available. Clip the offset to about ±8.

**The baseline must not share noise with the label.** This is the trap measured at event level, where
a no-learning rule beat every trained model because the same control noise sat on both sides
([`01_training_data.md`](../event_level/01_training_data.md) §5). The offset form *increases* the exposure, since
`u₀` enters the prediction directly. Per control batch: split the control replicates, estimate `ũ₀`
from one side, take label counts from the knockdown only, and never recycle the replicate that
produced `ũ₀`. Where replicates are too few, fall back to the out-of-batch baseline. **Verify** by
checking that "predict δ = 0 everywhere" scores near chance; if it does not, the split leaked.

**Masking is a modelling choice.** A position is labelled only when its competition set carries enough
reads in both conditions. Everything else is *unknown*, not zero, and must leave the loss. Unmasked,
millions of unsupported zeros would train the model to predict δ = 0 — already a strong baseline, and
it would look like success.

### 3.5 Loss

```python
import torch
from torch import Tensor


def betabinom_nll(
    k: Tensor,            # [N] knockdown reads using the site
    n: Tensor,            # [N] informative reads in its competition set
    logit_u0: Tensor,     # [N] logit of the independent control baseline
    delta: Tensor,        # [N] model output: shift in log-odds
    log_phi: Tensor,      # [N] model output: log concentration
    mask: Tensor,         # [N] bool, True where the label is supported
    offset_clip: float = 8.0,
) -> Tensor:
    """Beta-binomial NLL on knockdown counts, with the baseline as an offset.

    Returns the mean NLL over supported positions. Dropping the binomial
    coefficient is safe: it does not depend on the parameters.
    """
    z = logit_u0.clamp(-offset_clip, offset_clip) + delta
    mu = torch.sigmoid(z)
    phi = log_phi.clamp(-4.0, 8.0).exp()
    a, b = mu * phi, (1.0 - mu) * phi

    def lbeta(x: Tensor, y: Tensor) -> Tensor:
        return torch.lgamma(x) + torch.lgamma(y) - torch.lgamma(x + y)

    nll = -(lbeta(k + a, n - k + b) - lbeta(a, b))
    return (nll * mask).sum() / mask.sum().clamp(min=1)
```

`mask` multiplication rather than indexing keeps shapes static for the sharded data path. `log_phi`
needs a floor: an unconstrained φ drifting to zero lets the model declare every site uninformative and
drive the loss down without predicting anything.

**Where φ comes from.** Not a constant — the pilot's replicate correlations ran 0.43 to 0.73 across
regulators. Fit `log φ` as a head on the position representation and `z_R`, initialised from a global
estimate. Recall `n_eff → φ + 1` as `n → ∞`, so φ is a cap on how much any single site can be trusted:
with φ = 50, the weight ratio between an n = 20 site and an n = 2,000 site falls from 100× to 3.4×.

---

## 4. The junction head

Within a gene and sample the reads form a sparse matrix `J[d, a]`. Everything above is a
normalisation of it: **rows → u(a | d)** ("where does this donor go?"), **columns → u(d | a)** ("where
does this acceptor come from?"). A2's 0.70 is a row entry read from D1; D2's 0.70 is a column entry
read from A3. Both normalisations are needed — a model predicting only one cannot reproduce both
alt-5′ and alt-3′ events.

### 4.1 Scorer

For a candidate pair `(d, a)` with trunk representations `h_d`, `h_a`:

```
s(d, a) = h_dᵀ Uᵀ V h_a  +  wᵀ ψ(a − d)  +  cᵀ q_{d,a}
```

- `U`, `V` project into a shared rank-`r` space: the bilinear term costs `2rH`, not `H²`.
- `ψ(a − d)` encodes intron length as log length plus a few Fourier features, so the model can learn
  the real intron-length distribution rather than a monotone penalty.
- `q` carries pair context: annotated or not, pooled trunk features over the intron body
  (polypyrimidine content, branch-point score), base-model scores at both ends.
- Condition the scorer on `z_R` with the same FiLM vectors, so a regulator can change the *pairing*,
  not only per-site strength.

**Candidates.** In training: the observed junctions of that gene and sample, plus annotated ones,
because labels exist only there. At inference: sites from the class head above threshold, crossed
within an intron-length window, plus annotation. This asymmetry is a known source of optimism and
should be measured by scoring annotated-but-unobserved pairs at evaluation time.

### 4.2 Loss: the beta-binomial generalised

**The knockdown shift goes into the score, before the softmax:**

```
π^KD(a | d) = softmax_a [ s(d, a) + δ(d, a) ]
```

With two candidate acceptors, adding δ to one logit *is* adding δ to the log-odds, so this is the same
object as §3.3 with more categories. Two properties make it the primary form. **Conservation is
automatic**: the softmax renormalises, so a cryptic acceptor gaining strength necessarily takes usage
from its competitors, rather than that being hoped for in the loss. And **pure pairing changes have
somewhere to live**: in the 2×2 of §1.6, δ is large and positive on the diagonal and large and
negative off it, while the site-level δ is zero everywhere.

For each donor `d`, the natural likelihood over its row is a multinomial with
`π_{da} = softmax_a [s(d, a) + δ(d, a)]`. Letting the row probability vector vary, to absorb the same
overdispersion the beta-binomial handles, gives the **Dirichlet-multinomial**:

```
L_row(d) = −ln [ Γ(φ_d) Γ(n_d + 1) / Γ(n_d + φ_d) · Π_a Γ(k_da + φ_d π_da) / (Γ(φ_d π_da) Γ(k_da + 1)) ]
```

where `n_d` is the total leaving `d`, `k_da` the count on the junction to `a`, and Γ is computed via
`lgamma`. **With exactly two candidates this reduces term for term to §3.5**, so the position-level
and junction-level losses are one family and share an implementation.

Train row and column losses summed. They are two views of one matrix and will not agree exactly; if
the disagreement matters, a few Sinkhorn iterations over the score matrix make the normalisations
mutually consistent before the loss.

### 4.3 What this buys, and what it does not

Buys: "never both" in mutually exclusive exons becomes expressible, which §1.6 shows is not a matter
of taste — the margins are invariant under a complete change of pairing; the site marginal is *derived*
from the model's own row and column distributions plus the compatibility rule rather than defined by
hand; the matched-pair signature of a cassette exon becomes a constraint a per-position head could
violate silently. The genome scanner is unaffected — finding *where* splicing changes needs only the
per-position heads and no candidate list. The two heads share a trunk and one forward pass: the site
head runs at every nucleotide, the junction head only at candidate pairs gated by it, and a
**consistency term** requires the marginal implied by the junction head to match the site head's û, so
the site head is a fast approximation of the junction head rather than a second opinion.

Does not buy: transcripts. Two junctions supported by different short reads need not sit on the same
molecule, so isoforms with usage proportions remain a separate problem needing non-overlap
constraints and, realistically, long reads. This is also why "molecular inclusion" stayed
unidentifiable in §1.4. See
[`../../../../../docs/meta_layer/methods/03_virtual_transcripts_and_junction_pairing.md`](../../../../../docs/meta_layer/methods/03_virtual_transcripts_and_junction_pairing.md).

---

## 5. Build order

The P1 junction tables exist for all 232 HepG2 knockdowns, so nothing below waits on new data.

| Step | What | Target that decides whether to continue |
|---|---|---|
| **Labels** | Implement the compatibility test; emit `u(s \| p)` with counts, per sample | On the benchmark's cassette exons: constitutive flanking sites at 1, inner pair matching each other |
| **Null** | Depth-matched control-vs-control labels using every control pair across batches | The induced-site floor carries an uncertainty instead of resting on two numbers per batch |
| **P2a** | M2-S trunk + δ and log φ heads + beta-binomial loss, **no** regulator input | Beat "predict δ = 0" on held-out chromosomes. If not, the labels or the baseline split are wrong |
| **P2b** | Add the eCLIP channel and FiLM from `z_R` | Beat the no-regulator model on **held-out regulators** — the only test separating conditioning from volatility |
| **P2c** | Pair scorer with row and column Dirichlet-multinomial losses | Reproduce the direction of existing A3SS/A5SS events; recover matched inner pairs on cassette exons |

## 6. Open questions before P2a

1. **Unspliced reads.** Intron retention needs them and the junction counter discards them, keeping
   only reads with an `N` in the CIGAR. The first version of the labels ships without them, so
   retention is out of scope and exonic positions carry no label; the second pass over the alignments
   comes before training.
2. **Hidden width.** H = 32 was chosen for a classification head with no conditioning. FiLM on 32
   channels is a narrow bottleneck for 233 regulators.
3. **Where φ is tied.** Per position is most flexible and easiest to abuse; per regulator, or per
   regulator × depth decile, may be the honest middle.
4. **PRPF4 and DAZAP1.** Both disagree with rMATS badly (r = 0.15 and 0.43). Label bug or biology,
   before they enter training.
