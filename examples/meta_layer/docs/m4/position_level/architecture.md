# Predicting where splicing changes: the label and the model (M4K-S)

When a cell loses a splicing regulator, some splice sites are used more, some are used less, and a few appear that were silent before. The position-level M4 model, M4K-S, is meant to predict this: for any position in a stretch of RNA, and any regulator that has been knocked down, how much the use of that position as a splice site changes.

Before a model can learn that, two questions need exact answers.

1. **What number do we attach to a splice site?** "How much a site is used" sounds obvious and is not. Part 1 builds the definition from one small example. This part is implemented and checked.
2. **What model predicts that number?** Part 2 describes the architecture. It is a design that has not been built yet.

To follow Part 1 you need only two ideas: a gene is copied into RNA, and pieces called introns are then cut out of that RNA. Everything else is introduced where it is first used. This page follows [`scoping.md`](scoping.md), which set out the question and the data.

---

## Part 1. The label: how much is a splice site used?

### 1.1 Terminology: splice sites, junctions and reads

A freshly copied RNA molecule alternates between two kinds of stretch. **Exons** are kept. **Introns** are cut out, and the exons on either side are joined. Each cut has two ends, and each end has a name:

- A **donor** is the position where an intron starts.
- An **acceptor** is the position where an intron ends.
- A **junction** is one donor joined to one acceptor, with everything between them removed.

A sequencing experiment breaks the RNA from many cells into short pieces and reads off each piece. One such piece is a **read**, roughly a hundred letters long. Most reads lie inside a single exon. A read that happens to lie across a join is more useful: when it is laid back on the genome, its first part matches one exon, the rest matches another, and the removed intron shows up as a gap in the middle. Such a **junction read** is direct proof that one molecule joined exactly that donor to exactly that acceptor.

Counting junction reads gives one number per junction. Those counts are all the raw material Part 1 uses.

The **usage** of a site is the fraction of RNA molecules that splice there: 1.00 if every molecule does, 0.05 if one in twenty does. A fraction needs a denominator, so the real question is: *out of which molecules?* The rest of Part 1 is about getting that denominator right.

### 1.2 One example to carry through: a cassette exon

Take three exons in a row, E1, E2 and E3. The middle one is a **cassette exon**: the cell sometimes keeps it and sometimes leaves it out. That gives four splice sites and two ways to splice the region.

![A cassette exon: the region before splicing, the inclusion path used by 140 molecules, and the skipping path used by 60 molecules](figures/cassette-two-paths.svg)

| Site | What it is |
|---|---|
| D1 | donor at the end of E1 |
| A2 | acceptor at the start of E2 |
| D2 | donor at the end of E2 |
| A3 | acceptor at the start of E3 |

Three junctions are possible. J1 joins D1 to A2, J2 joins D2 to A3, and J3 joins D1 straight to A3. A molecule takes one of two paths:

| Path | Junctions it contains | D1 | A2 | D2 | A3 | Molecules |
|---|---|:-:|:-:|:-:|:-:|---:|
| Inclusion: E1, E2, E3 | J1 and J2 | ✓ | ✓ | ✓ | ✓ | 140 |
| Skipping: E1, E3 | J3 | ✓ | | | ✓ | 60 |

Read the table by column. **D1 and A3 are ticked on both paths. A2 and D2 are ticked on the inclusion path only.**

That is the whole reason D1 and A3 are called **constitutive** here: every path through this region uses them. It is a statement about the paths in the table. It is not read off a sequence motif or a high model score. In symbols, let ψ (psi) be the fraction of molecules on the inclusion path, here 140 / 200 = 0.70. Then:

```
usage(D1) = ψ + (1 − ψ) = 1.00      inclusion molecules use D1, and so do skipping molecules
usage(A2) = ψ           = 0.70      only inclusion molecules use A2
```

The same two lines hold for A3 and D2. So the answers we want are:

| Site | D1 | A2 | D2 | A3 |
|---|---:|---:|---:|---:|
| Usage | 1.00 | 0.70 | 0.70 | 1.00 |

One caution before going on. "Constitutive" is relative to the two paths drawn. A real gene may have a third path that nobody drew, such as another transcript start or a rarely used extra site. With real data we therefore never claim that a site is always used. We claim something narrower: every molecule that showed us what it did at D1 had spliced there.

Now suppose we cannot see molecules, only junction reads. To keep the arithmetic simple, assume each molecule contributes one read to each junction it contains:

| Junction | Joins | Which molecules contain it | Reads |
|---|---|---|---:|
| J1 | D1 to A2 | inclusion | 140 |
| J2 | D2 to A3 | inclusion | 140 |
| J3 | D1 to A3 | skipping | 60 |

Any rule that turns these three counts into usages has to return 1.00, 0.70, 0.70 and 1.00. That is the test.

### 1.3 A tempting rule, and where it breaks

Here is a rule that sounds reasonable: *compare a site with the other sites that connect to the same partner.*

It works for A2. A2's partner is D1, and reads leaving D1 go either to A2 (J1, 140 reads) or to A3 (J3, 60 reads). So A2 gets 140 / (140 + 60) = 0.70. Correct.

Now apply it to D1. D1 connects to A2 and to A3. At A3 there is another donor that also connects there: D2, through J2. The rule treats D2 as D1's competitor and counts the J2 reads against D1:

```
usage(D1) = (J1 + J3) / (J1 + J3 + J2) = 200 / 340 = 0.59      wrong: the answer is 1.00
```

![Counting junction J2 against donor D1 gives 0.59; leaving it out gives the correct 1.00](figures/denominator-trap.svg)

What went wrong is that **sharing a partner is not the same as being alternatives**. D1 and D2 both connect to A3, but no molecule chooses between them. An inclusion molecule splices at D1, runs through exon E2, and then splices at D2. It uses both, one after the other.

So what does a J2 read say about D1? Nothing. It does not show D1 being used, because the read does not reach D1. It does not show D1 being avoided either. It is simply silent about D1. The tempting rule turned 140 silent reads into 140 votes against.

The damage is not small. A site that every molecule uses would be labelled 59% used, and a model trained on that label would learn to reproduce it.

### 1.4 The rule: ask what each molecule did at the site

The fix is to stop comparing sites with each other. Take one site, call it `s`, and one molecule, and ask what that molecule did *at `s`*. There are only four possibilities.

![Four things one molecule can do at a splice site, with the read that would show each one](figures/site-outcomes.svg)

| What the molecule did at `s` | What the read looks like | Vote |
|---|---|---|
| Spliced at `s` | a gap that starts or ends exactly at `s` | one vote **for** |
| Cut `s` out | a gap that covers `s`, so `s` is inside the removed intron | one vote **against** |
| Passed through `s` without splicing | no gap at `s`: the read runs straight across it | one vote **against** |
| Never reached `s`, or its read lies somewhere else | nothing at `s` at all | **no vote** |

Each molecule gets at most one vote, and usage is the share of votes in favour:

```
usage(s) = k / n          k = votes for          n = votes for + votes against
```

Seen from the reads, this sorts every junction into one of three kinds for a given site:

| Evidence about site `s` | Meaning |
|---|---|
| The junction ends at `s` | that molecule spliced at `s` |
| The junction cannot sit on the same molecule as a use of `s` | that molecule did not splice at `s` |
| The junction could sit on the same molecule as a use of `s`, but does not show it | says nothing about `s` either way |

The third row is the one the tempting rule was missing. Most reads are silent about most sites, and a silent read must stay out of the denominator.

Now run the cassette exon through the rule, one site at a time. The picture shows the same three junctions four times, coloured by their vote on the highlighted site.

![The three junctions of the cassette exon, coloured by their vote on each of the four sites](figures/cassette-votes.svg)

| Site | Votes for | Votes against | Silent | Usage |
|---|---|---|---|---:|
| D1 | J1 + J3 = 200 | none | J2 | **1.00** |
| A2 | J1 = 140 | J3 = 60, which cuts A2 out | J2 | **0.70** |
| D2 | J2 = 140 | J3 = 60, which cuts D2 out | J1 | **0.70** |
| A3 | J2 + J3 = 200 | none | J1 | **1.00** |

All four answers match. Two details are worth noticing:

- **Nothing had to be chosen.** D1 has two partners, A2 and A3, and the rule never asks which one to compare against. Every read that splices at D1 is a vote for it, wherever the read lands.
- **A2 and D2 agree, but they are two separate measurements.** A2 compares J1 with J3. D2 compares J2 with J3. In real data J1 and J2 are never exactly equal, so the two numbers come out close, not identical.

### 1.5 The outcome a junction read cannot show: passing through

The cassette exon only needed the first two outcomes. The third, passing through, needs its own example: an exon with two possible ends.

Exon E1 can end at donor D1a, or run on a little further and end at D1b. Both donors join the same acceptor A2. Suppose 150 molecules use D1a and 50 use D1b.

![Two donors for one exon: molecules that splice at D1a cut D1b out, and molecules that splice at D1b pass through D1a](figures/alt-donor-pass-through.svg)

Look at each donor from the other one's point of view:

- **D1b, seen by a molecule that used D1a.** D1b lies inside the stretch that molecule removed. That is "cut out", and the junction read shows it directly: its gap covers D1b. 150 votes against D1b.
- **D1a, seen by a molecule that used D1b.** D1a lies inside the exon, which ran on past it. That is "passed through". There is no gap at D1a for a junction read to show.

So the third outcome has to be **inferred**. The reasoning runs like this. If a molecule had spliced at D1a, the stretch it removed would have contained D1b. So no molecule can splice at both. A molecule that spliced at D1b therefore did not splice at D1a, and the 50 reads at D1b count as 50 votes against D1a.

| Site | Votes for | Votes against | Usage |
|---|---|---|---:|
| D1a | 150 | 50 passed through, inferred from the reads at D1b | **0.75** |
| D1b | 50 | 150 cut it out | **0.25** |
| A2 | 200 | none | **1.00** |

The two donors add to 1.00, as two alternatives should.

This gives the general definition. A **rival** of a donor `s` is another donor that lies inside `s`'s *shortest* observed intron. The shortest one is used because anything inside it is inside every intron that starts at `s`, so it is cut out whenever `s` is used, whichever partner `s` joins. For an acceptor the picture is mirrored: its rivals are the acceptors inside its shortest intron, and two acceptors for one exon behave exactly like the two donors above.

The same definition explains why the tempting rule failed. In the cassette exon, D1's shortest intron ends at A2, and D2 lies beyond A2. D2 is outside it, so D2 is not a rival of D1, and its reads stay silent.

### 1.6 Keeping it to one vote: mutually exclusive exons

There is one place where the inference of 1.5 would count the same molecule twice. It shows up with **mutually exclusive exons**: two exons, Ea and Eb, of which every molecule keeps exactly one. Suppose 120 molecules keep Ea (isoform a) and 80 keep Eb (isoform b).

![Mutually exclusive exons: isoform b cuts the donor of exon a out and also uses a rival donor, but its 80 molecules vote once](figures/mutually-exclusive-one-vote.svg)

Consider Da, the donor at the end of Ea. Its 120 reads all go to A3, so its shortest intron runs from Da to A3. Now look at the 80 molecules of isoform b:

- Their first junction, from D1 to Ab, jumps over Ea. Its gap covers Da. That is "cut out": 80 votes against Da.
- Their second junction leaves from Db, and Db lies inside Da's shortest intron. So Db is a rival of Da, and by the reasoning of 1.5 its 80 reads would be 80 more votes against Da.

Both statements are true, and both are about **the same 80 molecules**. Counting them twice gives 120 / (120 + 80 + 80) = 0.43. Counting each molecule once gives 120 / (120 + 80) = 0.60, which is the right answer and agrees with the other end of the same exon.

The correction follows from asking how a molecule could come to leave from a rival. Either it passed through `s`, or it entered the stretch after `s`, through an acceptor that lies between `s` and the rival. A molecule that entered after `s` has voted already: it cut `s` out, or it left an earlier rival. So reads leaving a rival are first matched against reads that entered the stretch before it, and only the unmatched remainder counts as passing through.

Walking from Da towards the end of its shortest intron:

| Step | Site met | Reads | Entered and not yet matched | Added to "passed through" |
|---|---|---:|---:|---:|
| 1 | Ab, an acceptor | 80 enter | 80 | 0 |
| 2 | Db, a rival donor | 80 leave | 80 − 80 = 0 | 0 |

Nothing is added, so Da keeps its 80 votes against and comes out at 0.60.

Why match reads instead of simply ignoring any rival that has an acceptor in front of it? Because real data contains stray junctions with one or two reads. Take a rival donor with 15 reads, and in front of it an acceptor with 2:

| Step | Site met | Reads | Entered and not yet matched | Added to "passed through" |
|---|---|---:|---:|---:|
| 1 | an acceptor | 2 enter | 2 | 0 |
| 2 | a rival donor | 15 leave | 2 − 2 = 0 | 13 |

Two of the fifteen molecules are accounted for by the acceptor. The other thirteen must have come through the site, so they count. Ignoring the rival outright would let two stray reads erase a real alternative.

For an acceptor the walk is the same one read backwards: start at the acceptor, walk upstream to the start of its shortest intron, and exchange the roles of the two site types.

### 1.7 What the rule cannot tell you

The rule is exact on the examples above. On real data it rests on four limits, and each one is better stated than hidden.

- **It sees only the junctions observed in this sample.** A path that exists but produced no reads is invisible, so "nothing votes against this site" means "nothing we observed". This is why the label keeps the counts `k` and `n` and not only their ratio. Three votes out of four and 1,500 out of 2,000 are both 0.75, and they are not the same evidence.
- **A transcript that starts after the site looks like a pass-through.** If some molecules begin at a later start point, their first donor can be a rival of an earlier site, and its reads are counted against that site even though those molecules never contained it. Junction reads alone cannot tell the two cases apart.
- **Intron retention is not labelled yet.** A retained intron produces no junction at all. Seeing it needs reads that run across a site with no gap, which the junction counter does not keep. A second pass over the alignments will add them. That same pass can observe "passed through" directly, which would let it take the place of the inference in 1.5 and 1.6.
- **Votes are reads, and reads stand in for molecules.** The two agree when every molecule is equally likely to yield a read at each of its junctions. Coverage is never that even, so usage is an estimate with noise, which is one more reason the counts travel with it.

### 1.8 How common splicing patterns look in the usage track

With the rule in hand, each familiar splicing pattern leaves a recognisable mark on per-site usage. The numbers below come from running small hand-built examples through the label builder.

| Pattern | What per-site usage looks like | Example |
|---|---|---|
| Cassette exon | the two outer sites at 1; the two inner sites equal to each other | 1.00, 0.70, 0.70, 1.00 |
| Two donors for one exon (alternative 5′ site) | two nearby donors that add to 1; the shared acceptor at 1 | 0.75 + 0.25, and 1.00 |
| Two acceptors for one exon (alternative 3′ site) | the mirror image | 0.75 + 0.25, and 1.00 |
| Mutually exclusive exons | both ends of one exon equal; the two exons add to 1 | 0.60, 0.60 and 0.40, 0.40 |
| New exon inside an intron (cryptic exon) | two new sites with matching low usage; the outer sites stay at 1 | 0.05, 0.05 |
| Intron retention | no new sites; both ends of one intron drop together | not labelled yet (see 1.7) |

The cryptic exon is the pattern M4 cares about most, because it is the one that appears when a regulator is lost.

### 1.9 Site usage versus partner choice: why the label has two tables

Go back to the cassette exon and knock a regulator down. Suppose inclusion falls and skipping rises:

| Junction | Control reads | Knockdown reads |
|---|---:|---:|
| J1: D1 to A2 | 140 | 60 |
| J2: D2 to A3 | 140 | 60 |
| J3: D1 to A3 | 60 | 140 |

![Site usage and partner choice in control and after the knockdown](figures/site-vs-junction.svg)

Site usage changes exactly where we would hope:

| Site | Control | Knockdown | Change |
|---|---:|---:|---:|
| D1 | 1.00 | 1.00 | 0.00 |
| A2 | 0.70 | 0.30 | −0.40 |
| D2 | 0.70 | 0.30 | −0.40 |
| A3 | 1.00 | 1.00 | 0.00 |

This answers *where* usage changed: at the two ends of E2. Yet D1 did not sit still. It used to join A2 most of the time, and now it mostly joins A3. Its usage is unchanged, and its choice of partner is not.

Describing that takes a second quantity, the **junction share**. Two versions are useful:

- `p(a | d)`: of the reads that leave donor `d`, the fraction that land on acceptor `a`. Read the bar as "given".
- `p(d | a)`: of the reads that arrive at acceptor `a`, the fraction that came from donor `d`.

| Junction share | Control | Knockdown | In words |
|---|---:|---:|---|
| `p(A2 \| D1)` | 0.70 | 0.30 | D1 choosing the inclusion junction |
| `p(A3 \| D1)` | 0.30 | 0.70 | D1 choosing the skipping junction |
| `p(D2 \| A3)` | 0.70 | 0.30 | A3 receiving the inclusion junction |
| `p(D1 \| A3)` | 0.30 | 0.70 | A3 receiving the skipping junction |

One warning, because it is the denominator trap of 1.3 in another form. `p(D1 | A3) = 0.30` in control does **not** mean that 30% of molecules use D1. It means that 30% of the reads arriving at A3 came straight from D1. Every molecule uses D1.

Can the site numbers stand in for the junction numbers? No. Take one intron with two donors and two acceptors, and 200 reads in each condition:

```
control                 knockdown
      A1   A2                 A1   A2
D1    50   50           D1   100    0
D2    50   50           D2     0  100
```

Every row total and every column total is the same before and after, so all four sites have usage 0.50 in both conditions and the per-site track does not move. What changed is the pairing: D1 used to join either acceptor, and now joins only A1. Only the junction table sees it. Note what it does and does not show. It shows which donor pairs with which acceptor. It does not show which junctions sit together on one molecule, which short reads cannot reveal.

So the label has two parts, and Part 2 gives the model an output for each:

| Table | One row per | Answers |
|---|---|---|
| Site usage | splice site | where does usage change, and by how much? |
| Junction share | donor and acceptor pair | which connections were redistributed? |

### 1.10 What the label builder writes

The rule is implemented in [`08_build_position_labels.py`](../../../../data_preparation/m4/08_build_position_labels.py), which reads one sample's junction counts and writes three tables.

| Table | One row per | Columns that matter |
|---|---|---|
| `site_usage_<sample>.parquet` | observed splice site | `k` (votes for), `n` (votes for plus against), `usage` (`k / n`, for inspection), `splice_type`, `gene_id` |
| `junction_usage_<sample>.parquet` | observed junction | `k_row`, `n_row` (this junction's reads, and all reads leaving its donor); `k_col`, `n_col` (the same for its acceptor) |
| `spanning_depth_<sample>.parquet` | stretch of genome | `depth`: the number of reads whose gap covers that stretch |

Three choices are worth knowing about.

- **Counts, not ratios.** The model's loss uses `k` and `n` directly, so a site seen on 2,000 reads weighs more than one seen on 12.
- **No threshold.** How many reads a site needs before it is trusted is a training-time choice, so nothing is filtered out of the label.
- **An honest zero is different from "unknown".** A position with no reads of its own is absent from the site table. The third table supplies its denominator: a position that 240 reads cut out has `k = 0` and `n = 240`, a real zero. A position that no read covers has `n = 0` and stays unknown. Without this, the only positions with labels would be the ones where something happened.

The builder checks itself. On real data it confirms that the outer sites of clean cassette exons come out at exactly 1.00, that the two inner sites agree, that two-donor and two-acceptor pairs add to 1.00, and that sites carry the expected sequence motif on each strand. A fifth check runs the mutually exclusive exons of 1.6 on both strands. All five pass.

```bash
# one sample, with the checks (seconds on a laptop)
python examples/data_preparation/m4/08_build_position_labels.py \
    --samples ENCSR003EKR_ENCFF383BBD --validate
```

Labels exist for this validation sample. Building them for every knockdown and control sample is the next run.

### Summary of Part 1

- Usage of a site is `k / n`: molecules that spliced there, out of molecules that showed what they did there.
- A molecule votes **for** by splicing at the site, and **against** by cutting it out or passing through it. Anything else is silent.
- "Passed through" cannot be seen in a junction read, so it is inferred from rival sites, with reads matched so that no molecule votes twice.
- A site that every observed path uses comes out at 1.00, whatever its partners do.
- Partner choice is a separate quantity, the junction share, and it can change while site usage does not.

---

## Part 2. The model

Part 2 records the design of the model that will predict these labels. It is written more tersely than Part 1 and nothing in it has been built yet.

## 2. Backbone: start from M2-S

Three reasons, and one caveat.

1. **It already produces the right object.** `MetaSpliceModel` (`src/agentic_spliceai/splice_engine/meta_layer/models/meta_splice_model_v3.py`) maps a 5,001 bp window of sequence, 3 base-score channels and 9 multimodal tracks to a per-position representation. Everything that changes is downstream of the fusion blocks, and `MetaSpliceConfig`'s `variant` field takes an arbitrary string, so a new variant needs no structural change. It cannot be `"M4-S"`: that string is already documented on `predict_delta()` for reference-versus-alternate variant scoring, which is M4V. The per-nucleotide knockdown model is **M4K-S**, following the `<variant>.<arch>.<corpus>` convention, where the letter after M4 names the perturbation type.
2. **It is trained on the sites that can have partial usage.** M1-S learns MANE, where nearly every site is constitutive at usage 1. M2-S is trained on Ensembl precisely to catch competing donors and minor isoforms.
3. **The architecture question is already answered.** The M2-S search found cat-fusion, local cross-attention and wider dilations all tie near PR-AUC 0.80, with global attention worse; the leverage was upstream in features and labels (`../../m2/architecture_and_inductive_bias_lessons.md`). There is no case for a new fusion mechanism.

**Caveat:** that invariance was measured for a classification target with no conditioning input. It says fusion is not the lever; it does not promise H = 32 suffices once a regulator embedding must interact with the position features. Sweep hidden width; do not inherit it.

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

- **As a per-position track.** Append R's eCLIP signal, aligned to the window, as a tenth multimodal channel. Cheapest and most local interaction: *"R binds 40 bp into this intron"* is exactly what the convolutional trunk is built to use. Available for 104 of 185 regulators, so missing values need a learned missing-data embedding, not a zero fill.
- **As a global modulation.** Compute `z_R` from sources that exist for unseen regulators (sequence motif, ESM embedding, binding summary statistics) and emit per-channel scale and shift, `h_i ← γ(z_R) ⊙ h_i + β(z_R)`. FiLM is the smallest explicit interaction that touches every channel and preserves the trunk; the bilinear `hᵀ W z_R` of [`02_model_architecture.md`](../event_level/02_model_architecture.md) §3.2 is the general version.

Apply FiLM to the **last two** of the four fusion blocks. Early modulation makes the regulator rewrite low-level sequence features, which is harder to fit and biologically backwards.

### 3.2 Heads

| Head | Output | Why |
|---|---|---|
| **δ** | Two scalars per position (donor role, acceptor role). `û^KD = σ(logit(ũ₀) + δ)` | The target. Two, because the competition sets differ by role |
| **log φ** | One scalar | Makes the loss adaptive; doubles as per-prediction confidence for ranking candidates |
| **site class** | The original donor / acceptor / background output | Multi-task anchor with abundant labels; a usage prediction at a non-site is meaningless |
| **pair scores** | §4 | Partner choice can change while site usage does not (§1.9), so junction structure must be represented |

### 3.3 Why δ is a log-odds shift, not a usage change

Beyond the three reasons already in `02_model_architecture.md` §4.1 (feasible predictions, the built-in ceiling effect, and the odds-ratio reading), two more:

- **Effects compose.** Log-odds is the scale on which independent influences add, so two regulators plausibly give `δ₁ + δ₂`, a sensible extrapolation for a conditional model.
- **The gradient is clean.** With `p̂ = σ(z)`, the `p̂(1−p̂)` in `∂L/∂p̂` cancels against `dσ/dz`:

  ```
  ∂L/∂δ = n (p̂ − u_obs)
  ```

  Reads times residual. Nothing divides by anything small, so a site predicted at 0.999 whose reads say 0.2 yields a large, finite, correctly-signed gradient. Predicting usage directly and then applying a binomial loss reintroduces the division, and induced sites live exactly at the boundary.

### 3.4 Three details that decide whether it works

**Baseline floor.** `logit(0) = −∞`, and measured zeros are the point. Use a Jeffreys-smoothed baseline `ũ₀ = (k₀ + ½)/(n₀ + 1)`. A site with 0 of 240 control reads gets `ũ₀ ≈ 0.0021`, so `logit(ũ₀) ≈ −6.2` and reaching 0.35 needs `δ ≈ +6.8`. That is large but learnable, and honest: the floor tracks the depth actually available. Clip the offset to about ±8.

**The baseline must not share noise with the label.** The event-level study measured this leak: when the same control noise sits on both sides, a score looks good for a reason that has nothing to do with learning ([`01_training_data.md`](../event_level/01_training_data.md) §5). The offset form *increases* the exposure, since `u₀` enters the prediction directly. Per control batch: split the control replicates, estimate `ũ₀` from one side, take label counts from the knockdown only, and never recycle the replicate that produced `ũ₀`. Where replicates are too few, fall back to the out-of-batch baseline. **Verify** by checking that "predict δ = 0 everywhere" scores near chance; if it does not, the split leaked.

**Masking is a modelling choice.** A position is labelled only when its competition set carries enough reads in both conditions. Everything else is *unknown*, not zero, and must leave the loss. Unmasked, millions of unsupported zeros would train the model to predict δ = 0, which is already a strong baseline, and it would look like success.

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

`mask` multiplication rather than indexing keeps shapes static for the sharded data path. `log_phi` needs a floor: an unconstrained φ drifting to zero lets the model declare every site uninformative and drive the loss down without predicting anything.

**Where φ comes from.** Not a constant: the pilot's replicate correlations ran 0.43 to 0.73 across regulators. Fit `log φ` as a head on the position representation and `z_R`, initialised from a global estimate. Recall `n_eff → φ + 1` as `n → ∞`, so φ is a cap on how much any single site can be trusted: with φ = 50, the weight ratio between an n = 20 site and an n = 2,000 site falls from 100× to 3.4×.

---

## 4. The junction head

Within a gene and sample the reads form a sparse matrix `J[d, a]`. Everything above is a normalisation of it: **rows → u(a | d)** ("where does this donor go?"), **columns → u(d | a)** ("where does this acceptor come from?"). A2's 0.70 is a row entry read from D1; D2's 0.70 is a column entry read from A3. Both normalisations are needed: a model predicting only one cannot reproduce both alt-5′ and alt-3′ events.

### 4.1 Scorer

For a candidate pair `(d, a)` with trunk representations `h_d`, `h_a`:

```
s(d, a) = h_dᵀ Uᵀ V h_a  +  wᵀ ψ(a − d)  +  cᵀ q_{d,a}
```

- `U`, `V` project into a shared rank-`r` space: the bilinear term costs `2rH`, not `H²`.
- `ψ(a − d)` encodes intron length as log length plus a few Fourier features, so the model can learn the real intron-length distribution rather than a monotone penalty.
- `q` carries pair context: annotated or not, pooled trunk features over the intron body (polypyrimidine content, branch-point score), base-model scores at both ends.
- Condition the scorer on `z_R` with the same FiLM vectors, so a regulator can change the *pairing*, not only per-site strength.

**Candidates.** In training: the observed junctions of that gene and sample, plus annotated ones, because labels exist only there. At inference: sites from the class head above threshold, crossed within an intron-length window, plus annotation. This asymmetry is a known source of optimism and should be measured by scoring annotated-but-unobserved pairs at evaluation time.

### 4.2 Loss: the beta-binomial generalised

**The knockdown shift goes into the score, before the softmax:**

```
π^KD(a | d) = softmax_a [ s(d, a) + δ(d, a) ]
```

With two candidate acceptors, adding δ to one logit *is* adding δ to the log-odds, so this is the same object as §3.3 with more categories. Two properties make it the primary form. **Conservation is automatic**: the softmax renormalises, so a cryptic acceptor gaining strength necessarily takes usage from its competitors, rather than that being hoped for in the loss. And **pure pairing changes have somewhere to live**: in the 2×2 of §1.9, δ is large and positive on the diagonal and large and negative off it, while the site-level δ is zero everywhere.

For each donor `d`, the natural likelihood over its row is a multinomial with `π_{da} = softmax_a [s(d, a) + δ(d, a)]`. Letting the row probability vector vary, to absorb the same overdispersion the beta-binomial handles, gives the **Dirichlet-multinomial**:

```
L_row(d) = −ln [ Γ(φ_d) Γ(n_d + 1) / Γ(n_d + φ_d) · Π_a Γ(k_da + φ_d π_da) / (Γ(φ_d π_da) Γ(k_da + 1)) ]
```

where `n_d` is the total leaving `d`, `k_da` the count on the junction to `a`, and Γ is computed via `lgamma`. **With exactly two candidates this reduces term for term to §3.5**, so the position-level and junction-level losses are one family and share an implementation.

Train row and column losses summed. They are two views of one matrix and will not agree exactly; if the disagreement matters, a few Sinkhorn iterations over the score matrix make the normalisations mutually consistent before the loss.

### 4.3 What this buys, and what it does not

Buys: changes in pairing become expressible. The 2×2 of §1.9 leaves every site usage untouched while the pairing changes completely, and only a junction-level output can represent that. The matched-pair signature of a cassette exon becomes a constraint, where a per-position head could violate it silently. The genome scanner is unaffected: finding *where* splicing changes needs only the per-position heads and no candidate list. The two heads share a trunk and one forward pass. The site head runs at every nucleotide, and the junction head runs only at candidate pairs gated by it.

A **consistency term** ties the two together: the site usage implied by the junction head should match the site head's û. One caution applies. Junction shares alone are not enough to compute a site usage, because pooling a site's partners needs their relative read weights and the one-vote rule of §1.4 to §1.6. The consistency term is therefore computed from predicted junction intensities, not from normalised shares.

Does not buy: transcripts. Two junctions supported by different short reads need not sit on the same molecule, so isoforms with usage proportions remain a separate problem needing non-overlap constraints and, realistically, long reads. It is the same limit §1.9 ran into: a junction table shows pairings, not which junctions share a molecule. See [`../../../../../docs/meta_layer/methods/03_virtual_transcripts_and_junction_pairing.md`](../../../../../docs/meta_layer/methods/03_virtual_transcripts_and_junction_pairing.md).

---

## 5. Build order

The P1 junction tables exist for all 232 HepG2 knockdowns, so nothing below waits on new data.

| Step | What | Target that decides whether to continue |
|---|---|---|
| **Labels** | Site usage under the one-vote rule, junction shares and spliced-over depth, with counts, per sample (Part 1) | Done on the validation sample: outer sites of cassette exons at exactly 1, inner pairs matching, and the other checks of §1.10 passing. The run over every sample is next |
| **Null** | Depth-matched control-vs-control labels using every control pair across batches | The induced-site floor carries an uncertainty instead of resting on two numbers per batch |
| **P2a** | M2-S trunk + δ and log φ heads + beta-binomial loss, **no** regulator input | Beat "predict δ = 0" on held-out chromosomes. If not, the labels or the baseline split are wrong |
| **P2b** | Add the eCLIP channel and FiLM from `z_R` | Beat the no-regulator model on **held-out regulators**, the only test separating conditioning from volatility |
| **P2c** | Pair scorer with row and column Dirichlet-multinomial losses | Reproduce the direction of existing A3SS/A5SS events; recover matched inner pairs on cassette exons |

## 6. Open questions before P2a

1. **Unspliced reads.** Intron retention needs them and the junction counter discards them, keeping only reads with an `N` in the CIGAR. The first version of the labels ships without them, so retention is out of scope and exonic positions carry no label; the second pass over the alignments comes before training. Two things have to be settled when it arrives. An unspliced read across a site observes the pass-through outcome of §1.5 directly, so it must take the place of the rival-site inference there, not be added to it, or those molecules vote twice. And some unspliced reads come from RNA that has not finished splicing, which is not a decision against the site.
2. **Hidden width.** H = 32 was chosen for a classification head with no conditioning. FiLM on 32 channels is a narrow bottleneck for 233 regulators.
3. **Where φ is tied.** Per position is most flexible and easiest to abuse; per regulator, or per regulator × depth decile, may be the honest middle.
4. **PRPF4 and DAZAP1.** Both disagree with rMATS badly (r = 0.15 and 0.43). Label bug or biology, before they enter training.
