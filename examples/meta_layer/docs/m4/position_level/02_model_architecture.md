# Predicting where splicing changes, part 2: the model (M4K-S)

*Part 2 of 2. Previous: [part 1, how much is a splice site used?](01_usage_labels.md) Supplement: [2a, conditioning on any intervention](02a_general_conditioning.md).*

[Part 1](01_usage_labels.md) settled what we measure. For every splice site in a sample it gives two counts: `k`, the molecules that spliced there, and `n`, the molecules that showed what they did there. Usage is `k / n`. A second table records which donor joined which acceptor.

This page describes the model that will predict those numbers after a regulator is knocked down. The model is called **M4K-S**: M4 is the family of models for splicing under perturbation, K stands for knockdown, and S means it reads sequence position by position.

Two things to know before starting:

- **This is a design.** None of it has been built yet. Each choice comes with its reason, so that it can be challenged before code exists.
- **What you need.** The basic ideas of a neural network: a layer turns numbers into other numbers, and a loss says how wrong the output is. Odds, log-odds, the sigmoid and the two probability distributions used here are all introduced from scratch.

---

## 2.1 The task: the general question, and the case built first

**The general question.** Given a stretch of RNA, the state of the cell, and a change from one condition to another, predict how usage changes at each position and in each role (donor or acceptor). Written compactly:

```
predicted change in usage at position i, role r  =  F( X, C, a₀, a₁ )
```

| Symbol | Meaning | In this page |
|---|---|---|
| `X` | the DNA window and the evidence aligned to it | the same |
| `C` | the cellular context: which cells, in what state | one cell line throughout, so it is not a separate input. What the model knows about the cell is its measured control usage |
| `a₀` | the reference condition | cells given a non-targeting control |
| `a₁` | the intervention | one regulator knocked down |
| `i`, `r` | a position in the window, and the donor or acceptor role | the same |
| `F` | the model, with everything it has learned | M4K-S |

Nothing in that question says the intervention has to be a knockdown. A drug treatment or a stress condition has the same shape: a reference, an intervention, and a change in usage. This page builds the case for which data exist today, regulator knockdowns, and it supplies the reference as a measurement (control usage) instead of asking the model to predict it. The model is laid out so that only one component, the description of the condition, would need to change for another kind of intervention. [Supplement 2a](02a_general_conditioning.md) takes that up.

**The case built first.** Pick one stretch of RNA, 5,001 positions long, and one regulator that was knocked down. The model is asked: at each position, how does usage change?

| What goes in | What it is |
|---|---|
| DNA sequence | the letters of the window |
| Evidence tracks | per-position signals the project already computes, such as conservation and chromatin state, plus the scores of a standard splice-site predictor |
| The regulator | which protein was removed, described in a way that also works for a protein the model has never seen |
| Control usage | the usage of each position in cells where nothing was knocked down. This is measured, not predicted. It is a different thing from the predictor's score in the row above: a score says how much a position looks like a splice site, and usage says how often the cell used it |

| What comes out, at every position | Example |
|---|---|
| A shift for the donor role and a shift for the acceptor role | "as an acceptor, this position is used much less after the knockdown" |

Three positions from the cassette exon of part 1 show the range of answers the model has to give:

| Position | Control usage | Usage after knockdown | What the model should say |
|---|---:|---:|---|
| A2, the acceptor of the cassette exon | 0.70 | 0.30 | a large drop |
| D1, the donor before it | 1.00 | 1.00 | no change |
| A position deep in an intron, never used | 0.00 | 0.05 | a new site appears |

The third row is the one that matters most. No list of candidate sites is handed to the model. It scores every position, so a site that is silent in control cells can still be found.

Two details about the shape of the output. It has one pair of numbers per position, so for a batch of windows it is a block of size batch × positions × 2. And the positions do not compete with each other: many sites are used in the same molecule, so there is no "pick one position" step.

![The model at a glance: inputs, encoders, a shared trunk adjusted by the regulator, and four outputs](figures/model-overview.svg)

The rest of the page goes through this picture piece by piece: the trunk (2.2), what the main output means (2.3 and 2.4), how the regulator enters (2.5), how the model is trained (2.6 to 2.8), the outputs together (2.9), and the junction output (2.10).

## 2.2 Start from a model that already reads splice sites

The project already has a model, **M2-S**, that takes the same kind of window and produces one small vector of 32 numbers for every position. That vector is a summary of "what this position looks like as a possible splice site", built from the sequence around it and the evidence tracks. M2-S uses the vector to label each position as donor, acceptor or neither.

In the picture this is everything up to the grey bar marked *h*: two encoders, then four **fusion blocks** that mix what the sequence says with what the evidence tracks say. The code is `MetaSpliceModel` in `src/agentic_spliceai/splice_engine/meta_layer/models/meta_splice_model_v3.py`.

M4K-S keeps that trunk and changes only what happens after it. There are three reasons.

1. **It already produces the right kind of object.** A usage shift at every position needs a representation at every position, and M2-S has one. Everything new sits after the fusion blocks.
2. **It was trained on sites that are only partly used.** An earlier model, M1-S, learned from a curated annotation in which nearly every site is used by every molecule. M2-S was trained on a broader annotation that includes alternative and minor sites, which are exactly the ones whose usage can move.
3. **The fusion design is a tested starting point.** Several ways of combining sequence with evidence were tried for M2-S and came out level, with the gains coming from better features and labels instead ([the M2-S architecture notes](../../m2/architecture_and_inductive_bias_lessons.md)). So there is no reason to begin with a new mechanism.

One caution. That search was run for a different job: recognising sites, with no regulator input. Predicting a response is a new problem, because the model has to learn *which contexts respond to which interventions*. So the M2-S result is a reason to start here, not proof that the design is right. In particular it does not show that 32 numbers per position are enough once a description of the regulator has to interact with them. The width and the way the regulator is fed in will both be tested, not inherited.

A note on names. The model's configuration carries a variant name, and `M4-S` is already used there for a different member of the family: scoring a DNA variant by comparing the reference sequence with the altered one. The knockdown model takes the name `M4K-S` so the two cannot be confused.

## 2.3 What to predict: a shift in log-odds

The obvious target is the change in usage itself: 0.30 − 0.70 = −0.40 for the cassette acceptor. It has two problems.

- **It can produce impossible answers.** A site at 0.95 with a predicted change of +0.20 lands at 1.15. A site at 0.05 with a predicted change of −0.40 lands at −0.35.
- **The same biology gives different changes.** A site already used by 99% of molecules has almost no room to rise, and a lot of room to fall. A model predicting raw changes has to learn that ceiling separately for every starting point.

Both problems go away on a different scale.

**Odds and log-odds.** If 70% of molecules use a site, then for every 3 that do not, 7 do. The **odds** are 0.70 / 0.30 = 2.33. The **log-odds** are the natural logarithm of that, 0.85. Turning usage into log-odds is written `logit(u)`:

| Usage `u` | 0.01 | 0.05 | 0.30 | 0.50 | 0.70 | 0.95 | 0.99 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Log-odds `logit(u)` | −4.60 | −2.94 | −0.85 | 0 | +0.85 | +2.94 | +4.60 |

Usage lives between 0 and 1. Log-odds can be any number, with 0 meaning "half the molecules". Going back from log-odds to usage is the **sigmoid** function, written `σ`, the S-shaped curve in the figure below.

**The prediction.** The model outputs one number per position and role, called `δ` (delta). It is added to the control log-odds, and the sigmoid turns the result back into a usage:

```
usage after knockdown  =  σ( logit(control usage)  +  δ )
```

For the cassette acceptor, going from 0.70 to 0.30 means going from log-odds +0.85 to −0.85, so `δ = −1.69`. Now apply that same `δ` to sites that start elsewhere:

![One shift in log-odds applied at three starting points: a large change in the middle, small changes near 0 and 1](figures/log-odds-shift.svg)

| Control usage | After a shift of −1.69 | Change in usage |
|---:|---:|---:|
| 0.99 | 0.95 | −0.04 |
| 0.70 | 0.30 | −0.40 |
| 0.05 | 0.01 | −0.04 |

One shift, three different changes, and none of them leaves the range 0 to 1. This is why the shift is the better thing to predict:

- **Every prediction is a valid usage.** The sigmoid cannot return a value outside 0 to 1.
- **The ceiling comes for free.** A site near 1 barely moves up and a site near 0 barely moves down, without the model having to learn it.
- **It reads as a statement about odds.** A shift of −1.69 multiplies the odds by about 0.18, wherever the site started.
- **Effects add up.** Log-odds is the scale on which separate influences combine by addition. Two knockdowns that each shift a site by −1 would take it from 0.70 to 0.46 and then to 0.24, a sensible guess for a combination nobody measured.

The change in usage is still what a person wants to read, so it is reported next to the shift: predicted usage after knockdown, minus control usage.

## 2.4 The baseline: measured control usage, handled with care

The formula above starts from the control usage of each position. Three things about that starting point need attention.

**It is an input, so it has to exist.** The model is told how the cell splices before the knockdown and predicts the departure from it. For a cell type with no control measurement, the baseline would have to be predicted too, and that is a separate task this design does not take on.

**Zero reads is not the same as impossible.** Many positions have no reads using them in control cells. Their usage is 0, and `logit(0)` is minus infinity, from which no finite shift can ever move. That would make new sites, the main target, unpredictable. So the baseline is nudged off the edges:

```
baseline  =  (k₀ + ½) / (n₀ + 1)          k₀, n₀ = the control counts at that position
```

This adds half a vote for and half a vote against. Its effect depends on how many reads there are, which is the point:

| Control reads `k₀` of `n₀` | Baseline | Log-odds | Shift needed to reach usage 0.35 |
|---|---:|---:|---:|
| 0 of 12 | 0.038 | −3.2 | +2.6 |
| 0 of 240 | 0.002 | −6.2 | +5.6 |
| 168 of 240 | 0.699 | +0.8 | −1.5 |
| 240 of 240 | 0.998 | +6.2 | −6.8 |

A position that 240 molecules passed without using is more convincingly silent than one that 12 passed, so it starts lower and needs a bigger shift to wake up. The baseline's log-odds is also clipped to the range −8 to +8, so no single position can demand an unbounded shift.

**The control reads that set the baseline must not also be the reads the change is judged against.** This one is easy to get wrong. Take a site whose true usage is 0.50 in both conditions, measured with 20 reads. By chance the control shows 6 of 20, a usage of 0.30. The knockdown shows 10 of 20. That looks like a rise of +0.20, and nothing happened.

Now give a predictor that same control value as its baseline. It only needs one rule, with no biology in it: *a site that looks low will rise, a site that looks high will fall.* Unlucky control measurements drift back toward the truth, so the rule is right more often than not.

![When the same control reads set the baseline and define the change, a rule with no biology is right 60% of the time; with separate replicates it is right 50% of the time](figures/baseline-split.svg)

In a simulation with no real change anywhere, that rule gets the direction of change right for 60% of sites when the same control reads do both jobs, and for 50% when they are kept apart. So the design keeps them apart:

- The control samples come in replicates. One replicate sets the baseline the model sees.
- The label counts come from the knockdown sample only.
- When a change has to be measured, for evaluation, it is measured against the other control replicate.
- Where a regulator has too few control replicates, the baseline comes from a different control batch.

The test that this worked is direct: a rule with no biology in it, such as the one above, must score at chance. If it does not, control reads have leaked from one job into the other. The [event-level study](../event_level/01_training_data.md) measured this same leak, which is how it came to be designed out here.

## 2.5 Telling the model which regulator was removed

The regulator enters the model twice, because it has two kinds of effect.

**As a track along the window.** For many regulators there is an experiment (eCLIP) that maps where the protein binds RNA. Laid along the window, that map becomes one more evidence track. It lets the model use facts like "the regulator binds 40 positions into this intron", which is local information of exactly the kind the trunk is built to combine with sequence.

A binding map does not exist for every regulator. A missing map cannot be filled with zeros, because zero already means "measured, and it does not bind here". Regulators without a map get a separate learned "not measured" signal.

**As an adjustment to the whole trunk.** The second route does not depend on position. The regulator is summarised as a list of numbers, written `z`, built from things that are available for any protein: the short sequence pattern it recognises, a representation of the protein from a protein language model, and summary statistics of its binding. Because `z` is computed from the protein and not looked up in a table of known regulators, a protein the model has never trained on still gets one.

From `z`, a small network produces two numbers for each of the trunk's channels: a scale `γ` (gamma) and a shift `β` (beta). Every position's vector is then adjusted channel by channel:

```
new value  =  γ × old value  +  β
```

This is called FiLM (feature-wise linear modulation). A made-up example with four channels shows what it does. The same position, under two different regulators:

| | Channel 1 | Channel 2 | Channel 3 | Channel 4 |
|---|---:|---:|---:|---:|
| Position vector | 0.8 | −0.2 | 1.5 | 0.4 |
| Regulator A: scale `γ` | 1.0 | 2.0 | 0.5 | 1.0 |
| Regulator A: shift `β` | 0 | +0.1 | 0 | −0.3 |
| **Adjusted for A** | **0.8** | **−0.3** | **0.75** | **0.1** |
| Regulator B: scale `γ` | 0.2 | 1.0 | 1.0 | 3.0 |
| Regulator B: shift `β` | 0 | 0 | +0.5 | 0 |
| **Adjusted for B** | **0.16** | **−0.2** | **2.0** | **1.2** |

Regulator A turns channel 3 down and channel 2 up. Regulator B nearly switches channel 1 off and amplifies channel 4. If a channel has learned to carry, say, "pyrimidine-rich stretch upstream", then a regulator that acts through such stretches can make that channel count for more.

The adjustment does not push usage up or down everywhere. The same scale and shift are applied at every position, but every position starts from a different vector, so the result differs from place to place. What the regulator changes is how the later layers weigh local evidence.

Two starting choices, both to be tested:

- **Where.** The adjustment is applied to the last two of the four fusion blocks. That leaves the early reading of sequence as the trunk learned it and conditions the later interpretation. Whether conditioning earlier helps is an open question, not a settled one.
- **How it starts.** At the beginning of training the scales are near 1 and the shifts near 0, so adding the regulator does not disturb what the trunk already knows.

## 2.6 Training, step 1: count reads, do not compare ratios

A model learns by being told how wrong it was. The simplest measure would be the gap between predicted and observed usage. Part 1 already showed why that is not enough:

| Site | Reads using it | Reads in total | Observed usage | How sure we are |
|---|---:|---:|---:|---|
| A | 3 | 4 | 0.75 | barely: give or take 0.22 |
| B | 1,500 | 2,000 | 0.75 | very: give or take 0.01 |

A loss on the ratio treats A and B the same. Missing B by 0.2 is a real error. Missing A by 0.2 is well within its noise.

The loss therefore works on the counts. It asks: *if the true usage were what the model predicts, how probable is it that `k` of these `n` reads used the site?* For independent reads this probability comes from the **binomial** distribution, the same one that gives the chance of `k` heads in `n` coin flips. The loss is the negative logarithm of that probability, so an improbable observation costs a lot.

Two properties follow, and both are wanted:

- **More reads, more weight.** Being wrong about site B is penalised far more than being wrong about site A.
- **The learning signal is well behaved.** The amount by which the model is told to change its shift is simply the number of reads times the gap between predicted and observed usage. Nothing is divided by a small number, even for a site predicted at 0.999 whose reads say 0.2. Predicting usage directly, without the log-odds step of 2.3, would bring such a division back, and new sites sit exactly at that edge.

## 2.7 Training, step 2: replicates disagree more than coin flips would

The binomial assumes each read is an independent coin flip. If that were all, site B would be pinned down to within 0.01, and two replicates of the same experiment would agree to that precision.

They do not. Across the knockdowns, the change measured in one replicate agrees only moderately with the change measured in the other, more for some regulators than for others ([supplement 1a, section 1a.6](01a_knockdown_data.md)). Cell cultures differ, sample preparation differs, and the usage of a site in a given sample wanders around its typical value by more than read sampling explains.

A model trained with the plain binomial takes deep sites at their word. A few sites with thousands of reads would dominate training, and the model would be pushed to fit their sample-to-sample wander.

The fix is the **beta-binomial** distribution. It keeps the coin flips and adds one more step: the usage in any one sample is itself drawn from a spread around the predicted value. One number, written `φ` (phi), sets how tight that spread is.

- Large `φ`: samples hardly wander. The beta-binomial behaves like the binomial.
- Small `φ`: samples wander a lot. Even very many reads say little about the typical usage.

The practical consequence is a ceiling on how much any one site can count. Under the beta-binomial, `n` reads are worth this many independent ones:

```
effective reads  =  n × (1 + φ) / (n + φ)          which never exceeds φ + 1
```

![Effective reads against observed reads: without a limit the two grow together; under the beta-binomial they level off at phi plus one](figures/counts-and-confidence.svg)

| Reads at the site | 4 | 20 | 200 | 2,000 |
|---|---:|---:|---:|---:|
| Effective reads, `φ = 50` | 3.8 | 14.6 | 40.8 | 49.8 |

With `φ = 50`, site B with its 2,000 reads counts about 3.4 times as much as a site with 20, not 100 times. Shallow sites are left almost untouched.

**Where `φ` comes from.** It is not one fixed number, since some regulators and some sites are noisier than others. The model predicts it, as a second output at every position, from the same position vector and the same regulator description. It is kept inside fixed limits. Without a lower limit the model could lower its loss by declaring every site hopelessly noisy and predicting nothing.

One caution about reading `φ`. It describes how much samples wander at a site. It is not the model's confidence in its own prediction. It says nothing about whether the model is on unfamiliar ground, such as a regulator unlike any it was trained on. That kind of uncertainty has to be measured separately.

Here is the loss as code. `mu` is the predicted usage after knockdown, and `a` and `b` are the two parameters of the spread, set so that its centre is `mu` and its tightness is `phi`.

```python
import torch
from torch import Tensor


def betabinom_nll(
    k: Tensor,            # [N] knockdown reads using the site
    n: Tensor,            # [N] knockdown reads that voted at the site
    logit_u0: Tensor,     # [N] log-odds of the independent control baseline
    delta: Tensor,        # [N] model output: shift in log-odds
    log_phi: Tensor,      # [N] model output: log of the tightness phi
    mask: Tensor,         # [N] bool, True where the label is supported
    offset_clip: float = 8.0,
) -> Tensor:
    """Beta-binomial negative log-likelihood of the knockdown counts.

    Returns the mean over supported positions. The binomial coefficient is
    left out: it does not depend on the model's outputs.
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

A quick check of what it rewards. For the cassette acceptor, with baseline 0.70, 60 of 200 knockdown reads using it and `φ = 50`, a prediction of "no change" (`δ = 0`) costs 136.3. The right shift (`δ = −1.69`) costs 123.0.

## 2.8 Unknown is not zero: which positions enter the loss

Part 1 separated two kinds of position that both show no reads using them:

- **A real zero.** Many molecules passed the position and none spliced there: `k = 0`, `n = 240`.
- **Unknown.** No molecule showed what it did there: `n = 0`.

The loss includes a position only when it is supported, meaning it has enough votes in both the control and the knockdown sample. That is the `mask` in the code above. Everything else is left out of the loss entirely.

This is a modelling decision, not housekeeping. A window has thousands of positions and most have no reads at all. If they were treated as "usage 0, no change", they would outnumber the supported positions by a wide margin, the model would learn to predict no change everywhere, and its loss would look good while it did so.

How many votes count as "enough" is a setting chosen at training time, which is why part 1 stores the counts and applies no threshold. The working values are 10 votes to train on and 20 to report results on.

## 2.9 The four outputs together

Each output reads the same per-position vector.

| Output | What it is | Why it is there |
|---|---|---|
| **Usage shift `δ`** | two numbers per position: one for the position as a donor, one as an acceptor | the target. Two, because a donor's rivals and an acceptor's rivals are different sets |
| **Spread `φ`** | one number per position | how much samples vary at this site. It lets the loss weigh sites by how reproducible they are (2.7) |
| **Site or not** | donor, acceptor or neither, as in M2-S | an extra task with plentiful labels that keeps the trunk good at recognising sites. It is a training aid, not a gate: the shift is predicted at every position whatever this output says, because a site that appears only after the knockdown looks like "neither" in control cells |
| **Pair scores** | a score for a donor and acceptor taken together | partner choice can change while site usage does not (part 1, section 1.9), so the pairing needs its own output |

The first three are computed at every position in one pass, with no candidate list. That is what lets the model scan a genome for where splicing changes. The fourth is computed only for pairs worth scoring, and is described next.

## 2.10 The junction output: who joins whom

Part 1 ended with an example in which every site kept its usage while the pairing of donors and acceptors changed completely. Site outputs cannot see that. The junction output can.

Within one gene and sample, the junction reads form a table with a row for each donor and a column for each acceptor. Most cells are empty. The table can be read in two directions.

![The junction read table of the cassette exon, divided by row totals and by column totals](figures/junction-matrix.svg)

- Dividing each **row** by its total answers "where does this donor go?" This is `p(a | d)` from part 1.
- Dividing each **column** by its total answers "where does this acceptor come from?" This is `p(d | a)`.

Both directions are needed. Two acceptors competing for one donor show up in a row. Two donors competing for one acceptor show up in a column. A model that predicts only rows cannot describe the second case.

**Scoring a pair.** For a donor at position `d` and an acceptor at position `a`, the score adds three things:

```
score(d, a)  =  match between the two position vectors
             +  a term for the length of the intron between them
             +  a term for facts about the pair
```

- **The match** compares the donor's vector with the acceptor's vector after passing each through a small projection. It is high when the two look like they belong together.
- **The length term** lets the model learn which intron lengths are common, from the data, instead of assuming that shorter is always better.
- **The pair facts** include whether the junction is in the annotation, what the stretch between the two sites looks like, and the standard predictor's scores at both ends.

The same regulator adjustment as in 2.5 is applied here, so a regulator can change the pairing as well as the strength of individual sites.

**Turning scores into shares.** For one donor, the scores of its candidate acceptors are turned into shares that add to 1 by the **softmax**: exponentiate each score, then divide by the sum. The knockdown enters as a shift added to a score before that step:

```
share of donor d going to acceptor a, after knockdown  =  softmax over a of [ score(d, a) + δ(d, a) ]
```

For D1 in the cassette exon, the control shares are 0.70 to A2 and 0.30 to A3. Adding a shift of −1.69 to the A2 score turns them into 0.30 and 0.70. That is the same shift as in 2.3, and for good reason: with only two candidates, the softmax is the sigmoid. The junction output is the site output's formula with more than two options.

Two properties make this the right form:

- **Shares always add to 1.** When a new acceptor gains, the others lose by the same total. The model does not have to learn that.
- **A pure change of partners has somewhere to go.** In the last example of part 1, the pair shifts are large and the site shifts are all zero.

**Which pairs are scored.** During training: the junctions observed in that sample, plus annotated ones, since those are the only pairs with labels. When the model is used: sites that the "site or not" output flags, and positions whose predicted usage after the knockdown is not negligible, paired within a sensible intron length, plus annotated junctions. The second group matters because a newly appearing site may not be flagged as a site at all. Training and use therefore see different candidate sets, which can make results look better than they are. The size of that effect will be measured by scoring annotated pairs that were not observed.

**The loss.** For one donor, the counts on its junctions are compared with the predicted shares. The distribution for counts over several options is the multinomial, and it has the same weakness as the binomial in 2.7. Its counterpart with extra spread is the **Dirichlet-multinomial**:

```
loss(d)  =  −ln [  Γ(φ) Γ(n + 1) / Γ(n + φ)   ×   product over a of   Γ(k_a + φ π_a) / ( Γ(φ π_a) Γ(k_a + 1) )  ]
```

Here `n` is the number of reads leaving donor `d`, `k_a` is the number that land on acceptor `a`, `π_a` (pi) is the predicted share for `a`, `φ` is the tightness as before, and `Γ` (gamma) is the function that extends factorials to non-whole numbers. With exactly two acceptors this formula is the beta-binomial of 2.7, term for term, so the site loss and the junction loss are one family and share their code.

The same loss is applied to columns, and the two are added. Rows and columns are two views of one table and will not agree perfectly. If the disagreement turns out to matter, the scores can be rescaled a few times, alternately by row and by column, until both views are consistent.

**Keeping the two outputs consistent.** The junction output implies a usage for each site, and that should match the site output. One caution from part 1 applies. Shares alone are not enough to compute a site's usage: pooling a site's partners needs how many reads each junction carries, and the one-vote rule. So the comparison is made from predicted read intensities per junction, not from shares.

**What the junction output gives, and what it does not.** It gives pairing: which donor joins which acceptor, and how that shifts. It does not give whole transcripts. Two junctions seen in different short reads need not come from the same molecule, so assembling full isoforms and their proportions remains a separate problem, and realistically one that needs long reads ([virtual transcripts and junction pairing](../../../../../docs/meta_layer/methods/03_virtual_transcripts_and_junction_pairing.md)).

## 2.11 Build order: each step has a test it can fail

The junction counts already exist for every knockdown and control sample, so nothing below waits for new data. Each step adds one thing and names the test that decides whether to go on.

| Step | What is added | The test |
|---|---|---|
| **Labels** | site usage, junction shares and spliced-over depth, with counts, per sample (part 1) | Done on the validation sample: all checks in part 1, section 1.10 pass. The run over every sample is next |
| **Noise floor** | the same labels computed between pairs of control samples, at matched read depth, where nothing was knocked down | any "change" found there is noise. The floor must come with a spread across many control pairs, not rest on one pair per batch |
| **No regulator** | the M2-S trunk with the shift and spread outputs and the beta-binomial loss. The model is not told which regulator was removed | beat "no change anywhere" on chromosomes held out of training. If it cannot, the labels or the baseline split are wrong |
| **With the regulator** | the binding track and the trunk adjustment of 2.5 | beat the previous step on **regulators held out of training**. This is the only test that separates "the model uses the regulator" from "the model learned which sites are generally unstable". Also compare with simpler ways of feeding the regulator in, such as appending its description to the inputs |
| **Junctions** | the pair scorer with row and column losses | reproduce the direction of known alternative donor and acceptor events, and recover matching inner pairs on cassette exons |

Beyond these go or no-go tests, results will be reported on three measures, all computed on proteins and chromosomes held out of training, with knockdowns that share a control kept on the same side of the split:

- **Finding changes.** Rank every position in the test genes by predicted change. How many of the largest real changes are among the top-ranked positions?
- **Finding new sites.** Of the sites that were silent in control and in use after the knockdown, how many does the model rank highly?
- **Agreement with known events.** Where a published table reports an alternative donor or acceptor event, does the model give the same direction of change?

## 2.12 Open questions

1. **Reads without a gap.** Intron retention needs reads that run across a site unspliced, and the junction counter does not keep them. The first labels ship without them, so retention is out of scope and positions inside exons carry no label. A second pass over the alignments comes before training, and two things must be settled with it. Such a read observes the "passed through" outcome of part 1 directly, so it must replace the rival-site inference there, not be added to it, or those molecules vote twice. And some of these reads come from RNA that has not finished splicing, which is not a decision against the site.
2. **How wide the trunk should be.** Thirty-two numbers per position were chosen for a model with no regulator input. Adjusting 32 channels may be too narrow a route for a few hundred regulators.
3. **How finely `φ` is predicted.** One value per position is the most flexible and the easiest for the model to abuse. One value per regulator, or per regulator and read-depth band, may be the better middle.
4. **A cell type with no control measurement.** The model needs control usage as an input (2.4). Predicting that baseline from sequence alone would open the model to new cell types, and is not part of this design.
5. **Whether the baseline should also inform the trunk.** As designed, control usage enters only at the last step, where the shift is added to it. A site's starting usage may itself say something about how it will respond, in which case it should also be an input.
6. **Which kind of new case the model handles.** New genes, regulators it has not seen, and new cellular contexts are three different tests. Each will be reported separately, and success on one is not evidence for another.
7. **Other interventions.** Drugs and stress conditions fit the general question of 2.1. What that would take is in [supplement 2a](02a_general_conditioning.md).
8. **Indirect effects.** Losing one protein disturbs others, so many sites move without the knocked-down protein binding anywhere near them. A description built from where the protein binds cannot explain those. How much of the response is direct is not known, and it sets a ceiling on what the binding track can add ([supplement 1a, section 1a.8](01a_knockdown_data.md)).

## Summary

- The model predicts, for every position and role, a **shift in log-odds** that is added to the measured control usage. A shift cannot produce an impossible usage, and the same shift means the same thing wherever a site starts.
- The **baseline** is nudged off 0 and 1 so that silent sites can wake up, and it comes from control reads that are never reused to judge the change.
- The **regulator** enters twice: as a binding track along the window, and as a scale and shift on the trunk computed from a description that exists for any protein.
- The **loss** works on read counts with a beta-binomial, so sites with more reads count more, up to a ceiling set by how much samples vary.
- Positions with too few votes are **left out**, not treated as "no change".
- A **junction output** covers what site usage cannot: which donor joins which acceptor.
