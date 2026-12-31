# Predicting where splicing changes, part 1: how much is a splice site used?

Splicing is not fixed. When something disturbs a cell, some splice sites are used more, some are used less, and a few appear that were silent before. The disturbance can come from a genetic variant, a drug, a stress on the cell, or the loss of a splicing regulator.

**M4** is the family of models meant to predict these changes: one member for each kind of cause, and one design shared by all of them. This series follows the first member, **M4K-S**, where the K stands for knockdown, the experimental removal of a regulator, and the S for a model that reads sequence position by position. M4K-S is meant to predict, for any position in a stretch of RNA and any regulator that has been knocked down, how much the use of that position as a splice site changes.

Knockdowns come first because that is where splicing has been measured at scale in both states, with the regulator and without it. The M4 family is designed so that any factor that changes splicing can be handled in the same way. How the design extends beyond knockdowns is the subject of [supplement 2a](02a_general_conditioning.md).

Before a model can learn that, two questions need exact answers.

1. **What number do we attach to a splice site?** "How much a site is used" sounds obvious and is not. This page builds the definition, called the label, from one small example. It is implemented and checked.
2. **What model predicts that number?** [Part 2](02_model_architecture.md) describes the model. It is a design that has not been built yet.

To follow this page you need only two ideas: a gene is copied into RNA, and pieces called introns are then cut out of that RNA. Everything else is introduced where it is first used. Where the read counts come from, and the checks made before trusting them, are in [supplement 1a](01a_knockdown_data.md).

*Part 1 of 2. Next: [part 2, the model](02_model_architecture.md). Supplement: [1a, the knockdown data behind the labels](01a_knockdown_data.md).*

---

## 1.1 Terminology: splice sites, junctions and reads

A freshly copied RNA molecule alternates between two kinds of stretch. **Exons** are kept. **Introns** are cut out, and the exons on either side are joined. Each cut has two ends, and each end has a name:

- A **donor** is the position where an intron starts.
- An **acceptor** is the position where an intron ends.
- A **junction** is one donor joined to one acceptor, with everything between them removed.

A sequencing experiment breaks the RNA from many cells into short pieces and reads off each piece. One such piece is a **read**, roughly a hundred letters long. Most reads lie inside a single exon. A read that happens to lie across a join is more useful: when it is laid back on the genome, its first part matches one exon, the rest matches another, and the removed intron shows up as a gap in the middle. Such a **junction read** is direct proof that one molecule joined exactly that donor to exactly that acceptor.

Counting junction reads gives one number per junction. Those counts are all the raw material this page uses.

The **usage** of a site is the fraction of RNA molecules that splice there: 1.00 if every molecule does, 0.05 if one in twenty does. A fraction needs a denominator, so the real question is: *out of which molecules?* The rest of this page is about getting that denominator right.

## 1.2 One example to carry through: a cassette exon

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

## 1.3 A tempting rule, and where it breaks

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

## 1.4 The rule: ask what each molecule did at the site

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
- **No event type is needed.** The rule never asks what kind of splicing pattern the region forms. It needs the junctions observed around the site, and one geometric fact computed from them that 1.5 introduces. Which pattern the region forms is read off the usage afterwards, in 1.8, not supplied beforehand.

## 1.5 The outcome a junction read cannot show: passing through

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

## 1.6 Keeping it to one vote: mutually exclusive exons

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

## 1.7 What the rule cannot tell you

The rule is exact on the examples above. On real data it rests on four limits, and each one is better stated than hidden.

- **It sees only the junctions observed in this sample.** A path that exists but produced no reads is invisible, so "nothing votes against this site" really means "nothing we observed". This is why the label keeps the counts `k` and `n` and not only their ratio. Three votes out of four and 1,500 out of 2,000 are both 0.75, and they are not the same evidence.
- **A transcript that starts after the site looks like a pass-through.** If some molecules begin at a later start point, their first donor can be a rival of an earlier site, and its reads are counted against that site even though those molecules never contained it. Junction reads alone cannot tell the two cases apart.
- **Intron retention is not labelled yet.** A retained intron produces no junction at all. Seeing it needs reads that run across a site with no gap, which the junction counter does not keep. A second pass over the alignments will add them. That same pass can observe "passed through" directly, which would let it take the place of the inference in 1.5 and 1.6.
- **Votes are reads, and reads stand in for molecules.** The two agree when every molecule is equally likely to yield a read at each of its junctions. Coverage is never that even, so usage is an estimate with noise, which is one more reason the counts travel with it.

## 1.8 How common splicing patterns look in the usage track

With the rule in hand, each familiar splicing pattern leaves a recognisable mark on per-site usage. The numbers below come from running small hand-built examples through the label builder.

**The order matters, and it is the opposite of the usual one.** A natural assumption is that you must know which pattern a site sits in before you can compute its usage, since D1 in a cassette exon surely behaves differently from the first donor of a two-donor exon. Usage is computed without any such label, and the patterns below are what you read off the result.

What differs between those two cases is not the formula but which junctions are nearby, and therefore which reads land in `n`:

| Site | Its shortest observed intron | Rivals inside it | Usage |
|---|---|---|---:|
| D1 in the cassette exon of 1.2 | D1 to A2 | none: D2 lies beyond A2, so J2 stays silent | 1.00 |
| D1a in the two-donor exon of 1.5 | D1a to A2 | D1b, whose 50 reads become votes against | 0.75 |

This is also why the labels do not start from an event table. The usual approach enumerates cassette, alternative donor, alternative acceptor, mutually exclusive and retained-intron events from an annotation, then applies a formula per type. That is five formulas, and five places for the denominator trap of 1.3 to hide. More decisively for M4: a cryptic exon appears in no annotation, so there is no event to enumerate and no type to assign. The pattern the model is being built to find is exactly the one such a pipeline cannot score.

| Pattern | What per-site usage looks like | Example |
|---|---|---|
| Cassette exon | the two outer sites at 1; the two inner sites equal to each other | 1.00, 0.70, 0.70, 1.00 |
| Two donors for one exon (alternative 5′ site) | two nearby donors that add to 1; the shared acceptor at 1 | 0.75 + 0.25, and 1.00 |
| Two acceptors for one exon (alternative 3′ site) | the mirror image | 0.75 + 0.25, and 1.00 |
| Mutually exclusive exons | both ends of one exon equal; the two exons add to 1 | 0.60, 0.60 and 0.40, 0.40 |
| New exon inside an intron (cryptic exon) | two new sites with matching low usage; the outer sites stay at 1 | 0.05, 0.05 |
| Intron retention | no new sites; both ends of one intron drop together | not labelled yet (see 1.7) |

The cryptic exon is the pattern M4 cares about most, because it is the one that appears when a regulator is lost.

## 1.9 Site usage versus partner choice: why the label has two tables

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

Every row total and every column total is the same before and after, so all four sites have usage 0.50 in both conditions and the per-site track does not move. What changed is the pairing: D1 used to join either acceptor, and now joins only A1. Only the junction table sees it.

This is not a matter of precision. Fix the row totals at 100 and 100 and the column totals at 100 and 100, and every matrix of this form satisfies them:

```
[   x      100 − x ]
[ 100 − x    x     ]      any x from 0 to 100
```

The margins fix everything except one number, and that one is what moved. For `R` donors and `C` acceptors the margins leave `(R − 1)(C − 1)` degrees of freedom unobserved. So in this arrangement a per-site track is not a blurry view of the pairing. It has no view of it at all.

Note what the junction table does and does not show. It shows which donor pairs with which acceptor. It does not show which junctions sit together on one molecule, which short reads cannot reveal.

So the label has two tables, and [the model](02_model_architecture.md) has an output for each:

| Table | One row per | Answers |
|---|---|---|
| Site usage | splice site | where does usage change, and by how much? |
| Junction share | donor and acceptor pair | which connections were redistributed? |

## 1.10 What the label builder writes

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

```bash
# every sample, in parallel (a few minutes on a multi-core machine)
python examples/data_preparation/m4/08_build_position_labels.py --samples all --workers 16
```

The labels are built for all 516 knockdown and control samples: about 174 million site rows in total, some 337,000 per sample. Across the whole set, no site has more votes for than votes in total, no site appears twice, and the reads in every sample's tables add up to the junction reads that went in.

## Summary

- Usage of a site is `k / n`: molecules that spliced there, out of molecules that showed what they did there.
- A molecule votes **for** by splicing at the site, and **against** by cutting it out or passing through it. Anything else is silent.
- "Passed through" cannot be seen in a junction read, so it is inferred from rival sites, with reads matched so that no molecule votes twice.
- A site that every observed path uses comes out at 1.00, whatever its partners do.
- Partner choice is a separate quantity, the junction share, and it can change while site usage does not.

**Next:** [part 2, the model](02_model_architecture.md): what is predicted from these labels, and how.
