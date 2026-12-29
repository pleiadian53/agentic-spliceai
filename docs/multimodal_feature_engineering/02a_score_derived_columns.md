# 2a. Reading the score-derived columns

The `base_scores` modality adds 43 columns with names such as `acceptor_is_local_peak`, `acceptor_signal_strength` and `type_signal_difference`. This page says what each one measures, using one small example that can be checked by hand.

**Before this page:** [the nine modalities](02_the_nine_modalities.md).

## What kind of feature this is

The base model gives three probabilities at every position: donor, acceptor and neither. A model that reads a table sees one row at a time. It cannot look at the row's neighbours, so it cannot tell a score that towers over its surroundings from one that sits in a crowd of similar scores. These columns write that local picture into the row.

Three terms describe them, and all three are in use:

| Term | What it says about these columns |
|---|---|
| **Feature engineering** | They are computed from existing numbers by rules a person chose (a difference, a ratio, a comparison). This is the general name for the practice. |
| **Meta-features** | Their raw material is another model's predictions. In stacking, where one model learns from the outputs of another, such inputs are called meta-features. |
| **Local descriptors of a score profile** | They describe the shape of the score curve in a small window around one position. The same idea is used to describe peaks in any signal. |

They are not feature *extraction*. That term usually means a representation produced by a general method without hand-chosen rules, such as principal components or the internal vectors of a neural network. The [optional tenth modality](02_the_nine_modalities.md#fm-embeddings) is an example of extraction.

On these pages the columns are called **score-derived**, to set them apart from the columns derived from the DNA letters. Both kinds describe a position by its surroundings, which is why they are also called context-derived.

The 43 columns look at a position in three ways:

| View | What it looks at | Columns |
|---|---|---|
| [At the position](#at-the-position) | the three probabilities of this one position | 3 + 7 |
| [Around the position](#around-the-position) | this position's score next to its four neighbours | 4 + 3 + 11 + 11 |
| [Between the two site types](#between-the-types) | the donor reading against the acceptor reading | 4 |

## A five-position example

Take one position and the two positions on each side of it. The numbers below are made up, and much less extreme than real ones, so that the arithmetic can be followed.

| | −2 | −1 | here | +1 | +2 |
|---|---|---|---|---|---|
| Acceptor score | 0.05 | 0.10 | **0.80** | 0.20 | 0.05 |
| Donor score | 0.01 | 0.01 | **0.02** | 0.01 | 0.01 |
| Neither | 0.94 | 0.89 | **0.18** | 0.79 | 0.94 |
| Splice score (the higher of donor and acceptor) | 0.05 | 0.10 | 0.80 | 0.20 | 0.05 |

The position in the middle looks like an acceptor. The last row matters for everything that follows: **a neighbour is represented by one number, the higher of its donor and acceptor scores.** The four neighbour columns hold exactly these numbers:

| `context_score_m2` | `context_score_m1` | `context_score_p1` | `context_score_p2` |
|---|---|---|---|
| 0.05 | 0.10 | 0.20 | 0.05 |

`m` stands for minus and `p` for plus: one or two positions lower or higher in genomic coordinate.

## View 1: at the position { #at-the-position }

The first view ignores the neighbours. It asks how the position's own probability is shared among the three classes.

![Four positions, each drawn as a bar divided among donor, acceptor and neither, with two numbers beside it. A strong donor: nearly all donor, entropy 0.01, log-odds plus 6.6. A weak look-alike: nearly all neither, entropy 0.21, log-odds minus 2.9. The five-position example: mostly acceptor, entropy 0.57, log-odds plus 1.5. A three-way tie: entropy 1.10, log-odds plus 0.7.](../images/score-features-three-probabilities.svg)

***Figure 1.** How the probability is shared at four positions. The first two are real positions in the gene TARDBP, the last two are made up. Entropy is low when one class takes nearly everything and highest when the three classes tie.*

Two of the columns need a word of explanation.

**Entropy** measures uncertainty. It is 0 when all the probability is on one class, and reaches its maximum, about 1.10, when the three classes are equally likely. A confident call, for or against a splice site, has low entropy.

**Log-odds** turn a ratio of probabilities into a number that is 0 when the two sides are even, positive when the first side is more likely, and negative when the second is. Each step of 2.3 means ten times more likely.

| Column | In words | Example |
|---|---|---|
| `donor_score`, `acceptor_score`, `neither_score` | the three probabilities | 0.02, 0.80, 0.18 |
| `splice_probability` | donor plus acceptor: the chance of a site of either type | 0.82 |
| `relative_donor_probability` | donor's share of that chance | 0.02 |
| `donor_acceptor_diff` | donor minus acceptor, divided by the larger of the two | −0.975 |
| `splice_neither_diff` | the stronger site score minus neither, divided by the largest of the three | 0.775 |
| `donor_acceptor_logodds` | log of donor over acceptor | −3.69 |
| `splice_neither_logodds` | log of (donor plus acceptor) over neither | 1.52 |
| `probability_entropy` | uncertainty across the three classes | 0.57 |

Read together, they say: a splice site is likely here (0.82, log-odds above zero), it is an acceptor and not a donor (large negative donor-against-acceptor numbers), and the model is fairly but not completely sure (entropy 0.57, about half the maximum).

## View 2: around the position { #around-the-position }

The second view compares the position with its four neighbours. Each site type gets its own set of columns, with the prefix `donor_` or `acceptor_`. The example follows the acceptor set.

![Five bars for the acceptor scores 0.05, 0.10, 0.80, 0.20 and 0.05. A dashed line marks the neighbours' average at 0.10, and an arrow from that line to the top of the middle bar is labelled signal strength, 0.70. A bracket over the middle bar says it is higher than both next-door positions, so local peak equals 1. A list on the right gives five other readings: peak height ratio 8, context diff ratio 4, surge ratio 2.67, second derivative 1.30, weighted context 0.39.](../images/score-features-peak-shape.svg)

***Figure 2.** The peak-shape columns, drawn on the five scores of the example. The grey bars are the neighbours, the red bar is the acceptor score at the position itself.*

**`acceptor_is_local_peak`** is a yes-or-no question: is the acceptor score here higher than at both next-door positions? In the figure, 0.80 is higher than 0.10 and 0.20, so the answer is 1. (The score must also be above 0.001, so that noise near zero does not count as a peak.)

**`acceptor_signal_strength`** is how far the score stands above its surroundings: the score minus the average of the four neighbours, 0.80 − 0.10 = 0.70. It is the red arrow in the figure. A value near the score itself means the position stands alone. A value near zero means it blends in. A negative value means the neighbours score higher than the position does.

The remaining columns read the same five numbers in other ways:

| Column | In words | Example |
|---|---|---|
| `context_neighbor_mean` | average of the four neighbours | 0.10 |
| `context_max` | the highest neighbour | 0.20 |
| `context_asymmetry` | the two neighbours before, minus the two after | 0.15 − 0.25 = −0.10 |
| `acceptor_diff_m1`, `_p1`, `_m2`, `_p2` | score minus each neighbour in turn | 0.70, 0.60, 0.75, 0.75 |
| `acceptor_peak_height_ratio` | score divided by the neighbours' average | 8 |
| `acceptor_context_diff_ratio` | score divided by the highest neighbour | 4 |
| `acceptor_surge_ratio` | score divided by the sum of the two next-door scores | 2.67 |
| `acceptor_second_derivative` | twice the score, minus the two next-door scores | 1.30 |
| `acceptor_weighted_context` | a smoothed score: 0.4 × here + 0.2 × each next-door + 0.1 × each outer | 0.39 |

Three ideas cover all of them:

- **Differences and ratios answer the same question on two scales.** `signal_strength` is a difference and stays between −1 and 1. `peak_height_ratio` is the matching ratio: it does not depend on how large the scores are, but it grows without limit when the neighbours are close to zero.
- **The second derivative measures curvature.** It is positive where the score rises to a point and falls again, negative in a dip, and zero on a steady slope.
- **The first three rows describe the neighbourhood alone.** They are the same whichever site type is being asked about, so they have no prefix.

## View 3: donor against acceptor { #between-the-types }

The donor columns are computed by the same recipe, with the donor score in the middle. The neighbours stay as they were, because each neighbour is represented by the higher of its two scores.

![Two panels with the same four grey neighbour bars and a dashed line at their average, 0.10. Left: the acceptor score at the position, 0.80, stands 0.70 above the line. Right: the donor score at the same position, 0.02, lies 0.08 below it. Underneath: type signal difference equals donor signal strength minus acceptor signal strength, minus 0.08 minus 0.70, which is minus 0.78, acceptor-like.](../images/score-features-donor-vs-acceptor.svg)

***Figure 3.** The same position asked two questions. As an acceptor it stands far above its neighbours. As a donor it lies below them.*

So at this position `donor_signal_strength` is 0.02 − 0.10 = −0.08, and `donor_is_local_peak` is 0. The third view puts the two readings side by side:

| Column | In words | Example |
|---|---|---|
| `type_signal_difference` | donor signal strength minus acceptor signal strength | −0.08 − 0.70 = −0.78 |
| `score_difference_ratio` | donor minus acceptor, divided by their sum | −0.95 |
| `donor_acceptor_peak_ratio` | donor peak height ratio divided by the acceptor's | 0.2 ÷ 8 = 0.025 |
| `signal_strength_ratio` | donor signal strength divided by the acceptor's | −0.08 ÷ 0.70 = −0.11 |

**`type_signal_difference`** answers "which kind of site does this look like?" A negative value says acceptor, a positive value says donor, and a value near zero says neither reading stands out more than the other. Because both signal strengths subtract the same neighbours' average, that average cancels, and the column works out to the donor score minus the acceptor score: 0.02 − 0.80 = −0.78.

## The same columns at a real site

Real scores are far more extreme than the example. The table sets the example beside a reference acceptor of TARDBP, at chr1:11,013,716.

| Column | Example | Real acceptor |
|---|---|---|
| `acceptor_score` | 0.80 | 0.983 |
| `context_max` (highest neighbour) | 0.20 | 0.0000001 |
| `acceptor_is_local_peak` | 1 | 1 |
| `acceptor_signal_strength` | 0.70 | 0.983 |
| `acceptor_second_derivative` | 1.30 | 1.97 |
| `acceptor_peak_height_ratio` | 8 | 26.6 million |
| `acceptor_surge_ratio` | 2.67 | 7.0 million |
| `type_signal_difference` | −0.78 | −0.983 |
| `probability_entropy` | 0.57 | 0.087 |

Two things follow.

- **The base model writes its score on single letters.** The neighbours of a real site score almost nothing, so the differences come out nearly equal to the score itself and the ratios become enormous.
- **Large ratios are harmless for some models and not for others.** A tree-based model such as XGBoost only asks whether a column is above or below a threshold, so the size of a ratio does not matter to it. A model that multiplies its inputs by weights would need these columns on a log scale first.

Some columns also repeat information, as `type_signal_difference` does. A tree-based model simply uses the ones that separate the classes best.

## Where the neighbours come from

A neighbour is the adjacent nucleotide of the same gene. Because of that, these columns are computed on every position of a gene, before positions are sampled, and only the chosen rows are kept ([page 3](03_building_feature_tables.md)). Beyond either end of a gene there is no score, and the neighbour counts as 0.

The modality refuses a table with gaps, since it could not describe adjacent nucleotides from one. The example of this page, run through the code:

```python
import polars as pl
from agentic_spliceai.splice_engine.features.modalities.base_scores import (
    BaseScoreConfig, BaseScoreModality,
)

table = pl.DataFrame({
    "gene_id": ["g"] * 5,
    "position": [101, 102, 103, 104, 105],
    "donor_prob": [0.01, 0.01, 0.02, 0.01, 0.01],
    "acceptor_prob": [0.05, 0.10, 0.80, 0.20, 0.05],
    "neither_prob": [0.94, 0.89, 0.18, 0.79, 0.94],
})
out = BaseScoreModality().transform(table)
print(out.filter(pl.col("position") == 103).select(
    "acceptor_is_local_peak", "acceptor_signal_strength", "type_signal_difference",
))
```

```text
┌────────────────────────┬──────────────────────────┬────────────────────────┐
│ acceptor_is_local_peak ┆ acceptor_signal_strength ┆ type_signal_difference │
╞════════════════════════╪══════════════════════════╪════════════════════════╡
│ 1                      ┆ 0.7                      ┆ -0.78                  │
└────────────────────────┴──────────────────────────┴────────────────────────┘
```

With one position removed, the same call stops:

```python
gappy = table.filter(pl.col("position") != 102)
BaseScoreModality().transform(gappy)
# ValueError: base_scores needs every position of each gene, but 1 of 4 rows
# do not follow the previous position of their gene. ...

# To accept such a table, a neighbour that is absent from it is scored 0:
BaseScoreModality(BaseScoreConfig(require_contiguous=False)).transform(gappy)
```

## The sequence-derived columns

The columns derived from the DNA letters are fewer, and belong to the `genomic` modality:

| Column | In words |
|---|---|
| `gc_content` | the share of G and C among the 100 letters centred on the position |
| `relative_gene_position` | where the position lies along the gene, from 0 at the start of transcription to 1 at its end |
| `distance_to_gene_start`, `distance_to_gene_end` | distances in letters to the two ends of the gene, in genomic coordinates |

Counts of short words, motif scores and similar hand-built summaries of the letters are not computed. The sequence models read the letters directly.

**Next: [Building feature tables](03_building_feature_tables.md)**
