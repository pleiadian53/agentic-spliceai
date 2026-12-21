#!/usr/bin/env python
"""Build per-position splice-site usage labels from knockdown junction counts (position-level M4).

The event-level M4 corpus answers "by how much did a pre-defined event change". A position-level
M4 has to answer "which sites changed, and where", so it needs a usage number at every splice
site, including sites that no event table lists. This script turns the per-BAM junction counts
from ``05_extract_kd_junctions.py`` into those numbers, one sample at a time.

Usage is a fraction, so the whole question is what goes in the denominator. Pooling every read
that touches a site's partners is wrong: it scores a constitutive donor flanking a cassette exon
at roughly 0.6 rather than 1.0, because the skipping reads at the partner get counted against a
site they never competed with. The rule used here is transcript compatibility. A read counts
against site ``s`` only when no single molecule could carry both that read and a use of ``s``:

1. the read is spliced over ``s`` (``s`` lies strictly inside the read's intron, so that molecule
   removed it), or
2. the read uses a same-side site that cannot co-occur with ``s``, meaning every junction observed
   out of ``s`` reaches past that site.

The two cases are disjoint: the first puts ``s`` downstream of the read's own site, the second
upstream, so a read is never counted twice. For donors, case 2 reduces to "the competing donors
that sit inside ``s``'s shortest observed intron"; for acceptors it mirrors.

Counts are the output, not ratios. ``k`` is the reads using the site, ``n`` is ``k`` plus the
incompatible reads, and the ``usage`` column is for inspection only: the loss consumes ``k`` and
``n`` so that a site seen on 2,000 reads outweighs one seen on 12.

Three tables per sample (``--out-dir``):

* ``site_usage_<experiment>_<file>.parquet`` -- one row per observed site, with ``k``, ``n``.
* ``junction_usage_<experiment>_<file>.parquet`` -- one row per junction, with its share of the
  donor's reads and of the acceptor's reads. The junction head will consume this; nothing does yet.
* ``spanning_depth_<experiment>_<file>.parquet`` -- a step function of spliced-over read depth.
  A position with no reads of its own is not in the site table, and treating every such position
  as unknown would leave only sites that something happened at, which is selection on the outcome.
  This table supplies their denominator instead: a position inside an intron that 240 reads splice
  across has ``k = 0`` and ``n = 240``, an honest zero, while a position no read spans has
  ``n = 0`` and stays unknown.

No threshold is applied. Which positions are dense enough to train or report on is a training-time
choice, so it stays out of the data.

Validate on one sample (seconds on a laptop), all 516 on a pod:

    python examples/data_preparation/m4/08_build_position_labels.py \\
        --samples ENCSR003EKR_ENCFF383BBD --validate

    python examples/data_preparation/m4/08_build_position_labels.py --samples all --workers 12
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[3]
JUNCTION_DIR = REPO / "data/mane/GRCh38/m4_junctions"
OUT_DIR = REPO / "data/mane/GRCh38/m4_labels/position"
SPLICE_SITES = REPO / "data/mane/GRCh38/splice_sites_enhanced.tsv"
GENE_FEATURES = REPO / "data/mane/GRCh38/gene_features.tsv"

SITE_SCHEMA = {
    "chrom": pl.String, "strand": pl.String, "position": pl.Int64, "splice_type": pl.String,
    "k": pl.Int64, "n": pl.Int64, "usage": pl.Float64, "n_partners": pl.Int32,
    "motif": pl.String, "gene_id": pl.String,
}


# ── Loading ──────────────────────────────────────────────────────────────


def load_sample_junctions(jdir: Path, experiment: str, file: str) -> pl.DataFrame:
    """One BAM's junctions: chrom, strand, intron bounds, donor, acceptor, motif, reads.

    Non-canonical strand (``?``, an intron motif matching neither orientation) is dropped: a site
    needs a transcription direction before upstream and downstream mean anything.
    """
    path = jdir / f"{experiment}_{file}.parquet"
    return (
        pl.read_parquet(path)
        .filter(pl.col("strand").is_in(["+", "-"]))
        .with_columns(
            # Transcription-order coordinate, so "upstream" is "smaller" on both strands.
            t_donor=pl.when(pl.col("strand") == "+").then("donor").otherwise(-pl.col("donor")),
            t_acceptor=pl.when(pl.col("strand") == "+")
            .then("acceptor")
            .otherwise(-pl.col("acceptor")),
        )
    )


# ── Site index and co-occurrence ─────────────────────────────────────────


def build_site_index(junctions: pl.DataFrame) -> pl.DataFrame:
    """One row per observed site: position, type, reads using it, partner count, nearest partner.

    ``reach`` is the transcription coordinate of the site's nearest observed partner: the end of
    its shortest intron. It is what the co-occurrence test needs, since a same-side site closer
    than ``reach`` can never share a molecule with this one.
    """
    donors = junctions.group_by(["chrom", "strand", "donor"]).agg(
        k=pl.col("reads").sum(),
        n_partners=pl.col("acceptor").n_unique().cast(pl.Int32),
        reach=pl.col("t_acceptor").min(),
        motif=pl.col("motif").sort_by("reads", descending=True).first(),
        t_pos=pl.col("t_donor").first(),
    ).rename({"donor": "position"}).with_columns(splice_type=pl.lit("donor"))
    acceptors = junctions.group_by(["chrom", "strand", "acceptor"]).agg(
        k=pl.col("reads").sum(),
        n_partners=pl.col("donor").n_unique().cast(pl.Int32),
        reach=pl.col("t_donor").max(),
        motif=pl.col("motif").sort_by("reads", descending=True).first(),
        t_pos=pl.col("t_acceptor").first(),
    ).rename({"acceptor": "position"}).with_columns(splice_type=pl.lit("acceptor"))
    return pl.concat([donors, acceptors], how="vertical")


def can_cooccur(sites: pl.DataFrame, splice_type: Literal["donor", "acceptor"]) -> pl.DataFrame:
    """Which same-side site pairs could sit on one molecule, as an explicit pair list.

    For donors ``d`` before ``d'`` in transcription order, they can co-occur when some observed
    junction out of ``d`` lands at or before ``d'``: that junction supplies the intervening exon.
    Mirrored for acceptors, looking upstream. The builder does not materialise these pairs (the
    prefix sums in :func:`incompatible_reads` give the same answer without the quadratic blowup);
    this is the readable form, used by the validation mode and by tests.
    """
    side = sites.filter(pl.col("splice_type") == splice_type)
    out = []
    for (chrom, strand), grp in side.group_by(["chrom", "strand"]):
        g = grp.sort("t_pos")
        t = g["t_pos"].to_numpy()
        reach = g["reach"].to_numpy()
        for i in range(len(t)):
            if splice_type == "donor":
                j = slice(i + 1, len(t))
                partner_t, limit = t[j], reach[i]
                ok = partner_t >= limit  # a donor at or past the reach can share a molecule
            else:
                j = slice(0, i)
                partner_t, limit = t[j], reach[i]
                ok = partner_t <= limit
            for p, flag in zip(partner_t.tolist(), ok.tolist(), strict=True):
                out.append((chrom, strand, int(t[i]), int(p), bool(flag)))
    return pl.DataFrame(
        out,
        schema={"chrom": pl.String, "strand": pl.String, "t_a": pl.Int64, "t_b": pl.Int64,
                "can_cooccur": pl.Boolean},
        orient="row",
    )


# ── The compatibility rule ───────────────────────────────────────────────


def _spanned(istart: np.ndarray, iend: np.ndarray, reads: np.ndarray,
             query: np.ndarray) -> np.ndarray:
    """Reads spliced over each query position: junctions with ``istart <= q <= iend``.

    A stabbing sum, done as two cumulative sums rather than an interval join, so a long intron
    containing thousands of sites costs no more than a short one.
    """
    o = np.argsort(istart, kind="stable")
    s, cs = istart[o], np.concatenate([[0], np.cumsum(reads[o])])
    o = np.argsort(iend, kind="stable")
    e, ce = iend[o], np.concatenate([[0], np.cumsum(reads[o])])
    opened = cs[np.searchsorted(s, query, side="right")]
    closed = ce[np.searchsorted(e, query, side="left")]
    return opened - closed


def _window_sum(pos: np.ndarray, weight: np.ndarray, lo: np.ndarray,
                hi: np.ndarray) -> np.ndarray:
    """Sum of ``weight`` over positions in the open interval ``(lo, hi)``, per query."""
    o = np.argsort(pos, kind="stable")
    p, c = pos[o], np.concatenate([[0], np.cumsum(weight[o])])
    upper = c[np.searchsorted(p, hi - 1, side="right")]
    lower = c[np.searchsorted(p, lo, side="right")]
    return np.maximum(upper - lower, 0)


def incompatible_reads(junctions: pl.DataFrame, sites: pl.DataFrame) -> pl.DataFrame:
    """Reads transcript-incompatible with each site, split into the rule's two cases.

    ``spanned``: the read removed the site. ``competing``: the read used a same-side site that
    cannot co-occur with this one, which for a donor is a donor inside its shortest intron.
    """
    frames = []
    for (chrom, strand), grp in sites.group_by(["chrom", "strand"]):
        jn = junctions.filter((pl.col("chrom") == chrom) & (pl.col("strand") == strand))
        istart = jn["intron_start"].to_numpy()
        iend = jn["intron_end"].to_numpy()
        reads = jn["reads"].to_numpy()

        g = grp.sort(["splice_type", "t_pos"])
        spanned = _spanned(istart, iend, reads, g["position"].to_numpy())

        competing = np.zeros(len(g), dtype=np.int64)
        for stype in ("donor", "acceptor"):
            mask = (g["splice_type"] == stype).to_numpy()
            if not mask.any():
                continue
            t = g["t_pos"].to_numpy()[mask]
            k = g["k"].to_numpy()[mask]
            reach = g["reach"].to_numpy()[mask]
            if stype == "donor":
                # Donors strictly between this site and the end of its shortest intron.
                competing[mask] = _window_sum(t, k, t, reach)
            else:
                # Acceptors strictly between the start of its shortest intron and this site.
                competing[mask] = _window_sum(t, k, reach, t)

        frames.append(g.with_columns(
            spanned=pl.Series(spanned, dtype=pl.Int64),
            competing=pl.Series(competing, dtype=pl.Int64),
        ))
    return pl.concat(frames, how="vertical")


def site_usage_marginal(junctions: pl.DataFrame, sites: pl.DataFrame) -> pl.DataFrame:
    """Anchor-free per-site usage: ``k`` reads through the site, ``n = k + incompatible``."""
    return (
        incompatible_reads(junctions, sites)
        .with_columns(n=pl.col("k") + pl.col("spanned") + pl.col("competing"))
        .with_columns(usage=pl.when(pl.col("n") > 0)
                      .then(pl.col("k") / pl.col("n")).otherwise(None))
    )


def conditional_usage(junctions: pl.DataFrame, sites: pl.DataFrame) -> pl.DataFrame:
    """Per-junction usage from both sides: its share of the donor's reads and the acceptor's.

    This is the partner-anchored quantity. It needs no compatibility test, because two junctions
    out of one donor can never sit on one molecule, so the donor's own total is the denominator.
    """
    donors = (sites.filter(pl.col("splice_type") == "donor")
              .select(["chrom", "strand", "position", "k"])
              .rename({"position": "donor", "k": "n_row"}))
    acceptors = (sites.filter(pl.col("splice_type") == "acceptor")
                 .select(["chrom", "strand", "position", "k"])
                 .rename({"position": "acceptor", "k": "n_col"}))
    return (
        junctions
        .join(donors, on=["chrom", "strand", "donor"], how="left")
        .join(acceptors, on=["chrom", "strand", "acceptor"], how="left")
        .select(["chrom", "strand", "donor", "acceptor", "motif",
                 pl.col("reads").alias("k_row"), "n_row",
                 pl.col("reads").alias("k_col"), "n_col"])
    )


def spanning_depth(junctions: pl.DataFrame) -> pl.DataFrame:
    """Spliced-over read depth as a step function: depth holds from ``start`` to the next row.

    This is the denominator for positions with no junction of their own, so that an intronic
    position crossed by many reads becomes a supported zero rather than an unknown.
    """
    events = pl.concat([
        junctions.select("chrom", "strand", pl.col("intron_start").alias("pos"),
                         pl.col("reads").alias("d")),
        junctions.select("chrom", "strand", (pl.col("intron_end") + 1).alias("pos"),
                         (-pl.col("reads")).alias("d")),
    ])
    return (
        events.group_by(["chrom", "strand", "pos"]).agg(d=pl.col("d").sum())
        .sort(["chrom", "strand", "pos"])
        .with_columns(depth=pl.col("d").cum_sum().over(["chrom", "strand"]))
        .filter(pl.col("depth") != pl.col("depth").shift(1).over(["chrom", "strand"]).fill_null(-1))
        .select(["chrom", "strand", pl.col("pos").alias("start"), "depth"])
    )


# ── Annotation ───────────────────────────────────────────────────────────


def annotate_genes(sites: pl.DataFrame) -> pl.DataFrame:
    """Attach ``gene_id``: an exact annotated-site match first, then the gene the position falls in.

    Most observed sites are annotated, but the interesting ones are not: a cryptic site that
    switches on after a knockdown is in no annotation, and still belongs to a gene. The fallback
    keeps it attributable instead of dropping it.
    """
    ann = (
        pl.read_csv(SPLICE_SITES, separator="\t",
                    columns=["chrom", "position", "strand", "splice_type", "gene_id"])
        .with_columns(chrom=pl.col("chrom").str.replace("^chr", ""))
        .unique(["chrom", "position", "strand", "splice_type"])
        .rename({"gene_id": "gene_annotated"})
    )
    genes = (pl.read_csv(GENE_FEATURES, separator="\t",
                         columns=["gene_id", "chrom", "start", "end", "strand"])
             .with_columns(chrom=pl.col("chrom").str.replace("^chr", "")))

    spans = []
    for (chrom, strand), grp in sites.group_by(["chrom", "strand"]):
        gg = genes.filter((pl.col("chrom") == chrom) & (pl.col("strand") == strand)).sort("start")
        hit: list[str | None] = [None] * grp.height
        if gg.height:
            start, end = gg["start"].to_numpy(), gg["end"].to_numpy()
            gid = gg["gene_id"].to_list()
            x = grp["position"].to_numpy()
            idx = np.searchsorted(start, x, side="right") - 1
            inside = (idx >= 0) & (end[np.clip(idx, 0, len(end) - 1)] >= x)
            for row, gene in zip(np.flatnonzero(inside).tolist(),
                                 idx[inside].tolist(), strict=True):
                hit[row] = gid[gene]
        spans.append(grp.select("chrom", "strand", "position", "splice_type").with_columns(
            gene_span=pl.Series(hit, dtype=pl.String)))

    return (
        sites
        .join(ann, on=["chrom", "position", "strand", "splice_type"], how="left")
        .join(pl.concat(spans), on=["chrom", "strand", "position", "splice_type"], how="left")
        .with_columns(gene_id=pl.coalesce("gene_annotated", "gene_span"))
        .drop("gene_annotated", "gene_span")
    )


# ── Per-sample driver ────────────────────────────────────────────────────


def write_labels(out_dir: Path, sample: str, marginal: pl.DataFrame,
                 conditional: pl.DataFrame, depth: pl.DataFrame) -> dict[str, int]:
    """Write one sample's tables; return row counts for the run report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    marginal.select(list(SITE_SCHEMA)).write_parquet(out_dir / f"site_usage_{sample}.parquet")
    conditional.write_parquet(out_dir / f"junction_usage_{sample}.parquet")
    depth.write_parquet(out_dir / f"spanning_depth_{sample}.parquet")
    return {"sites": marginal.height, "junctions": conditional.height, "depth_steps": depth.height}


def build_sample(jdir: Path, out_dir: Path, experiment: str, file: str) -> dict:
    """Junctions to labels for one BAM."""
    sample = f"{experiment}_{file}"
    junctions = load_sample_junctions(jdir, experiment, file)
    sites = build_site_index(junctions)
    marginal = annotate_genes(site_usage_marginal(junctions, sites))
    conditional = conditional_usage(junctions, sites)
    depth = spanning_depth(junctions)
    counts = write_labels(out_dir, sample, marginal, conditional, depth)
    return {"sample": sample, "experiment": experiment, "file": file, "status": "ok", **counts}


# ── Validation ───────────────────────────────────────────────────────────


def annotated_cassettes() -> pl.DataFrame:
    """Candidate cassette quadruples from MANE: two adjacent annotated introns per transcript.

    For introns ``j`` and ``j+1`` in transcription order, the exon between them has an upstream
    flanking donor, two inner sites, and a downstream flanking acceptor. Exon numbering is not
    trusted; introns are paired by coordinate order and oriented by strand.
    """
    ann = (
        pl.read_csv(SPLICE_SITES, separator="\t",
                    columns=["chrom", "position", "strand", "splice_type", "transcript_id",
                             "gene_name"])
        .with_columns(chrom=pl.col("chrom").str.replace("^chr", ""))
        .with_columns(t_pos=pl.when(pl.col("strand") == "+")
                      .then("position").otherwise(-pl.col("position")))
        .sort("t_pos")
    )
    sides = {
        stype: ann.filter(pl.col("splice_type") == stype).group_by("transcript_id").agg(
            chrom=pl.col("chrom").first(), strand=pl.col("strand").first(),
            gene_name=pl.col("gene_name").first(), pos=pl.col("position"))
        for stype in ("donor", "acceptor")
    }
    paired = sides["donor"].join(sides["acceptor"], on="transcript_id", how="inner",
                                 suffix="_acc")
    rows = []
    for r in paired.iter_rows(named=True):
        d, a = r["pos"], r["pos_acc"]
        if len(d) != len(a) or len(d) < 2:
            continue
        for j in range(len(d) - 1):
            rows.append((r["chrom"], r["strand"], r["transcript_id"], r["gene_name"],
                         d[j], a[j], d[j + 1], a[j + 1]))
    return pl.DataFrame(
        rows,
        schema={"chrom": pl.String, "strand": pl.String, "transcript_id": pl.String,
                "gene_name": pl.String, "d_up": pl.Int64, "a_in": pl.Int64,
                "d_in": pl.Int64, "a_down": pl.Int64},
        orient="row",
    )


def _usage_map(marginal: pl.DataFrame, splice_type: str) -> dict:
    """Site key to (k, n, spanned, competing), for the validation checks."""
    side = marginal.filter(pl.col("splice_type") == splice_type)
    keys = list(zip(side["chrom"].to_list(), side["strand"].to_list(),
                    side["position"].to_list(), strict=True))
    values = zip(side["k"].to_list(), side["n"].to_list(), side["spanned"].to_list(),
                 side["competing"].to_list(), strict=True)
    return dict(zip(keys, values, strict=True))


class _Neighbourhood:
    """Which observed sites lie between two transcription coordinates.

    Validation has to select loci whose splicing is the structure being tested and nothing else.
    "Constitutive" cannot mean "the rule gave it 1.00", so it is defined here on the observed
    sites and reads: a flanking site is constitutive when no read splices over it and no same-side
    site competes for its intron.
    """

    def __init__(self, marginal: pl.DataFrame) -> None:
        self.t: dict[tuple, np.ndarray] = {}
        for (chrom, strand, stype), grp in marginal.group_by(["chrom", "strand", "splice_type"]):
            self.t[(chrom, strand, stype)] = np.sort(grp["t_pos"].to_numpy())

    def between(self, chrom: str, strand: str, stype: str, t_lo: int, t_hi: int) -> int:
        """Sites of this type strictly between two transcription coordinates."""
        arr = self.t.get((chrom, strand, stype))
        if arr is None or t_hi <= t_lo + 1:
            return 0
        return int(np.searchsorted(arr, t_hi - 1, side="right")
                   - np.searchsorted(arr, t_lo, side="right"))


def _t(strand: str, position: int) -> int:
    return position if strand == "+" else -position


def validate(junctions: pl.DataFrame, marginal: pl.DataFrame, min_reads: int) -> dict:
    """The four checks the rule has to pass, as a report with pass/fail per check."""
    don = _usage_map(marginal, "donor")
    acc = _usage_map(marginal, "acceptor")
    nb = _Neighbourhood(marginal)
    partners_out: dict[tuple, set] = {}
    partners_in: dict[tuple, set] = {}
    jreads: dict[tuple, int] = {}
    for c, s, d, a, r in zip(junctions["chrom"], junctions["strand"], junctions["donor"],
                             junctions["acceptor"], junctions["reads"], strict=True):
        partners_out.setdefault((c, s, d), set()).add(a)
        partners_in.setdefault((c, s, a), set()).add(d)
        jreads[(c, s, d, a)] = r

    report: dict = {}

    # Checks 1 and 2: cassette exons whose flanking sites are constitutive. The flanking donor
    # must come out at exactly 1.00 (script 06's partner-pooling denominator puts it near 0.6),
    # and the two inner sites, which measure one decision from opposite ends, must agree.
    flank, inner, kept, dropped = [], [], 0, {"unobserved": 0, "shallow": 0,
                                              "extra_partner": 0, "not_constitutive": 0}
    for row in annotated_cassettes().iter_rows(named=True):
        c, s = row["chrom"], row["strand"]
        d_up, a_in, d_in, a_down = row["d_up"], row["a_in"], row["d_in"], row["a_down"]
        k_up, k_in, k_dn, k_down = (c, s, d_up), (c, s, a_in), (c, s, d_in), (c, s, a_down)
        if k_up not in don or k_in not in acc or k_dn not in don or k_down not in acc:
            dropped["unobserved"] += 1
            continue
        if (jreads.get((c, s, d_up, a_in), 0) < min_reads
                or jreads.get((c, s, d_in, a_down), 0) < min_reads):
            dropped["shallow"] += 1
            continue
        if not (partners_out[k_up] <= {a_in, a_down} and partners_in[k_down] <= {d_up, d_in}):
            dropped["extra_partner"] += 1
            continue
        # Constitutive: nothing spliced over either flanking site, and no same-side site competes
        # for its intron (an alternative donor inside it would make it a real choice, not a flank).
        competes_up = nb.between(c, s, "donor", _t(s, d_up), _t(s, a_in))
        competes_down = nb.between(c, s, "acceptor", _t(s, d_in), _t(s, a_down))
        if don[k_up][2] or acc[k_down][2] or competes_up or competes_down:
            dropped["not_constitutive"] += 1
            continue
        kept += 1
        for key, table in ((k_up, don), (k_down, acc)):
            k, n = table[key][0], table[key][1]
            flank.append(k / n if n else float("nan"))
        k1, n1 = acc[k_in][0], acc[k_in][1]
        k2, n2 = don[k_dn][0], don[k_dn][1]
        if n1 and n2:
            u1, u2 = k1 / n1, k2 / n2
            pooled = (k1 + k2) / (n1 + n2)
            se = (pooled * (1 - pooled) * (1 / n1 + 1 / n2)) ** 0.5
            inner.append(abs(u1 - u2) <= 3 * se + 1e-12 if se > 0 else u1 == u2)
    flank_arr = np.array(flank) if flank else np.array([np.nan])
    report["cassettes"] = {"kept": kept, "dropped": dropped}
    report["check1_flanking_is_one"] = {
        "n": len(flank), "exactly_one": int(np.sum(flank_arr == 1.0)),
        "min": float(np.nanmin(flank_arr)) if flank else None,
        "pass": bool(flank) and bool(np.all(flank_arr == 1.0)),
    }
    report["check2_inner_sites_agree"] = {
        "n": len(inner), "within_3se": int(sum(inner)),
        "frac": round(sum(inner) / len(inner), 4) if inner else None,
        "pass": bool(inner) and sum(inner) / len(inner) >= 0.99,
    }

    # Check 3: an isolated two-way alternative 5' or 3' site pair. The two sites genuinely cannot
    # co-occur, so their usages must sum to exactly 1.00. A rule that skipped the competing-site
    # case would pass check 1 and fail here, because the outer site would come out at 1.00 alone.
    sums, n_alt5, n_alt3 = [], 0, 0
    for key, partners in partners_in.items():
        if len(partners) != 2 or key not in acc:
            continue
        c, s, a = key
        d1, d2 = sorted(partners, key=lambda x: _t(s, x))  # d1 upstream
        if partners_out.get((c, s, d1)) != {a} or partners_out.get((c, s, d2)) != {a}:
            continue
        if min(jreads[(c, s, d1, a)], jreads[(c, s, d2, a)]) < min_reads:
            continue
        # Isolated: nothing else splices over either donor, and no third donor competes.
        if don[(c, s, d1)][2] or don[(c, s, d2)][2] != jreads[(c, s, d1, a)]:
            continue
        if nb.between(c, s, "donor", _t(s, d1), _t(s, a)) != 1:
            continue
        n_alt5 += 1
        sums.append(sum(don[(c, s, d)][0] / don[(c, s, d)][1] for d in (d1, d2)))
    for key, partners in partners_out.items():
        if len(partners) != 2 or key not in don:
            continue
        c, s, d = key
        a1, a2 = sorted(partners, key=lambda x: _t(s, x))  # a1 upstream
        if partners_in.get((c, s, a1)) != {d} or partners_in.get((c, s, a2)) != {d}:
            continue
        if min(jreads[(c, s, d, a1)], jreads[(c, s, d, a2)]) < min_reads:
            continue
        if acc[(c, s, a2)][2] or acc[(c, s, a1)][2] != jreads[(c, s, d, a2)]:
            continue
        if nb.between(c, s, "acceptor", _t(s, d), _t(s, a2)) != 1:
            continue
        n_alt3 += 1
        sums.append(sum(acc[(c, s, a)][0] / acc[(c, s, a)][1] for a in (a1, a2)))
    sums_arr = np.array(sums) if sums else np.array([np.nan])
    report["check3_alt_pairs_sum_to_one"] = {
        "n_alt5": n_alt5, "n_alt3": n_alt3,
        "max_abs_dev": float(np.nanmax(np.abs(sums_arr - 1.0))) if sums else None,
        "pass": bool(sums) and bool(np.allclose(sums_arr, 1.0, atol=1e-9)),
    }

    # Check 4: GT/AG oracle, split by strand (each site carries its junctions' dominant motif).
    motif = {}
    for s in ("+", "-"):
        side = marginal.filter(pl.col("strand") == s)
        if side.height:
            motif[s] = round(side.filter(pl.col("motif") == "GT-AG").height / side.height, 4)
    report["check4_gtag_by_strand"] = {
        "frac_gtag": motif, "pass": bool(motif) and all(v >= 0.95 for v in motif.values()),
    }
    return report


# ── CLI ──────────────────────────────────────────────────────────────────


def resolve_samples(jdir: Path, requested: list[str]) -> list[tuple[str, str]]:
    manifest = json.loads((jdir / "manifest.json").read_text())
    pairs = [(m["experiment"], m["file"]) for m in manifest if m.get("status") == "ok"]
    if requested == ["all"]:
        return pairs
    wanted = set(requested)
    return [(e, f) for e, f in pairs if f"{e}_{f}" in wanted or e in wanted or f in wanted]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--junction-dir", type=Path, default=JUNCTION_DIR)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--samples", nargs="+", default=["all"],
                   help="sample ids (<experiment>_<file>), experiments, files, or 'all'")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--validate", action="store_true",
                   help="run the four correctness checks on the first sample and report")
    p.add_argument("--min-reads", type=int, default=20,
                   help="minimum junction reads for a locus to enter a validation check")
    p.add_argument("--force", action="store_true", help="rebuild samples already written")
    args = p.parse_args()

    samples = resolve_samples(args.junction_dir, args.samples)
    if not samples:
        print("no samples matched", file=sys.stderr)
        return 2

    if args.validate:
        experiment, file = samples[0]
        print(f"validating on {experiment}_{file}")
        junctions = load_sample_junctions(args.junction_dir, experiment, file)
        sites = build_site_index(junctions)
        marginal = site_usage_marginal(junctions, sites)
        report = validate(junctions, marginal, args.min_reads)
        print(json.dumps(report, indent=2))
        checks = [v for k, v in report.items() if k.startswith("check")]
        failed = [k for k, v in report.items() if k.startswith("check") and not v["pass"]]
        print(f"\n{len(checks) - len(failed)}/{len(checks)} checks pass"
              + (f"; failed: {', '.join(failed)}" if failed else ""))
        return 1 if failed else 0

    if not args.force:
        samples = [(e, f) for e, f in samples
                   if not (args.out_dir / f"site_usage_{e}_{f}.parquet").exists()]
    print(f"building labels for {len(samples)} samples -> {args.out_dir}")
    results = []
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(build_sample, args.junction_dir, args.out_dir, e, f): (e, f)
                       for e, f in samples}
            for fut in as_completed(futures):
                results.append(fut.result())
                print(f"  {results[-1]['sample']}: {results[-1]['sites']} sites")
    else:
        for e, f in samples:
            results.append(build_sample(args.junction_dir, args.out_dir, e, f))
            print(f"  {results[-1]['sample']}: {results[-1]['sites']} sites")
    (args.out_dir / "build_report.json").write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
