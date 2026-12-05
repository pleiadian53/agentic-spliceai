#!/usr/bin/env python
"""Which of our BAMs did rMATS count? Junction counts vs rMATS, per regulator and per side.

Run after ``05_extract_kd_junctions.py``. Our position-level labels use the ENCODE knockdown
experiment of each regulator and its linked control (``possible_controls``). The event-level
corpus comes from rMATS tables computed by SpliceTools. This script finds out, replicate by
replicate, whether both used the same libraries.

For an A3SS or A5SS event, rMATS's skipping-junction count (SJC) counts reads on one junction
(partner site to short site), with no exon-body reads, and is reported per replicate. Our tables
count the same junction per BAM. When both counted the same BAM, a large share of the counts are
identical (read filters differ a little, so not all); for any other library, even the other
replicate of the same experiment, identical counts are rare. So each rMATS replicate is compared
with every BAM we counted (knockdowns and controls of all regulators):

* ``identical_frac``: share of events with rMATS SJC > 0 whose count we reproduce exactly. A
  replicate is **matched** to the BAM with the highest value if it reaches ``--min-identical``.
* ``r_log``: Pearson correlation of log(1 + count) over events where either count is non-zero.
* ``median_ratio``: median of rMATS / ours over events where both are non-zero.

Per regulator, each side (knockdown, control) is classified:

* ``linked``: every rMATS replicate matches a BAM of the experiment our labels use;
* ``partly_linked``: some do, the others match another experiment or nothing (rMATS pooled
  replicates from more than one experiment);
* ``other``: none matches our experiment, but some match another BAM we counted;
* ``unmatched``: no rMATS replicate matches any BAM we counted.

Gate G1 (``rd_plan.md`` §6) asks for r >= 0.95 on both sides; ``r_kd`` and ``r_ctrl`` are the
lowest, over rMATS replicates, of the best ``r_log`` against our experiment's BAMs.

Output (``--out-dir``, default ``output/meta_layer/m4_labels/count_match``):
``count_match_replicates.csv`` (one row per rMATS replicate: best BAM overall and best BAM of our
experiment), ``count_match_by_regulator.csv`` (one row per regulator) and
``count_match_summary.json``. Junction tables are a few MB each; a full run takes about a minute.

Usage:
    python examples/data_preparation/m4/07_compare_counts_with_rmats.py
    python examples/data_preparation/m4/07_compare_counts_with_rmats.py --regulators PRPF4 DAZAP1
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[3]
RMATS = REPO / "data/encode_kd_splicetools/1_RBP_kd"
EVENTS = REPO / "data/mane/GRCh38/m4_labels/kd_events.parquet"
JUNC = REPO / "data/mane/GRCh38/m4_junctions"
OUT = REPO / "output/meta_layer/m4_labels/count_match"
J = ["chrom", "strand", "donor", "acceptor"]

log = logging.getLogger("count_match")


def short_junctions(events: pl.LazyFrame) -> pl.LazyFrame:
    """The short-form junction of each event, the junction rMATS's SJC counts.

    A3SS: partner donor -> short acceptor; A5SS: short donor -> partner acceptor.
    """
    return events.select("event_type", "rmats_id", "chrom", "strand", "short_site",
                         "partner_site").with_columns(
        pl.when(pl.col("event_type") == "A3SS").then(pl.col("partner_site"))
        .otherwise(pl.col("short_site")).alias("donor"),
        pl.when(pl.col("event_type") == "A3SS").then(pl.col("short_site"))
        .otherwise(pl.col("partner_site")).alias("acceptor"),
    ).select("event_type", "rmats_id", *J)


def rmats_sjc(regulator: str, universe: pl.DataFrame) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Per-replicate SJC of one regulator's A3SS/A5SS events.

    Returns the row index of each event's junction in ``universe`` and, per replicate column
    (``kd_rep1``, ``ctrl_rep1``, ...), the counts in the same order. Events sharing a junction
    have identical SJC, so each junction is kept once.
    """
    frames = []
    for ev in ("A3SS", "A5SS"):
        path = RMATS / f"{regulator}_test_cntl_{ev}.MATS.JCEC.txt"
        if path.exists():
            raw = pl.read_csv(path, separator="\t", has_header=False, skip_rows=1,
                              columns=[0, 13, 15], new_columns=["rmats_id", "sjc_1", "sjc_2"],
                              infer_schema=False)
            frames.append(raw.with_columns(pl.col("rmats_id").cast(pl.Int64),
                                           pl.lit(ev).alias("event_type")))
    if not frames:
        return np.array([], dtype=np.int64), {}
    geo = short_junctions(pl.scan_parquet(EVENTS).filter(pl.col("rbp") == regulator)).collect()
    df = (pl.concat(frames).join(geo, on=["event_type", "rmats_id"], how="inner")
          .unique(subset=J, keep="first").join(universe, on=J, how="inner").sort("_u"))
    reps: dict[str, np.ndarray] = {}
    for side, col in (("kd", "sjc_1"), ("ctrl", "sjc_2")):
        split = df[col].str.split(",")
        for i in range(int(split.list.len().max())):
            reps[f"{side}_rep{i + 1}"] = (split.list.get(i, null_on_oob=True).cast(pl.Int64)
                                          .fill_null(0).to_numpy())
    return df["_u"].to_numpy(), reps


def load_matrix(jdir: Path, manifest: list[dict], universe: pl.DataFrame) -> np.ndarray:
    """Counts of every universe junction (rows) in every BAM (columns, manifest order)."""
    cols = []
    for m in manifest:
        t = pl.read_parquet(jdir / f"{m['experiment']}_{m['file']}.parquet", columns=[*J, "reads"])
        v = universe.join(t, on=J, how="left").sort("_u")["reads"].fill_null(0)
        cols.append(v.to_numpy().astype(np.int32))
    return np.column_stack(cols)


def agreement(rm: np.ndarray, ours: np.ndarray) -> dict[str, float | int | None]:
    """Agreement between one rMATS replicate's SJC and one BAM's counts."""
    pos = rm > 0
    keep = pos | (ours > 0)
    both = pos & (ours > 0)
    a, b = rm[keep], ours[keep]
    ok = keep.sum() >= 10 and a.std() > 0 and b.std() > 0
    return {
        "n_events": int(keep.sum()),
        "identical_frac": round(float((rm[pos] == ours[pos]).mean()), 3) if pos.any() else None,
        "r_log": round(float(np.corrcoef(np.log1p(a), np.log1p(b))[0, 1]), 4) if ok else None,
        "median_ratio": round(float(np.median(rm[both] / ours[both])), 3) if both.any() else None,
    }


def classify(n_reps: int, n_linked: int, n_other: int) -> str:
    """Side class from how many rMATS replicates match our experiment or another one."""
    if n_linked == n_reps:
        return "linked"
    if n_linked > 0:
        return "partly_linked"
    return "other" if n_other > 0 else "unmatched"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--junction-dir", type=Path, default=JUNC)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--regulators", nargs="+", help="default: every corpus regulator we counted")
    ap.add_argument("--min-identical", type=float, default=0.2,
                    help="identical-count share above which a replicate counts as matched")
    ap.add_argument("--min-r", type=float, default=0.95, help="gate G1 threshold on r_log")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    manifest = [m for m in json.loads((args.junction_dir / "manifest.json").read_text())
                if m["status"] == "ok"]
    kd_exp = {m["target"]: m for m in manifest if m["role"] == "kd"}
    corpus = sorted(pl.scan_parquet(EVENTS).select("rbp").unique().collect()["rbp"].to_list())
    regulators = args.regulators or [r for r in corpus if r in kd_exp]
    missing = [r for r in corpus if r not in kd_exp]
    log.info("%d regulators; no counted experiment for %s", len(regulators), ", ".join(missing))

    universe = (short_junctions(pl.scan_parquet(EVENTS)).select(J).unique().collect()
                .with_row_index("_u"))
    mat = load_matrix(args.junction_dir, manifest, universe)
    log.info("%d short junctions x %d BAMs loaded", *mat.shape)
    exp_of = np.array([m["experiment"] for m in manifest])

    rep_rows: list[dict] = []
    reg_rows: list[dict] = []
    for reg in regulators:
        idx, reps = rmats_sjc(reg, universe)
        if not reps:
            log.warning("%s: no rMATS A3SS/A5SS table", reg)
            continue
        sub = mat[idx]
        ours = {"kd": {kd_exp[reg]["experiment"]},
                "ctrl": set(kd_exp[reg]["control_experiments"])}
        reg_row: dict = {"regulator": reg, "kd_experiment": kd_exp[reg]["experiment"],
                         "linked_control": ",".join(sorted(ours["ctrl"]))}
        for side in ("kd", "ctrl"):
            n_reps = n_linked = n_other = 0
            r_linked: list[float] = []
            matched_exps: set[str] = set()
            linked_cols = [c for c, e in enumerate(exp_of) if e in ours[side]]
            for name, rm in reps.items():
                if not name.startswith(f"{side}_"):
                    continue
                n_reps += 1
                pos = rm > 0
                ident = (sub[pos] == rm[pos, None]).mean(axis=0)
                j = int(np.argmax(ident))
                best = {**agreement(rm, sub[:, j]), "experiment": exp_of[j],
                        "file": manifest[j]["file"], "role": manifest[j]["role"],
                        "target": manifest[j]["target"]}
                is_match = bool(ident[j] >= args.min_identical)
                lin = [agreement(rm, sub[:, c]) for c in linked_cols]
                best_lin = max(lin, key=lambda a: a["r_log"] or -1) if lin else {}
                r_linked.append(best_lin.get("r_log") or 0.0)
                if is_match:
                    matched_exps.add(best["experiment"])
                    if best["experiment"] in ours[side]:
                        n_linked += 1
                    else:
                        n_other += 1
                rep_rows.append({
                    "regulator": reg, "side": side, "rmats_rep": name, "matched": is_match,
                    "matched_linked": is_match and best["experiment"] in ours[side],
                    **{f"best_{k}": v for k, v in best.items()},
                    "second_identical_frac": round(float(np.sort(ident)[-2]), 3),
                    "linked_r_log": best_lin.get("r_log"),
                    "linked_identical_frac": best_lin.get("identical_frac"),
                })
            reg_row[f"{side}_n_rmats_reps"] = n_reps
            reg_row[f"{side}_n_linked"] = n_linked
            reg_row[f"{side}_n_other"] = n_other
            reg_row[f"{side}_class"] = classify(n_reps, n_linked, n_other)
            reg_row[f"{side}_matched_experiments"] = ",".join(sorted(matched_exps))
            reg_row[f"r_{side}"] = min(r_linked) if r_linked else None
        reg_row["passes_g1"] = bool((reg_row["r_kd"] or 0) >= args.min_r
                                    and (reg_row["r_ctrl"] or 0) >= args.min_r)
        reg_rows.append(reg_row)
        log.info("%-10s kd %-13s (%d/%d) ctrl %-13s (%d/%d)  r_kd %.3f r_ctrl %.3f", reg,
                 reg_row["kd_class"], reg_row["kd_n_linked"], reg_row["kd_n_rmats_reps"],
                 reg_row["ctrl_class"], reg_row["ctrl_n_linked"], reg_row["ctrl_n_rmats_reps"],
                 reg_row["r_kd"], reg_row["r_ctrl"])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    reps_df = pl.DataFrame(rep_rows)
    regs = pl.DataFrame(reg_rows)
    reps_df.write_csv(args.out_dir / "count_match_replicates.csv")
    regs.write_csv(args.out_dir / "count_match_by_regulator.csv")
    m = reps_df.filter(pl.col("matched"))
    u = reps_df.filter(~pl.col("matched"))
    summary = {
        "n_regulators": regs.height,
        "missing_regulators": missing,
        "min_identical": args.min_identical,
        "kd_class_counts": dict(regs["kd_class"].value_counts().iter_rows()),
        "ctrl_class_counts": dict(regs["ctrl_class"].value_counts().iter_rows()),
        "both_linked": int(((regs["kd_class"] == "linked")
                            & (regs["ctrl_class"] == "linked")).sum()),
        "matched_replicates": {
            "n": m.height,
            "identical_frac_median": m["best_identical_frac"].median(),
            "identical_frac_min": m["best_identical_frac"].min(),
            "median_ratio_median": m["best_median_ratio"].median(),
            "r_log_median": m["best_r_log"].median(),
            "second_best_identical_frac_max": m["second_identical_frac"].max(),
        },
        "unmatched_replicates": {
            "n": u.height,
            "best_identical_frac_max": u["best_identical_frac"].max() if u.height else None,
        },
        "gate_g1_min_r": args.min_r,
        "n_pass_g1": int(regs["passes_g1"].sum()),
        "share_pass_g1": round(float(regs["passes_g1"].mean()), 3),
        "median_r_kd": regs["r_kd"].median(),
        "median_r_ctrl": regs["r_ctrl"].median(),
    }
    (args.out_dir / "count_match_summary.json").write_text(json.dumps(summary, indent=2))
    log.info("\n%s", json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
