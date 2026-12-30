#!/usr/bin/env python
"""M3-R Phase 2 — anti-circular eval: does candidate reranking beat the base model?

The real test of the Tier 2 reframe. The Phase 1 AUC (0.90) is on the training
label distribution; this scores the trained M3-R against **independent** truth on
**held-out** chromosomes, head-to-head with base-score ranking on the *same*
candidate set.

Per test-chrom gene: the candidate pool = feature-parquet positions
(base prob > --min-base, typed by argmax(donor, acceptor)). Rank them by (a) base
score and (b) M3-R P(real). Both are rasterized into `[L, 3]` arrays with **-inf
fill** (so the precision@k denominator stays candidate-native and the novelty
post-filter fires for free) and scored through the **unchanged** `_m3_novel_eval`
metric library — the exact machinery the Tier 0 harness uses. Win condition:
M3-R's reranking beats base on D1/D1_hiconf/D2 precision@k / recall@k.

(Absolute numbers are NOT comparable to Tier 0 — that scored a dense pool, this
scores the parquet-sampled pool — but base-vs-M3-R here is apples-to-apples.)

The run also says *where* any difference between the two rankings comes from. On
the same candidates (annotated positions removed, D1 as truth) it reports the AUC
pooled over all genes and the mean AUC computed inside each gene. A model that
scores truth-rich genes higher gains on the pooled number only; precision@k is a
within-gene measure and sees only the second.

Usage:
    python examples/meta_layer/m3/04_evaluate_candidate_classifier.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import xgboost as xgb  # before torch (macOS libomp clash)
import polars as pl

sys.path.insert(0, str(Path(__file__).parents[2]))
from _example_utils import setup_example_environment  # noqa: E402
setup_example_environment()
sys.path.insert(0, str(Path(__file__).parent))
import _m3_novel_eval as m3eval  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
FEATURE_DIR = REPO / "data/mane/GRCh38/openspliceai_eval/analysis_sequences"
D1_TRUTH = REPO / "data/encode_longread/GRCh38/longread_truth_novel.parquet"
D2_ANCHORS = REPO / "data/mane/GRCh38/m3_labels/disease_anchors.parquet"
ANNOTATION = REPO / "data/mane/GRCh38/m3_labels/annotation_mask.parquet"
KS = (5, 10, 20)
MAX_K = max(KS)


def rasterize(pos, score, is_donor, gene) -> np.ndarray:
    """Scatter per-candidate scores into a [L,3] array, -inf elsewhere.

    donor→col0, acceptor→col1 (under gene.strand, per the harness convention);
    duplicate (position,type) collapsed by max. -inf fill keeps the precision@k
    denominator candidate-native (see _m3_novel_eval.top_novel_candidates).
    """
    L = gene.end - gene.start
    arr = np.full((L, 3), -np.inf, dtype=np.float64)
    rel = pos - gene.start
    v = (rel >= 0) & (rel < L)
    rel, sc, col = rel[v], score[v], np.where(is_donor[v], 0, 1)
    np.maximum.at(arr, (rel, col), sc)
    return arr


def novel_pool(pos, base_s, m3r_s, is_donor, gene, annotation, truth):
    """One gene's novel candidates: (base score, M3-R score, is-truth) arrays.

    Mirrors what the ranking metric sees: per splice type, repeated positions are
    collapsed by max, annotated positions are removed, and a candidate is truth
    when its position is in ``truth`` for that type on the gene's strand.
    """
    out_b, out_r, out_y = [], [], []
    for donor, stype in ((True, "donor"), (False, "acceptor")):
        m = is_donor == donor
        if not m.any():
            continue
        u, inv = np.unique(pos[m], return_inverse=True)
        b = np.full(u.size, -np.inf)
        r = np.full(u.size, -np.inf)
        np.maximum.at(b, inv, base_s[m])
        np.maximum.at(r, inv, m3r_s[m])
        keep = ~np.isin(u, annotation.positions_in(gene.chrom, gene.strand, stype, gene.start, gene.end))
        y = np.isin(u[keep], truth.positions_in(gene.chrom, gene.strand, stype, gene.start, gene.end))
        out_b.append(b[keep]); out_r.append(r[keep]); out_y.append(y.astype(int))
    if not out_b:
        return np.empty(0), np.empty(0), np.empty(0, dtype=int)
    return np.concatenate(out_b), np.concatenate(out_r), np.concatenate(out_y)


def decompose_ranking(pools: list) -> dict:
    """Pooled AUC against mean within-gene AUC, base score and M3-R, over novel candidates.

    ``pools`` holds one ``(base, m3r, y)`` triple per gene. Genes whose candidates
    are all truth or all non-truth have no within-gene AUC and are left out of that
    mean; they still count in the pooled AUC.
    """
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    B = np.concatenate([p[0] for p in pools])
    R = np.concatenate([p[1] for p in pools])
    Y = np.concatenate([p[2] for p in pools])
    within_b, within_r, top5_differs, top5_genes = [], [], 0, 0
    for b, r, y in pools:
        if 0 < y.sum() < y.size:
            within_b.append(roc_auc_score(y, b))
            within_r.append(roc_auc_score(y, r))
        if y.size > 5:
            top5_genes += 1
            top5_differs += set(np.argsort(-b)[:5]) != set(np.argsort(-r)[:5])
    return {
        "truth": "D1",
        "n_candidates": int(Y.size),
        "n_truth": int(Y.sum()),
        "pooled_auc": {"base": float(roc_auc_score(Y, B)), "M3-R": float(roc_auc_score(Y, R))},
        "within_gene_auc": {"base": float(np.mean(within_b)), "M3-R": float(np.mean(within_r)),
                            "n_genes": len(within_b)},
        "spearman_base_vs_m3r": float(spearmanr(B, R).statistic),
        "top5_differs": {"n_genes": top5_genes, "fraction": top5_differs / max(1, top5_genes)},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--universe", type=Path, default=REPO / "output/meta_layer/m3_eval_d1/eval_genes.parquet")
    ap.add_argument("--model-dir", type=Path, default=REPO / "output/meta_layer/m3r_candidate_refiner")
    ap.add_argument("--output-dir", type=Path, default=REPO / "output/meta_layer/m3_eval_d1")
    ap.add_argument("--min-base", type=float, default=0.01, help="candidate pool: max(donor,acceptor) prob >")
    ap.add_argument("--feature-dir", type=Path, default=FEATURE_DIR,
                    help="per-chromosome feature tables (analysis_sequences_chr*.parquet)")
    args = ap.parse_args()

    booster = xgb.Booster()
    booster.load_model(str(args.model_dir / "m3r_xgb.ubj"))
    feats = json.loads((args.model_dir / "features.json").read_text())

    # ── Universe (test-chrom gene intervals) ─────────────────────────────
    uni = pl.read_parquet(args.universe)
    genes = [m3eval.GeneInterval(r["gene_id"], r["chrom"], int(r["start"]), int(r["end"]), r["strand"])
             for r in uni.iter_rows(named=True)]
    test_chroms = sorted({g.chrom for g in genes})
    print(f"universe: {len(genes)} genes on {test_chroms}")

    # ── Candidate pool: test-chrom feature-parquet positions ─────────────
    frames = []
    for c in test_chroms:
        p = args.feature_dir / f"analysis_sequences_chr{c}.parquet"
        if p.exists():
            frames.append(pl.read_parquet(p))
    cand = pl.concat(frames, how="diagonal")
    cand = cand.with_columns(
        pl.col("chrom").cast(pl.String).str.replace_all(r"^chr", "").alias("chrom"),
        pl.col("position").cast(pl.Int64),
        pl.max_horizontal("donor_prob", "acceptor_prob").alias("cand_base_score"),
        (pl.col("donor_prob") >= pl.col("acceptor_prob")).alias("is_donor"),
    ).filter(pl.col("cand_base_score") > args.min_base)
    print(f"candidate positions (base>{args.min_base}): {cand.height:,}")

    # M3-R score for every candidate (batch)
    X = np.nan_to_num(cand.select(feats).fill_null(0).to_numpy().astype(np.float32))
    cand = cand.with_columns(pl.Series("m3r", booster.predict(xgb.DMatrix(X, feature_names=feats))))

    # per-chrom sorted index for O(log n) per-gene slicing
    idx = {}
    for key, sub in cand.group_by("chrom"):
        c = key[0] if isinstance(key, tuple) else key
        s = sub.sort("position")
        idx[str(c)] = (s["position"].to_numpy(), s["cand_base_score"].to_numpy(),
                       s["m3r"].to_numpy(), s["is_donor"].to_numpy())

    # ── Truth + annotation indices (reuse Tier 0 loaders verbatim) ───────
    annotation = m3eval.SiteIndex.from_df(m3eval.load_sites_parquet(ANNOTATION, keep_chroms_bare=test_chroms))
    truth_sets = {
        "D1": m3eval.SiteIndex.from_df(m3eval.load_sites_parquet(D1_TRUTH, keep_chroms_bare=test_chroms)),
        "D1_hiconf": m3eval.SiteIndex.from_df(m3eval.load_sites_parquet(D1_TRUTH, keep_chroms_bare=test_chroms, min_biosamples=2)),
        "D2": m3eval.SiteIndex.from_df(m3eval.load_sites_parquet(D2_ANCHORS, keep_chroms_bare=test_chroms, is_novel_only=True)),
    }
    MODELS = ["base", "M3-R"]
    accs = {ts: {m: {"donor": m3eval.KMetricAccumulator(KS), "acceptor": m3eval.KMetricAccumulator(KS)}
                 for m in MODELS} for ts in truth_sets}

    # ── Score every gene ─────────────────────────────────────────────────
    n_scored = 0
    pools = []  # per gene: novel candidates with base score, M3-R score, D1 truth
    for gene in genes:
        chrom_idx = idx.get(gene.chrom)
        if chrom_idx is None:
            continue
        pos_all, base_all, m3r_all, isd_all = chrom_idx
        lo = np.searchsorted(pos_all, gene.start, "left")
        hi = np.searchsorted(pos_all, gene.end, "left")
        if hi <= lo:
            continue
        pos, base_s, m3r_s, isd = pos_all[lo:hi], base_all[lo:hi], m3r_all[lo:hi], isd_all[lo:hi]
        arr_base = rasterize(pos, base_s, isd, gene)
        arr_m3r = rasterize(pos, m3r_s, isd, gene)
        for ts, tidx in truth_sets.items():
            m3eval.evaluate_gene(arr_base, gene, annotation, tidx, accs[ts]["base"], MAX_K)
            m3eval.evaluate_gene(arr_m3r, gene, annotation, tidx, accs[ts]["M3-R"], MAX_K)
        pool = novel_pool(pos, base_s, m3r_s, isd, gene, annotation, truth_sets["D1"])
        if pool[2].size:
            pools.append(pool)
        n_scored += 1
    print(f"scored {n_scored} genes")

    # ── Aggregate + report ───────────────────────────────────────────────
    results = {}
    for ts in truth_sets:
        per_model = {}
        for m in MODELS:
            d = accs[ts][m]["donor"].result()
            a = accs[ts][m]["acceptor"].result()
            per_model[m] = {"donor": d, "acceptor": a, "combined": m3eval.combine_type_results(d, a, KS)}
        results[ts] = per_model
        n = next(iter(per_model.values()))["combined"]["n_genes_with_truth"]
        print(f"\n{'='*70}\n{ts}: base vs M3-R (per-gene macro, donor+acceptor; {n} gene×type w/ truth)\n{'='*70}")
        print(m3eval.format_comparison_table(per_model, KS))

    decomposition = decompose_ranking(pools)
    d = decomposition
    print(f"\n{'='*70}\nWhere the rankings differ (novel candidates, D1 truth: "
          f"{d['n_truth']:,} of {d['n_candidates']:,})\n{'='*70}")
    print(f"{'':<34} {'base':>7} {'M3-R':>7}")
    print(f"{'AUC pooled over all genes':<34} {d['pooled_auc']['base']:>7.3f} {d['pooled_auc']['M3-R']:>7.3f}")
    print(f"{'AUC within gene, mean of ' + str(d['within_gene_auc']['n_genes']):<34} "
          f"{d['within_gene_auc']['base']:>7.3f} {d['within_gene_auc']['M3-R']:>7.3f}")
    print(f"Spearman(base, M3-R) over candidates: {d['spearman_base_vs_m3r']:.3f}; top-5 differs in "
          f"{d['top5_differs']['fraction']:.1%} of {d['top5_differs']['n_genes']:,} genes with more than 5 candidates")

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    payload = {"models": MODELS, "ks": list(KS), "min_base": args.min_base,
               "n_genes_scored": n_scored, "test_chroms": test_chroms, "results": results,
               "ranking_decomposition": decomposition}
    (out / "m3r_eval_metrics.json").write_text(json.dumps(payload, indent=2, default=str))
    print(f"\nResults -> {out / 'm3r_eval_metrics.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
