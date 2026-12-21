#!/bin/bash
# Re-evaluate the promoted M1-S and M2-S models with exact PR-AUC.
#
# Until December 2026 the streaming evaluator computed PR-AUC on every splice
# site plus 1% of background positions, unweighted, which overstates precision
# and PR-AUC; the alternative-site evaluation used no background positions at
# all. The evaluator now counts every position. Model weights and gene caches
# are unchanged, so only inference and scoring are repeated.
#
# Stages (each writes under $OUT; nothing in the model directories is touched):
#   smoke         M2-S on 20 genes; checks the exact-metric fields are written
#   m2s_alt       M2-S on the Ensembl held-out test set: overall, alternative
#                 sites against background, recall at each model's F1 optimum,
#                 per-site scores
#   m2s_ablation  channel zeroing on M2-S (ABLATION=core: full model, all
#                 channels, junction; ABLATION=all adds the four other groups)
#   m1s           M1-S on the MANE held-out test set, with threshold sweep. The
#                 August test cache was not kept, so it is rebuilt under $OUT
#                 if missing (about 1.5 h; needs the bigWig cache)
#
# Approximate A40 times: smoke 10 min (paralog check included), m2s_alt 55 min,
# each ablation run 55 min, m1s 2 h with the rebuild. Default total about 6 h.
#
# Usage (on the pod, after ops/provision_cluster.py):
#   cd ~/sky_workdir
#   nohup bash examples/meta_layer/shared/ops_reeval_exact_prauc_pod.sh \
#       > /runpod-volume/output/meta_layer/reeval_exact_prauc.log 2>&1 &
#
# Options (environment variables):
#   STAGES="smoke m1s m2s_alt m2s_ablation"   which stages to run, in order
#   ABLATION=core|all                          ablation runs (default core)
#   OUT=...                                    output root
#   PYTHON=...                                 interpreter (default: python)

set -euo pipefail
cd "$(dirname "$0")/../../.."   # repo root
source examples/meta_layer/shared/ops_bootstrap_pod.sh

PYTHON="${PYTHON:-python}"
STAGES="${STAGES:-smoke m2s_alt m2s_ablation m1s}"
ABLATION="${ABLATION:-core}"
OUT="${OUT:-output/meta_layer/reeval_exact_prauc_2026-12}"

M1S=output/meta_layer/m1s_v4_cleanannot
M2S=output/meta_layer/m2s_v4_cleanannot
M1S_CACHE="${M1S_CACHE:-$OUT/cache_m1s_mane/test}"    # rebuilt if missing
ENS_CACHE_PARENT=output/meta_layer/gene_cache_ensembl_cleanannot
ENS_CACHE="$ENS_CACHE_PARENT/test"
ENS_BASE_SCORES=data/ensembl/GRCh38/openspliceai_eval/precomputed
BIGWIG_CACHE="${BIGWIG_CACHE:-/runpod-volume/bigwig_cache}"

_ts() { date +'%Y-%m-%d %H:%M:%S'; }
_log() { echo "[$(_ts)] [reeval] $*"; }
_count() { find "$1" -maxdepth 1 -name '*.npz' 2>/dev/null | wc -l | tr -d ' '; }

# ── Preflight: fail before any GPU time is spent ─────────────────
_log "Python: $($PYTHON -c 'import sys; print(sys.executable)')"
$PYTHON -c "import torch; assert torch.cuda.is_available(), 'no CUDA'" \
    || { _log "FATAL CUDA not available"; exit 1; }
$PYTHON - <<'PY' || { _log "FATAL evaluator on the pod is the old version; sync the code"; exit 1; }
from agentic_spliceai.splice_engine.eval.streaming_metrics import StreamingEvaluator
assert hasattr(StreamingEvaluator, "f1_optimal")
PY
for f in "$M1S/best.pt" "$M1S/config.pt" "$M2S/best.pt" "$M2S/config.pt"; do
    [ -f "$f" ] || { _log "FATAL missing $f"; exit 1; }
done
_log "M1-S cache: $M1S_CACHE ($(_count "$M1S_CACHE") genes)"
_log "Ensembl cache: $ENS_CACHE ($(_count "$ENS_CACHE") genes)"
if [ "$(_count "$ENS_CACHE")" -lt 14000 ]; then
    _log "FATAL Ensembl test cache missing or partial (expected 14,724 genes)."
    _log "      Build it with m2/ops_eval_tissue_pod.sh (~3.7 h) first."
    exit 1
fi
mkdir -p "$OUT"

# Position counts of the August 2026 runs: the rerun must score the same set.
M1S_POSITIONS=365113565
M2S_POSITIONS=627642681

_check_exact() {  # $1 = eval JSON, $2 = expected positions (0 = skip check)
    $PYTHON - "$1" "${2:-0}" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
expected = int(sys.argv[2])
block = d.get("overall", d)
n = block["meta_model"]["n_positions"]
assert expected == 0 or n == expected, f"scored {n:,} positions, August run scored {expected:,}"
for who in ("meta_model", "base_model"):
    m = block[who]
    assert m.get("pr_auc_method") == "exact_all_positions", f"{who}: not exact"
    print(f"  {who}: macro PR-AUC {m['macro_pr_auc']:.4f} "
          f"(donor {m['pr_aucs']['donor']:.4f}, acceptor {m['pr_aucs']['acceptor']:.4f}) "
          f"over {m['n_positions']:,} positions")
sweep = d.get("threshold_sweep")
if sweep:
    assert sweep.get("exact") is True, "sweep not exact"
    for who, opt in sweep["f1_optimal"].items():
        print(f"  {who}: F1-optimal threshold {opt['threshold']:.4f}, macro F1 {opt['macro_f1']:.4f}")
PY
}

for stage in $STAGES; do
    _log "════ stage: $stage ════"
    case "$stage" in
    smoke)
        $PYTHON -u examples/meta_layer/shared/02_evaluate_sequence_model.py \
            --checkpoint "$M2S/best.pt" --cache-dir "$ENS_CACHE" \
            --annotation-source ensembl \
            --max-genes 20 --sweep-thresholds --device cuda \
            --output-dir "$OUT/smoke"
        _check_exact "$OUT/smoke/eval_results.json"
        ;;
    m1s)
        build=()
        if [ "$(_count "$M1S_CACHE")" -lt 5000 ]; then
            _log "  M1-S test cache missing or partial; rebuilding into $M1S_CACHE"
            [ -f "$BIGWIG_CACHE/hg38.phyloP100way.bw" ] \
                || { _log "FATAL bigWig cache not found at $BIGWIG_CACHE"; exit 1; }
            mkdir -p "$M1S_CACHE"
            build=(--build-cache --bigwig-cache "$BIGWIG_CACHE")
        fi
        $PYTHON -u examples/meta_layer/shared/02_evaluate_sequence_model.py \
            --checkpoint "$M1S/best.pt" --cache-dir "$M1S_CACHE" "${build[@]}" \
            --sweep-thresholds --device cuda \
            --output-dir "$OUT/m1s"
        _check_exact "$OUT/m1s/eval_results.json" "$M1S_POSITIONS"
        ;;
    m2s_alt)
        $PYTHON -u examples/meta_layer/m2/01_evaluate_alternative_sites.py \
            --checkpoint "$M2S/best.pt" --annotation-source ensembl \
            --cache-dir "$ENS_CACHE_PARENT" \
            --base-scores-dir "$ENS_BASE_SCORES" --bigwig-cache "$BIGWIG_CACHE" \
            --device cuda --output-dir "$OUT/m2s_alt" \
            --dump-site-outcomes "$OUT/m2s_alt/site_outcomes.parquet"
        _check_exact "$OUT/m2s_alt/m2a_eval_results.json" "$M2S_POSITIONS"
        ;;
    m2s_ablation)
        runs=("full_model" "all" "junction_log1p junction_has_support")
        if [ "$ABLATION" = "all" ]; then
            runs+=("phylop_score phastcons_score" "h3k36me3_max h3k4me3_max"
                   "atac_max dnase_max" "rbp_n_bound")
        fi
        for r in "${runs[@]}"; do
            _log "  ablation: $r"
            zero=()
            [ "$r" = "full_model" ] || zero=(--zero-channels $r)
            $PYTHON -u examples/meta_layer/shared/02_evaluate_sequence_model.py \
                --checkpoint "$M2S/best.pt" --cache-dir "$ENS_CACHE" \
                --annotation-source ensembl --device cuda \
                --output-dir "$OUT/m2s_ablation" "${zero[@]}"
        done
        _check_exact "$OUT/m2s_ablation/eval_results.json" "$M2S_POSITIONS"
        ;;
    *)
        _log "FATAL unknown stage: $stage"; exit 1 ;;
    esac
done

cat > "$OUT/MANIFEST.yaml" <<EOF
status: experimental
produced_by:
- "examples/meta_layer/shared/ops_reeval_exact_prauc_pod.sh (stages: $STAGES; ablation: $ABLATION)"
superseded_by: null
notes: >
  Exact PR-AUC over every position for the promoted M1-S and M2-S models,
  replacing PR-AUCs computed on 1% unweighted background (and, for alternative
  sites, on no background). Same weights and caches as the August 2026 runs.
  Review before results pages are updated.
tags:
- eval
- arch:concat_fusion
- corpus:cleanannot
EOF
_log "Done. Results under $OUT"
