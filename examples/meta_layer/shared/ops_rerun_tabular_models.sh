#!/usr/bin/env bash
# Re-run everything that reads the per-position feature tables, against one tables folder.
#
# Use it after the tables change (for example after `examples/features/ops_refresh_base_scores.sh`),
# and run it once per tables folder to compare two versions under identical conditions.
#
# Stages (STAGES, space separated; default: all four):
#   m1p          M1-P XGBoost baseline on the SpliceAI chromosome split, plus three reduced
#                feature sets on the same gene split        -> m1p_xgb_fullgenome_<TAG>/
#   loo          leave-one-modality-out ablation with SHAP  -> m1p_modality_ablation_<TAG>/
#   calibration  base model against M1-P, reliability       -> m1p_calibration_<TAG>/
#   m3r          M3-R candidate refiner: build the candidate table, train, evaluate
#                                                           -> m3r_candidate_refiner_<TAG>/
#
# Environment:
#   TABLES_DIR   folder with analysis_sequences_chr*.parquet     (required)
#   TAG          suffix of the output folders                   (required, e.g. 2026-12)
#   OUT_ROOT     where the output folders go                    (default: output/meta_layer)
#   PYTHON       interpreter                                    (default: python)
#   STAGES       stages to run                                  (default: "m1p loo calibration m3r")
#
# CPU only. The m3r stage also needs data/mane/GRCh38/m3_labels/, the long-read truth table
# under data/encode_longread/GRCh38/ and output/meta_layer/m3_eval_d1/eval_genes.parquet.
set -euo pipefail

: "${TABLES_DIR:?set TABLES_DIR to the folder with analysis_sequences_chr*.parquet}"
: "${TAG:?set TAG, the suffix of the output folders}"
OUT_ROOT=${OUT_ROOT:-output/meta_layer}
PYTHON=${PYTHON:-python}
STAGES=${STAGES:-"m1p loo calibration m3r"}

cd "$(dirname "$0")/../../.."
n=$(ls "$TABLES_DIR"/analysis_sequences_chr*.parquet 2>/dev/null | wc -l)
[ "$n" -gt 0 ] || { echo "no feature tables in $TABLES_DIR" >&2; exit 1; }
echo "tables: $TABLES_DIR ($n files)   tag: $TAG   stages: $STAGES"

run() {  # run <log name> <command...>: echo the command, keep a log beside the results
    local log=$1; shift
    mkdir -p "$(dirname "$log")"
    echo; echo ">>> $*"
    "$@" 2>&1 | tee "$log"
}

for stage in $STAGES; do
    case $stage in
    m1p)
        out=$OUT_ROOT/m1p_xgb_fullgenome_$TAG
        run "$out/run.log" "$PYTHON" -u examples/meta_layer/m1/01_xgboost_baseline.py \
            --input-dir "$TABLES_DIR" --ablation --plot --output-dir "$out"
        ;;
    loo)
        out=$OUT_ROOT/m1p_modality_ablation_$TAG
        run "$out/run.log" "$PYTHON" -u examples/meta_layer/m1/03_modality_ablation.py \
            --input-dir "$TABLES_DIR" --output-dir "$out"
        ;;
    calibration)
        out=$OUT_ROOT/m1p_calibration_$TAG
        run "$out/run.log" "$PYTHON" -u examples/meta_layer/m1/02_calibration_analysis.py \
            --input-dir "$TABLES_DIR" --plot --output-dir "$out"
        ;;
    m3r)
        out=$OUT_ROOT/m3r_candidate_refiner_$TAG
        run "$out/build.log" "$PYTHON" -u examples/data_preparation/m3/11_build_candidate_labels.py \
            --confirmed-only --neg-ratio 3 --feature-dir "$TABLES_DIR" \
            --out "$out/candidate_labels.parquet"
        run "$out/train.log" "$PYTHON" -u examples/meta_layer/m3/03_train_candidate_refiner.py \
            --candidates "$out/candidate_labels.parquet" --output-dir "$out"
        run "$out/eval.log" "$PYTHON" -u examples/meta_layer/m3/04_evaluate_candidate_classifier.py \
            --model-dir "$out" --output-dir "$out" --feature-dir "$TABLES_DIR"
        ;;
    *)
        echo "unknown stage: $stage" >&2; exit 1
        ;;
    esac
done
echo; echo "done: $STAGES"
