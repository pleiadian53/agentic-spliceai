#!/usr/bin/env bash
# Recompute the base_scores columns of existing feature tables.
#
# The neighbour columns of base_scores describe the nucleotides next to a
# position, so they are computed from the raw per-position predictions and
# not from the sampled tables. This script refreshes those columns in place:
# every row and every other column stays as it is. Tables built before
# base_scores ran ahead of position sampling need it once.
#
# Usage (from the repository root):
#   bash examples/features/ops_refresh_base_scores.sh
#   BACKUP_DIR=/path/to/copy bash examples/features/ops_refresh_base_scores.sh
#
# Environment:
#   PYTHON        interpreter to use                       (default: python)
#   MODEL         base model whose tables are refreshed    (default: openspliceai)
#   CONFIG_NAME   feature profile                          (default: full_stack)
#   CHROMOSOMES   chromosomes, space separated, or "all"   (default: all)
#   TABLES_DIR    feature tables                           (default: from the model registry)
#   INPUT_DIR     raw predictions                          (default: from the model registry)
#   BACKUP_DIR    where to copy the tables first           (default: no copy)
#
# No GPU is needed. Memory follows the largest chromosome: all 24 chromosomes took
# 24 minutes and peaked at 29 GB (file cache included) on a machine with a 50 GB limit.
set -euo pipefail

PYTHON=${PYTHON:-python}
MODEL=${MODEL:-openspliceai}
CONFIG_NAME=${CONFIG_NAME:-full_stack}
CHROMOSOMES=${CHROMOSOMES:-all}

EVAL_DIR=$("$PYTHON" -c "
from agentic_spliceai.splice_engine.resources import get_model_resources
print(get_model_resources('$MODEL').get_registry().get_base_model_eval_dir('$MODEL'))
" | tail -1)
TABLES_DIR=${TABLES_DIR:-$EVAL_DIR/analysis_sequences}
INPUT_DIR=${INPUT_DIR:-$EVAL_DIR/precomputed}

echo "Tables:      $TABLES_DIR"
echo "Predictions: $INPUT_DIR"

if [ -n "${BACKUP_DIR:-}" ]; then
    if [ -e "$BACKUP_DIR" ]; then
        echo "Backup directory already exists, not overwriting: $BACKUP_DIR" >&2
        exit 1
    fi
    mkdir -p "$BACKUP_DIR"
    cp -p "$TABLES_DIR"/analysis_sequences_*.parquet "$BACKUP_DIR"/
    echo "Copied the current tables to $BACKUP_DIR"
fi

# shellcheck disable=SC2086
"$PYTHON" -u examples/features/06_multimodal_genome_workflow.py \
    --config-name "$CONFIG_NAME" \
    --model "$MODEL" \
    --chromosomes $CHROMOSOMES \
    --input-dir "$INPUT_DIR" \
    --output-dir "$TABLES_DIR" \
    --refresh base_scores
