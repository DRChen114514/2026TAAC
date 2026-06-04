#!/usr/bin/env bash
# =============================================================================
# ESMM+NISE CVR Pipeline — one-stop launcher
# Usage:
#   bash run.sh              # single model (default)
#   bash run.sh ensemble     # multi-model ensemble for 0.92 AUC target
#   bash run.sh distill      # knowledge-distillation mode
# =============================================================================
set -euo pipefail

# Resolve script directory
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

# ---- paths (override by exporting before invoking) ----
export TRAIN_DATA_PATH="${TRAIN_DATA_PATH:-${ROOT}/data}"
export TRAIN_CKPT_PATH="${TRAIN_CKPT_PATH:-${ROOT}/checkpoints}"
export MODEL_OUTPUT_PATH="${MODEL_OUTPUT_PATH:-${ROOT}/models/final_model.pt}"
export TEST_DATA_PATH="${TEST_DATA_PATH:-${ROOT}/data/test.npz}"
export EVAL_RESULT_PATH="${EVAL_RESULT_PATH:-${ROOT}/predictions.json}"
export NP_GROUPS_PATH="${NP_GROUPS_PATH:-${ROOT}/np_groups.json}"

# ---- mode ----
MODE="${1:-single}"
export TRAIN_MODE="$MODE"

echo "============================================"
echo "  ESMM+NISE CVR Pipeline"
echo "  Mode      : $MODE"
echo "  Data      : $TRAIN_DATA_PATH"
echo "  Checkpoint: $TRAIN_CKPT_PATH"
echo "  Model out : $MODEL_OUTPUT_PATH"
echo "  Preds out : $EVAL_RESULT_PATH"
echo "============================================"

# ---- create directories ----
mkdir -p "$TRAIN_CKPT_PATH"
mkdir -p "$(dirname "$MODEL_OUTPUT_PATH")"
mkdir -p "$(dirname "$EVAL_RESULT_PATH")"

# ---- training ----
echo "[run.sh] Starting training …"
python train.py
echo "[run.sh] Training done."

# ---- inference ----
echo "[run.sh] Starting inference …"
python infer.py
echo "[run.sh] Inference done.  Predictions → $EVAL_RESULT_PATH"
