#!/bin/bash
# ============================================================================
# PCVRHyFormer 全流程调度脚本
# ============================================================================
set -euo pipefail

echo "=========================================="
echo "PCVRHyFormer Training Pipeline"
echo "Started at: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=========================================="

# ---------------------------------------------------------------------------
# 项目根目录
# ---------------------------------------------------------------------------
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

# ---------------------------------------------------------------------------
# ns_tokenizer_type 配置
# rankmixer: 基于 RankMixer 的 token 混合策略 (推荐)
# group:     基于特征组的分组 token 化策略
# ---------------------------------------------------------------------------
export ns_tokenizer_type="${ns_tokenizer_type:-rankmixer}"

# ---------------------------------------------------------------------------
# 数据与检查点路径 (可通过环境变量覆盖)
# ---------------------------------------------------------------------------
export TRAIN_DATA_PATH="${TRAIN_DATA_PATH:-${PROJECT_ROOT}/data/train.parquet}"
export TRAIN_CKPT_PATH="${TRAIN_CKPT_PATH:-${PROJECT_ROOT}/checkpoints}"
export TRAIN_TF_EVENTS_PATH="${TRAIN_TF_EVENTS_PATH:-${PROJECT_ROOT}/tf_logs}"
export EVAL_DATA_PATH="${EVAL_DATA_PATH:-${PROJECT_ROOT}/data/eval.parquet}"
export EVAL_RESULT_PATH="${EVAL_RESULT_PATH:-${PROJECT_ROOT}/results/predictions.txt}"

# ---------------------------------------------------------------------------
# 创建必要目录
# ---------------------------------------------------------------------------
mkdir -p "${TRAIN_CKPT_PATH}" "${TRAIN_TF_EVENTS_PATH}" "$(dirname "${EVAL_RESULT_PATH}")"

echo "ns_tokenizer_type  = ${ns_tokenizer_type}"
echo "TRAIN_DATA_PATH    = ${TRAIN_DATA_PATH}"
echo "TRAIN_CKPT_PATH    = ${TRAIN_CKPT_PATH}"
echo "TRAIN_TF_EVENTS_PATH = ${TRAIN_TF_EVENTS_PATH}"
echo "EVAL_DATA_PATH     = ${EVAL_DATA_PATH}"
echo "EVAL_RESULT_PATH   = ${EVAL_RESULT_PATH}"

# ---------------------------------------------------------------------------
# Python 环境检查
# ---------------------------------------------------------------------------
PYTHON="${PYTHON:-python}"
echo "Python executable: ${PYTHON}"
${PYTHON} --version

# ---------------------------------------------------------------------------
# 启动训练
# ---------------------------------------------------------------------------
echo ""
echo "Launching train.py ..."
${PYTHON} "${PROJECT_ROOT}/train.py"

echo ""
echo "=========================================="
echo "Pipeline finished at: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=========================================="
