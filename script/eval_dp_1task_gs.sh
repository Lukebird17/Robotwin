#!/usr/bin/env bash
# 单 task DP closed-loop 评测（1 GPU，login 节点提交）。
#
# Usage:
#   bash script/eval_dp_1task_gs.sh move_playingcard_away
#   TEST_NUM=10 bash script/eval_dp_1task_gs.sh move_playingcard_away
set -u

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

# shellcheck disable=SC1091
source "${REPO_ROOT}/script/lib/gs_context.sh"

TASK_NAME="${1:?task_name (e.g. move_playingcard_away)}"
TEST_NUM="${TEST_NUM:-10}"
TASK_CONFIG="${TASK_CONFIG:-demo_clean}"
CKPT_SETTING="${CKPT_SETTING:-demo_aloha_550}"
EXPERT_DATA_NUM="${EXPERT_DATA_NUM:-550}"
SEED="${SEED:-0}"
CHECKPOINT_NUM="${CHECKPOINT_NUM:-step10000}"
GPU_ID="${GPU_ID:-0}"
EVAL_BATCH_TAG="${EVAL_BATCH_TAG:-dp1_${TASK_NAME}_$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/eval_result/${EVAL_BATCH_TAG}}"

ROBOTWIN_GS_GPUS=1
ROBOTWIN_GS_PARTITION="${ROBOTWIN_GS_PARTITION:-rtx-mid}"
ROBOTWIN_GS_CPUS="${ROBOTWIN_GS_CPUS:-16}"
ROBOTWIN_GS_MEM="${ROBOTWIN_GS_MEM:-128G}"
ROBOTWIN_GS_TIME="${ROBOTWIN_GS_TIME:-2:00:00}"

mkdir -p "${LOG_DIR}"
MAIN_LOG="${LOG_DIR}/submit.log"

echo "[dp-1gpu-gs] task=${TASK_NAME} TEST_NUM=${TEST_NUM} ckpt=${CHECKPOINT_NUM}" | tee "${MAIN_LOG}"

_inner="set -eo pipefail
cd '${REPO_ROOT}'
export ROBOTWIN_SKIP_GS_SRUN=1
export TEST_NUM='${TEST_NUM}'
export CHECKPOINT_NUM='${CHECKPOINT_NUM}'
export ST_SEED_START='100000'
export EVAL_RUN_TAG='${EVAL_BATCH_TAG}'
export MVVA_INFER_OFFLOAD=0
export ROBOTWIN_SKIP_RENDER_TEST=1
export ROBOTWIN_LOAD_MODEL_FIRST=0
bash policy/DP/eval.sh '${TASK_NAME}' '${TASK_CONFIG}' '${CKPT_SETTING}' '${EXPERT_DATA_NUM}' '${SEED}' '${GPU_ID}'"

if robotwin_need_gs_srun; then
  robotwin_gs_srun bash -lc "${_inner}" 2>&1 | tee -a "${MAIN_LOG}"
else
  export ROBOTWIN_SKIP_GS_SRUN=1
  eval "${_inner}" 2>&1 | tee -a "${MAIN_LOG}"
fi

echo "[dp-1gpu-gs] done. results under eval_result/${TASK_NAME}/DP/${TASK_CONFIG}/${CKPT_SETTING}/" | tee -a "${MAIN_LOG}"
