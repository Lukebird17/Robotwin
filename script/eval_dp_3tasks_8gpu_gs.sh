#!/usr/bin/env bash
# 8 卡并行 DP closed-loop 仿真评测（login 节点提交）。
#
# Usage:
#   bash script/eval_dp_3tasks_8gpu_gs.sh
#   TEST_NUM_PER_TASK=10 bash script/eval_dp_3tasks_8gpu_gs.sh
#   TASKS="move_playingcard_away" bash script/eval_dp_3tasks_8gpu_gs.sh   # 仅评已有 ckpt 的 task
#
# 等价资源:
#   gs-srun --gpus-per-node=8 --partition=rtx-mid --cpus-per-task=16 --mem=500G
set -u

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

# shellcheck disable=SC1091
source "${REPO_ROOT}/script/lib/gs_context.sh"

set +u
export SLURM_USER="${SLURM_USER:-}"
export SLURM_JOB_ID="${SLURM_JOB_ID:-}"
export GENESIS_IMAGE_VER="${GENESIS_IMAGE_VER:-1_24}"
_robotwin_ensure_gs_srun || true
set -u

TEST_NUM_PER_TASK="${TEST_NUM_PER_TASK:-10}"
EVAL_BATCH_TAG="${EVAL_BATCH_TAG:-dp_${TEST_NUM_PER_TASK}ep_$(date +%Y%m%d_%H%M%S)}"
DP_MULTI_TASK="${DP_MULTI_TASK:-1}"
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/eval_result/${EVAL_BATCH_TAG}}"
# Do not inherit TASKS from training jobs (e.g. TASKS=turn_switch).
if [[ -z "${TASKS+x}" ]]; then
  TASKS="move_playingcard_away place_object_stand turn_switch"
fi
TASK_CONFIG="${TASK_CONFIG:-demo_clean}"
CKPT_SETTING="${CKPT_SETTING:-demo_aloha_550}"
EXPERT_DATA_NUM="${EXPERT_DATA_NUM:-550}"
SEED="${SEED:-0}"
CHECKPOINT_NUM="${CHECKPOINT_NUM:-step10000}"
SKIP_MISSING_CKPT="${SKIP_MISSING_CKPT:-1}"

ROBOTWIN_GS_GPUS=8
ROBOTWIN_GS_PARTITION="${ROBOTWIN_GS_PARTITION:-rtx-mid}"
ROBOTWIN_GS_CPUS="${ROBOTWIN_GS_CPUS:-16}"
ROBOTWIN_GS_MEM="${ROBOTWIN_GS_MEM:-500G}"
ROBOTWIN_GS_TIME="${ROBOTWIN_GS_TIME:-8:00:00}"

mkdir -p "${LOG_DIR}"
MAIN_LOG="${LOG_DIR}/submit.log"

echo "[dp-8gpu-gs] batch=${EVAL_BATCH_TAG} TEST_NUM_PER_TASK=${TEST_NUM_PER_TASK}" | tee "${MAIN_LOG}"
echo "[dp-8gpu-gs] DP_MULTI_TASK=${DP_MULTI_TASK} tasks=${TASKS} ckpt_setting=${CKPT_SETTING} checkpoint_num=${CHECKPOINT_NUM}" | tee -a "${MAIN_LOG}"
echo "[dp-8gpu-gs] gpus=${ROBOTWIN_GS_GPUS} partition=${ROBOTWIN_GS_PARTITION} cpus=${ROBOTWIN_GS_CPUS} mem=${ROBOTWIN_GS_MEM} time=${ROBOTWIN_GS_TIME}" | tee -a "${MAIN_LOG}"

_run_inside() {
  set -eo pipefail
  cd "${REPO_ROOT}"
  export ROBOTWIN_SKIP_GS_SRUN=1
  export TEST_NUM_PER_TASK="${TEST_NUM_PER_TASK}"
  export EVAL_BATCH_TAG="${EVAL_BATCH_TAG}"
  export LOG_DIR="${LOG_DIR}"
  export TASKS="${TASKS}"
  export TASK_CONFIG="${TASK_CONFIG}"
  export CKPT_SETTING="${CKPT_SETTING}"
  export EXPERT_DATA_NUM="${EXPERT_DATA_NUM}"
  export SEED="${SEED}"
  export CHECKPOINT_NUM="${CHECKPOINT_NUM}"
  export SKIP_MISSING_CKPT="${SKIP_MISSING_CKPT}"
  export DP_MULTI_TASK="${DP_MULTI_TASK}"
  bash script/eval_dp_3tasks_8gpu_launch.sh
}

_visible_gpus="$(robotwin_visible_gpu_count)"
if robotwin_need_gs_srun || [[ "${_visible_gpus}" -lt "${ROBOTWIN_GS_GPUS}" ]]; then
  if [[ "${_visible_gpus}" -gt 0 && "${_visible_gpus}" -lt "${ROBOTWIN_GS_GPUS}" ]]; then
    echo "[dp-8gpu-gs] only ${_visible_gpus} GPU(s) in current session — submitting fresh ${ROBOTWIN_GS_GPUS}-GPU job via gs-srun" | tee -a "${MAIN_LOG}"
  fi
  robotwin_gs_srun bash -lc "
set -eo pipefail
cd '${REPO_ROOT}'
export ROBOTWIN_SKIP_GS_SRUN=1
export TEST_NUM_PER_TASK='${TEST_NUM_PER_TASK}'
export EVAL_BATCH_TAG='${EVAL_BATCH_TAG}'
export LOG_DIR='${LOG_DIR}'
export TASKS='${TASKS}'
export TASK_CONFIG='${TASK_CONFIG}'
export CKPT_SETTING='${CKPT_SETTING}'
export EXPERT_DATA_NUM='${EXPERT_DATA_NUM}'
export SEED='${SEED}'
export CHECKPOINT_NUM='${CHECKPOINT_NUM}'
export SKIP_MISSING_CKPT='${SKIP_MISSING_CKPT}'
export DP_MULTI_TASK='${DP_MULTI_TASK}'
bash script/eval_dp_3tasks_8gpu_launch.sh
" 2>&1 | tee -a "${MAIN_LOG}"
else
  echo "[dp-8gpu-gs] already in GPU job — launch workers directly" | tee -a "${MAIN_LOG}"
  _run_inside 2>&1 | tee -a "${MAIN_LOG}"
fi

echo "[dp-8gpu-gs] done. see ${LOG_DIR}/summary.md" | tee -a "${MAIN_LOG}"
