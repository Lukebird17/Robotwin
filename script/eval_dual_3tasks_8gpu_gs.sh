#!/usr/bin/env bash
# 8 卡并行 closed-loop 仿真评测（3 task × 10 episode，login 节点提交）。
#
# Usage:
#   bash script/eval_dual_3tasks_8gpu_gs.sh
#   TEST_NUM_PER_TASK=10 bash script/eval_dual_3tasks_8gpu_gs.sh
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
EVAL_BATCH_TAG="${EVAL_BATCH_TAG:-batch_$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/eval_result/${EVAL_BATCH_TAG}}"
# 本脚本固定 8 卡 job（勿被外部环境 ROBOTWIN_GS_GPUS=1 覆盖）
ROBOTWIN_GS_GPUS=8
ROBOTWIN_GS_PARTITION="${ROBOTWIN_GS_PARTITION:-rtx-mid}"
ROBOTWIN_GS_CPUS="${ROBOTWIN_GS_CPUS:-16}"
ROBOTWIN_GS_MEM="${ROBOTWIN_GS_MEM:-500G}"
ROBOTWIN_GS_TIME=8:00:00

mkdir -p "${LOG_DIR}"
MAIN_LOG="${LOG_DIR}/submit.log"

echo "[8gpu-gs] batch=${EVAL_BATCH_TAG} TEST_NUM_PER_TASK=${TEST_NUM_PER_TASK}" | tee "${MAIN_LOG}"
echo "[8gpu-gs] gpus=${ROBOTWIN_GS_GPUS} partition=${ROBOTWIN_GS_PARTITION} cpus=${ROBOTWIN_GS_CPUS} mem=${ROBOTWIN_GS_MEM} time=${ROBOTWIN_GS_TIME}" | tee -a "${MAIN_LOG}"

_run_inside() {
  set -eo pipefail
  cd "${REPO_ROOT}"
  export ROBOTWIN_SKIP_GS_SRUN=1
  export TEST_NUM_PER_TASK="${TEST_NUM_PER_TASK}"
  export EVAL_BATCH_TAG="${EVAL_BATCH_TAG}"
  export LOG_DIR="${LOG_DIR}"
  export MVVA_INFER_OFFLOAD="${MVVA_INFER_OFFLOAD:-0}"
  export ROBOTWIN_SKIP_RENDER_TEST="${ROBOTWIN_SKIP_RENDER_TEST:-1}"
  export ROBOTWIN_LOAD_MODEL_FIRST="${ROBOTWIN_LOAD_MODEL_FIRST:-0}"
  bash script/eval_dual_3tasks_8gpu_launch.sh
}

if robotwin_need_gs_srun; then
  robotwin_gs_srun bash -lc "
set -eo pipefail
cd '${REPO_ROOT}'
export ROBOTWIN_SKIP_GS_SRUN=1
export TEST_NUM_PER_TASK='${TEST_NUM_PER_TASK}'
export EVAL_BATCH_TAG='${EVAL_BATCH_TAG}'
export LOG_DIR='${LOG_DIR}'
export MVVA_INFER_OFFLOAD='${MVVA_INFER_OFFLOAD:-0}'
export ROBOTWIN_SKIP_RENDER_TEST='${ROBOTWIN_SKIP_RENDER_TEST:-1}'
export ROBOTWIN_LOAD_MODEL_FIRST='${ROBOTWIN_LOAD_MODEL_FIRST:-0}'
bash script/eval_dual_3tasks_8gpu_launch.sh
" 2>&1 | tee -a "${MAIN_LOG}"
else
  echo "[8gpu-gs] already in GPU job — launch workers directly" | tee -a "${MAIN_LOG}"
  _run_inside 2>&1 | tee -a "${MAIN_LOG}"
fi

echo "[8gpu-gs] done. see ${LOG_DIR}/summary.md" | tee -a "${MAIN_LOG}"
