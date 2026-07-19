#!/usr/bin/env bash
# 8 卡并行 closed-loop 仿真评测（3 task × 10 episode，login 节点提交）。
#
# Usage:
#   bash script/eval_dual_3tasks_8gpu_gs.sh
#   CKPT_PATH=.../step10000.ckpt bash script/eval_dual_3tasks_8gpu_gs.sh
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

LHL_REPO="${LHL_REPO:-/mnt/data/hongxin/haoyu/LHL-ActionImages-Dex}"
DUAL_CKPT_DEFAULT="${LHL_REPO}/outputs/robotwin2-dual-3tasks-aloha/h128_w128_f48_v2_bi_3t_aloha550/checkpoint-10000/step10000.ckpt"

TEST_NUM_PER_TASK="${TEST_NUM_PER_TASK:-10}"
POLICY_NAME="${POLICY_NAME:-TesserAct_Dual}"
export ROBOTWIN_EVAL_VIDEO_EXT="${ROBOTWIN_EVAL_VIDEO_EXT:-mp4}"
export ROBOTWIN_EVAL_VIDEO_WIDTH="${ROBOTWIN_EVAL_VIDEO_WIDTH:-320}"
export ROBOTWIN_EVAL_VIDEO_FPS="${ROBOTWIN_EVAL_VIDEO_FPS:-8}"
export ROBOTWIN_EVAL_VIDEO_CRF="${ROBOTWIN_EVAL_VIDEO_CRF:-28}"
CKPT_PATH="${CKPT_PATH:-${DUAL_CKPT_DEFAULT}}"
CKPT_SETTING="${CKPT_SETTING:-dual_3t_aloha_step10000}"

if [[ -z "${EVAL_CKPT_LABEL:-}" ]]; then
  if [[ -n "${CKPT_PATH}" ]]; then
    EVAL_CKPT_LABEL="$(basename "${CKPT_PATH}" .ckpt)"
  else
    EVAL_CKPT_LABEL="${CKPT_SETTING}"
  fi
fi

LOG_DIR="${LOG_DIR:-${REPO_ROOT}/eval_result/${POLICY_NAME}/${EVAL_CKPT_LABEL}}"
ROBOTWIN_GS_GPUS=8
ROBOTWIN_GS_PARTITION="${ROBOTWIN_GS_PARTITION:-rtx-mid}"
ROBOTWIN_GS_CPUS="${ROBOTWIN_GS_CPUS:-16}"
ROBOTWIN_GS_MEM="${ROBOTWIN_GS_MEM:-500G}"
ROBOTWIN_GS_TIME="${ROBOTWIN_GS_TIME:-8:00:00}"

mkdir -p "${LOG_DIR}"
MAIN_LOG="${LOG_DIR}/submit.log"

echo "[8gpu-gs] policy=${POLICY_NAME} ckpt=${EVAL_CKPT_LABEL} TEST_NUM_PER_TASK=${TEST_NUM_PER_TASK}" | tee "${MAIN_LOG}"
echo "[8gpu-gs] CKPT_PATH=${CKPT_PATH}" | tee -a "${MAIN_LOG}"
echo "[8gpu-gs] results -> ${LOG_DIR}" | tee -a "${MAIN_LOG}"

if [[ ! -f "${CKPT_PATH}" ]]; then
  echo "[fatal] ckpt not found: ${CKPT_PATH}" | tee -a "${MAIN_LOG}" >&2
  exit 2
fi

_run_inside() {
  set -eo pipefail
  cd "${REPO_ROOT}"
  export ROBOTWIN_SKIP_GS_SRUN=1
  export TEST_NUM_PER_TASK POLICY_NAME CKPT_PATH CKPT_SETTING EVAL_CKPT_LABEL LOG_DIR
  export MVVA_INFER_OFFLOAD="${MVVA_INFER_OFFLOAD:-0}"
  export ROBOTWIN_SKIP_RENDER_TEST="${ROBOTWIN_SKIP_RENDER_TEST:-1}"
  export ROBOTWIN_LOAD_MODEL_FIRST="${ROBOTWIN_LOAD_MODEL_FIRST:-0}"
  export ROBOTWIN_EVAL_VIDEO_EXT="${ROBOTWIN_EVAL_VIDEO_EXT:-mp4}"
  export ROBOTWIN_EVAL_VIDEO_WIDTH="${ROBOTWIN_EVAL_VIDEO_WIDTH:-320}"
  export ROBOTWIN_EVAL_VIDEO_FPS="${ROBOTWIN_EVAL_VIDEO_FPS:-8}"
  export ROBOTWIN_EVAL_VIDEO_CRF="${ROBOTWIN_EVAL_VIDEO_CRF:-28}"
  bash script/eval_dual_3tasks_8gpu_launch.sh
}

_visible_gpus="$(robotwin_visible_gpu_count)"
if robotwin_need_gs_srun || [[ "${_visible_gpus}" -lt "${ROBOTWIN_GS_GPUS}" ]]; then
  robotwin_gs_srun bash -lc "
set -eo pipefail
cd '${REPO_ROOT}'
export ROBOTWIN_SKIP_GS_SRUN=1
export TEST_NUM_PER_TASK='${TEST_NUM_PER_TASK}'
export POLICY_NAME='${POLICY_NAME}'
export CKPT_PATH='${CKPT_PATH}'
export CKPT_SETTING='${CKPT_SETTING}'
export EVAL_CKPT_LABEL='${EVAL_CKPT_LABEL}'
export LOG_DIR='${LOG_DIR}'
export MVVA_INFER_OFFLOAD='${MVVA_INFER_OFFLOAD:-0}'
export ROBOTWIN_SKIP_RENDER_TEST='${ROBOTWIN_SKIP_RENDER_TEST:-1}'
export ROBOTWIN_LOAD_MODEL_FIRST='${ROBOTWIN_LOAD_MODEL_FIRST:-0}'
export ROBOTWIN_EVAL_VIDEO_EXT='${ROBOTWIN_EVAL_VIDEO_EXT:-mp4}'
export ROBOTWIN_EVAL_VIDEO_WIDTH='${ROBOTWIN_EVAL_VIDEO_WIDTH:-320}'
export ROBOTWIN_EVAL_VIDEO_FPS='${ROBOTWIN_EVAL_VIDEO_FPS:-8}'
export ROBOTWIN_EVAL_VIDEO_CRF='${ROBOTWIN_EVAL_VIDEO_CRF:-28}'
bash script/eval_dual_3tasks_8gpu_launch.sh
" 2>&1 | tee -a "${MAIN_LOG}"
else
  echo "[8gpu-gs] already in GPU job — launch workers directly" | tee -a "${MAIN_LOG}"
  _run_inside 2>&1 | tee -a "${MAIN_LOG}"
fi

echo "[8gpu-gs] done. see ${LOG_DIR}/summary.md" | tee -a "${MAIN_LOG}"
