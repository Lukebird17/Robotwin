#!/usr/bin/env bash
# 3 卡并行 Dual closed-loop 仿真评测（每 task 1 卡，login 节点提交）。
#
# Usage:
#   bash script/eval_dual_3tasks_3gpu_gs.sh
#   CKPT_PATH=.../step30000.ckpt bash script/eval_dual_3tasks_3gpu_gs.sh
set -u

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

# Dual closed-loop eval: force resources BEFORE gs_context so we don't inherit
# its defaults (1 GPU / 2h). Callers may still override via env.
export ROBOTWIN_GS_TIME="${ROBOTWIN_GS_TIME:-12:00:00}"
export ROBOTWIN_GS_GPUS="${ROBOTWIN_GS_GPUS:-3}"
export ROBOTWIN_GS_MEM="${ROBOTWIN_GS_MEM:-256G}"
export ROBOTWIN_GS_CPUS="${ROBOTWIN_GS_CPUS:-16}"

# shellcheck disable=SC1091
source "${REPO_ROOT}/script/lib/gs_context.sh"

set +u
export SLURM_USER="${SLURM_USER:-}"
export SLURM_JOB_ID="${SLURM_JOB_ID:-}"
export GENESIS_IMAGE_VER="${GENESIS_IMAGE_VER:-1_24}"
_robotwin_ensure_gs_srun || true
set -u

LHL_REPO="${LHL_REPO:-/mnt/data/hongxin/haoyu/LHL-ActionImages-Dex}"
DUAL_CKPT_DEFAULT="${LHL_REPO}/outputs/robotwin2-dual-3tasks-aloha/h128_w128_f48_v2_bi_3t_aloha550/checkpoint-30000/step30000.ckpt"

TEST_NUM_PER_TASK="${TEST_NUM_PER_TASK:-10}"
POLICY_NAME="${POLICY_NAME:-TesserAct_Dual}"
export ROBOTWIN_EVAL_VIDEO_EXT="${ROBOTWIN_EVAL_VIDEO_EXT:-mp4}"
export ROBOTWIN_EVAL_VIDEO_WIDTH="${ROBOTWIN_EVAL_VIDEO_WIDTH:-320}"
export ROBOTWIN_EVAL_VIDEO_FPS="${ROBOTWIN_EVAL_VIDEO_FPS:-8}"
export ROBOTWIN_EVAL_VIDEO_CRF="${ROBOTWIN_EVAL_VIDEO_CRF:-28}"
CKPT_PATH="${CKPT_PATH:-${DUAL_CKPT_DEFAULT}}"
CKPT_SETTING="${CKPT_SETTING:-dual_3t_aloha_step30000}"
EVAL_CKPT_LABEL="${EVAL_CKPT_LABEL:-step30000}"
EVAL_CKPT_LABEL="${EVAL_CKPT_LABEL%.ckpt}"
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/eval_result/${POLICY_NAME}/${EVAL_CKPT_LABEL}}"

# Hard pin after gs_context: that file defaults GPUS=1 and would win if we only used :-.
export ROBOTWIN_GS_GPUS=3
export ROBOTWIN_GS_PARTITION="${ROBOTWIN_GS_PARTITION:-rtx-mid}"
export ROBOTWIN_GS_CPUS="${ROBOTWIN_GS_CPUS:-16}"
export ROBOTWIN_GS_MEM="${ROBOTWIN_GS_MEM:-256G}"
export ROBOTWIN_GS_TIME="${ROBOTWIN_GS_TIME:-12:00:00}"

mkdir -p "${LOG_DIR}"
MAIN_LOG="${LOG_DIR}/submit.log"

echo "[dual-3gpu-gs] TEST_NUM_PER_TASK=${TEST_NUM_PER_TASK} ckpt=${EVAL_CKPT_LABEL}" | tee "${MAIN_LOG}"
echo "[dual-3gpu-gs] CKPT_PATH=${CKPT_PATH}" | tee -a "${MAIN_LOG}"
echo "[dual-3gpu-gs] gpus=${ROBOTWIN_GS_GPUS} partition=${ROBOTWIN_GS_PARTITION} cpus=${ROBOTWIN_GS_CPUS} mem=${ROBOTWIN_GS_MEM} time=${ROBOTWIN_GS_TIME}" | tee -a "${MAIN_LOG}"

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
  bash script/eval_dual_3tasks_3gpu_launch.sh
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
bash script/eval_dual_3tasks_3gpu_launch.sh
" 2>&1 | tee -a "${MAIN_LOG}"
else
  echo "[dual-3gpu-gs] already in GPU job — launch workers directly" | tee -a "${MAIN_LOG}"
  _run_inside 2>&1 | tee -a "${MAIN_LOG}"
fi

echo "[dual-3gpu-gs] done. see ${LOG_DIR}/summary.md" | tee -a "${MAIN_LOG}"
