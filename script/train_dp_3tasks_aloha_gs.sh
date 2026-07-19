#!/usr/bin/env bash
# Train DP baseline on 3 tasks, aloha 550 ep (gs-srun wrapper).
#
#   bash script/train_dp_3tasks_aloha_gs.sh
#   SKIP_PROCESS=1 bash script/train_dp_3tasks_aloha_gs.sh   # zarr already built
set -u

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

export ROBOTWIN_GS_TIME="${ROBOTWIN_GS_TIME:-24:00:00}"

# shellcheck disable=SC1091
source "${REPO_ROOT}/script/lib/gs_context.sh"

export SLURM_USER="${SLURM_USER:-}" SLURM_JOB_ID="${SLURM_JOB_ID:-}"
export GENESIS_IMAGE_VER="${GENESIS_IMAGE_VER:-1_24}"
_robotwin_ensure_gs_srun || true

export EXPERT_DATA_NUM="${EXPERT_DATA_NUM:-550}"
export TASK_CONFIG="${TASK_CONFIG:-demo_aloha_550}"
export ACTION_DIM="${ACTION_DIM:-14}"
export SEED="${SEED:-0}"
export GPU_ID="${GPU_ID:-0}"
export SKIP_PROCESS="${SKIP_PROCESS:-0}"
export TASKS="${TASKS:-move_playingcard_away place_object_stand turn_switch}"
export WANDB_MODE="${WANDB_MODE:-online}"

ROBOTWIN_GS_GPUS=1
ROBOTWIN_GS_PARTITION="${ROBOTWIN_GS_PARTITION:-rtx-mid}"
ROBOTWIN_GS_CPUS="${ROBOTWIN_GS_CPUS:-8}"
ROBOTWIN_GS_MEM="${ROBOTWIN_GS_MEM:-128G}"
# ROBOTWIN_GS_TIME set before gs_context.sh is sourced (default 24h).

LOG_DIR="${LOG_DIR:-${REPO_ROOT}/outputs/dp_3tasks_aloha_550/logs}"
mkdir -p "${LOG_DIR}"
MAIN_LOG="${LOG_DIR}/submit_$(date +%Y%m%d_%H%M%S).log"

_inner="set -eo pipefail
cd '${REPO_ROOT}'
export ROBOTWIN_SKIP_GS_SRUN=1
export EXPERT_DATA_NUM='${EXPERT_DATA_NUM}' TASK_CONFIG='${TASK_CONFIG}'
export ACTION_DIM='${ACTION_DIM}' SEED='${SEED}' GPU_ID='${GPU_ID}'
export SKIP_PROCESS='${SKIP_PROCESS}' WANDB_MODE='${WANDB_MODE}' TASKS='${TASKS}'
bash script/train_dp_3tasks_aloha.sh"

if robotwin_need_gs_srun; then
  echo "[dp-gs] 1 GPU, time=${ROBOTWIN_GS_TIME}" | tee "${MAIN_LOG}"
  robotwin_gs_srun bash -lc "${_inner}" 2>&1 | tee -a "${MAIN_LOG}"
else
  export ROBOTWIN_SKIP_GS_SRUN=1
  bash script/train_dp_3tasks_aloha.sh 2>&1 | tee "${MAIN_LOG}"
fi
