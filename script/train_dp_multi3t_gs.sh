#!/usr/bin/env bash
# Submit Dual-aligned multi-task DP training (1 GPU, single merged model).
#
#   bash script/train_dp_multi3t_gs.sh
#   DP_FRESH_TRAIN=1 bash script/train_dp_multi3t_gs.sh
set -u

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

export ROBOTWIN_GS_TIME="${ROBOTWIN_GS_TIME:-24:00:00}"

# shellcheck disable=SC1091
source "${REPO_ROOT}/script/lib/gs_context.sh"

set +u
export SLURM_USER="${SLURM_USER:-}"
export SLURM_JOB_ID="${SLURM_JOB_ID:-}"
export GENESIS_IMAGE_VER="${GENESIS_IMAGE_VER:-1_24}"
_robotwin_ensure_gs_srun || true
set -u

export EXPERT_DATA_NUM="${EXPERT_DATA_NUM:-550}"
export TASK_CONFIG="${TASK_CONFIG:-demo_aloha_550}"
export ACTION_DIM="${ACTION_DIM:-14}"
export SEED="${SEED:-0}"
export SKIP_PROCESS="${SKIP_PROCESS:-1}"
export DP_FRESH_TRAIN="${DP_FRESH_TRAIN:-0}"
export DP_NUM_EPOCHS="${DP_NUM_EPOCHS:-5}"
export DP_CHECKPOINT_EVERY="${DP_CHECKPOINT_EVERY:-120}"
export DP_BATCH_SIZE="${DP_BATCH_SIZE:-128}"
export DP_MAX_TRAIN_STEPS="${DP_MAX_TRAIN_STEPS:-3000}"
export DP_LR="${DP_LR:-1e-5}"
export MILESTONE_CKPT="${MILESTONE_CKPT:-step3000}"
# Loose ckpt policy: keep only a few aligned milestones (not every 500).
export DUAL_MILESTONE_STEPS="${DUAL_MILESTONE_STEPS:-1000,2000,3000}"
export DP_DUAL_ALIGN_MODE="${DP_DUAL_ALIGN_MODE:-grad_steps}"
export DP_GRAD_MILESTONE_SAVE="${DP_GRAD_MILESTONE_SAVE:-1}"
export TASKS="${TASKS:-move_playingcard_away place_object_stand turn_switch}"

# W&B: reuse the SAME account/key as dual (sourced from LHL wandb_online.env),
# but log DP into its own project so runs stay comparable under one entity.
LHL_REPO="${LHL_REPO:-/mnt/data/hongxin/haoyu/LHL-ActionImages-Dex}"
_DUAL_WANDB_ENV="${DUAL_WANDB_ENV:-${LHL_REPO}/scripts/config/wandb_online.env}"
if [[ -f "${_DUAL_WANDB_ENV}" ]]; then
  # shellcheck disable=SC1090
  set -a && source "${_DUAL_WANDB_ENV}" && set +a
fi
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_DISABLED="${WANDB_DISABLED:-0}"
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_ENTITY="${WANDB_ENTITY:-}"
# DP goes to its own project (dual uses actionimages-dual-fw).
export WANDB_PROJECT="${DP_WANDB_PROJECT:-actionimages-dp-multi3t}"
export WANDB_RUN_NAME="${WANDB_RUN_NAME:-dp_multi3t_bs${DP_BATCH_SIZE}_$(date +%Y%m%d_%H%M%S)}"
export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-dp-multi3t}"

ROBOTWIN_GS_GPUS=1
ROBOTWIN_GS_PARTITION="${ROBOTWIN_GS_PARTITION:-rtx-mid}"
# 3-camera 384x384 zarr loads fully into RAM (~258GB train, ~400GB merge peak).
ROBOTWIN_GS_CPUS="${ROBOTWIN_GS_CPUS:-32}"
ROBOTWIN_GS_MEM="${ROBOTWIN_GS_MEM:-768G}"

LOG_DIR="${LOG_DIR:-${REPO_ROOT}/outputs/dp_multi3t_aloha550/logs}"
BATCH_TAG="${BATCH_TAG:-gs_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${LOG_DIR}"
MAIN_LOG="${LOG_DIR}/${BATCH_TAG}_submit.log"

echo "[dp-multi3t-gs] batch=${BATCH_TAG} time=${ROBOTWIN_GS_TIME}" | tee "${MAIN_LOG}"
echo "[dp-multi3t-gs] Dual-aligned: 1 model, batch=${DP_BATCH_SIZE}, lr=${DP_LR}" | tee -a "${MAIN_LOG}"

_inner="set -eo pipefail
cd '${REPO_ROOT}'
export ROBOTWIN_SKIP_GS_SRUN=1
export EXPERT_DATA_NUM='${EXPERT_DATA_NUM}' TASK_CONFIG='${TASK_CONFIG}'
export ACTION_DIM='${ACTION_DIM}' SEED='${SEED}' SKIP_PROCESS='${SKIP_PROCESS}'
export DP_FRESH_TRAIN='${DP_FRESH_TRAIN}' DP_NUM_EPOCHS='${DP_NUM_EPOCHS}'
export DP_RESUME='${DP_RESUME:-True}' DP_RESUME_CKPT='${DP_RESUME_CKPT:-}'
export DP_CHECKPOINT_EVERY='${DP_CHECKPOINT_EVERY}' DP_BATCH_SIZE='${DP_BATCH_SIZE}' DP_LR='${DP_LR}'
export DP_MAX_TRAIN_STEPS='${DP_MAX_TRAIN_STEPS}'
export MILESTONE_CKPT='${MILESTONE_CKPT}' DUAL_MILESTONE_STEPS='${DUAL_MILESTONE_STEPS}'
export DP_DUAL_ALIGN_MODE='${DP_DUAL_ALIGN_MODE}' DP_GRAD_MILESTONE_SAVE='${DP_GRAD_MILESTONE_SAVE}'
export TASKS='${TASKS}' WANDB_MODE='${WANDB_MODE}' BATCH_TAG='${BATCH_TAG}'
export WANDB_DISABLED='${WANDB_DISABLED}' WANDB_API_KEY='${WANDB_API_KEY}' WANDB_ENTITY='${WANDB_ENTITY}'
export WANDB_PROJECT='${WANDB_PROJECT}' WANDB_RUN_NAME='${WANDB_RUN_NAME}' WANDB_RUN_GROUP='${WANDB_RUN_GROUP}'
export LOG_DIR='${LOG_DIR}'
bash script/train_dp_multi3t_launch.sh"

if robotwin_need_gs_srun; then
  robotwin_gs_srun bash -lc "${_inner}" 2>&1 | tee -a "${MAIN_LOG}"
else
  export ROBOTWIN_SKIP_GS_SRUN=1
  eval "${_inner}" 2>&1 | tee -a "${MAIN_LOG}"
fi

echo "[dp-multi3t-gs] done. logs -> ${LOG_DIR}/${BATCH_TAG}.log" | tee -a "${MAIN_LOG}"
