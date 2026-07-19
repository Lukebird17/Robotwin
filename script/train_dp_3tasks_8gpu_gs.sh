#!/usr/bin/env bash
# 8 卡 job 内 3 task 并行训 DP（login 节点提交）。
#
#   bash script/train_dp_3tasks_8gpu_gs.sh
#   SKIP_PROCESS=1 bash script/train_dp_3tasks_8gpu_gs.sh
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
export SKIP_DONE="${SKIP_DONE:-1}"
export DP_FRESH_TRAIN="${DP_FRESH_TRAIN:-1}"
export DP_NUM_EPOCHS="${DP_NUM_EPOCHS:-220}"
export DP_CHECKPOINT_EVERY="${DP_CHECKPOINT_EVERY:-120}"
export MILESTONE_CKPT="${MILESTONE_CKPT:-step100000}"
export DUAL_MILESTONE_STEPS="${DUAL_MILESTONE_STEPS:-10000,20000,30000,40000,50000,60000,70000,80000,90000,100000}"
export DP_DUAL_ALIGN_MODE="${DP_DUAL_ALIGN_MODE:-grad_steps}"
export DP_GRAD_MILESTONE_SAVE="${DP_GRAD_MILESTONE_SAVE:-1}"
export TASKS="${TASKS:-move_playingcard_away place_object_stand turn_switch}"
export WANDB_MODE="${WANDB_MODE:-offline}"

ROBOTWIN_GS_GPUS=8
ROBOTWIN_GS_PARTITION="${ROBOTWIN_GS_PARTITION:-rtx-mid}"
ROBOTWIN_GS_CPUS="${ROBOTWIN_GS_CPUS:-16}"
ROBOTWIN_GS_MEM="${ROBOTWIN_GS_MEM:-500G}"

LOG_DIR="${LOG_DIR:-${REPO_ROOT}/outputs/dp_3tasks_aloha_550/logs}"
BATCH_TAG="${BATCH_TAG:-train8g_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${LOG_DIR}"
MAIN_LOG="${LOG_DIR}/${BATCH_TAG}_submit.log"

echo "[dp-8gpu-gs] batch=${BATCH_TAG} time=${ROBOTWIN_GS_TIME}" | tee "${MAIN_LOG}"
echo "[dp-8gpu-gs] milestones=${DUAL_MILESTONE_STEPS} target=${MILESTONE_CKPT} epochs=${DP_NUM_EPOCHS}" | tee -a "${MAIN_LOG}"
echo "[dp-8gpu-gs] 3 tasks parallel on GPU 0/1/2 (8-GPU job)" | tee -a "${MAIN_LOG}"

_inner="set -eo pipefail
cd '${REPO_ROOT}'
export ROBOTWIN_SKIP_GS_SRUN=1
export EXPERT_DATA_NUM='${EXPERT_DATA_NUM}' TASK_CONFIG='${TASK_CONFIG}'
export ACTION_DIM='${ACTION_DIM}' SEED='${SEED}'
export SKIP_PROCESS='${SKIP_PROCESS}' SKIP_DONE='${SKIP_DONE}'
export DP_FRESH_TRAIN='${DP_FRESH_TRAIN}' DP_NUM_EPOCHS='${DP_NUM_EPOCHS}'
export DP_CHECKPOINT_EVERY='${DP_CHECKPOINT_EVERY}' MILESTONE_CKPT='${MILESTONE_CKPT}'
export DUAL_MILESTONE_STEPS='${DUAL_MILESTONE_STEPS}'
export DP_DUAL_ALIGN_MODE='${DP_DUAL_ALIGN_MODE}' DP_GRAD_MILESTONE_SAVE='${DP_GRAD_MILESTONE_SAVE}'
export TASKS='${TASKS}' WANDB_MODE='${WANDB_MODE}'
export LOG_DIR='${LOG_DIR}' BATCH_TAG='${BATCH_TAG}'
bash script/train_dp_3tasks_8gpu_launch.sh"

if robotwin_need_gs_srun; then
  robotwin_gs_srun bash -lc "${_inner}" 2>&1 | tee -a "${MAIN_LOG}"
else
  export ROBOTWIN_SKIP_GS_SRUN=1
  eval "${_inner}" 2>&1 | tee -a "${MAIN_LOG}"
fi

echo "[dp-8gpu-gs] done. logs -> ${LOG_DIR}/${BATCH_TAG}_g*" | tee -a "${MAIN_LOG}"
