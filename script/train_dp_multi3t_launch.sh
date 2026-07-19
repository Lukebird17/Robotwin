#!/usr/bin/env bash
# Launch Dual-aligned multi-task DP training on a GPU node (1 model, batch=64).
set -eo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

# shellcheck disable=SC1091
source "${REPO_ROOT}/script/lib/gs_context.sh"
# shellcheck disable=SC1091
source "${REPO_ROOT}/script/lib/dp_train_setup.sh"

EXPERT_DATA_NUM="${EXPERT_DATA_NUM:-550}"
TASK_CONFIG="${TASK_CONFIG:-demo_aloha_550}"
ACTION_DIM="${ACTION_DIM:-14}"
SEED="${SEED:-0}"
SKIP_PROCESS="${SKIP_PROCESS:-1}"
DP_FRESH_TRAIN="${DP_FRESH_TRAIN:-0}"
DP_NUM_EPOCHS="${DP_NUM_EPOCHS:-5}"
DP_CHECKPOINT_EVERY="${DP_CHECKPOINT_EVERY:-120}"
DP_BATCH_SIZE="${DP_BATCH_SIZE:-128}"
DP_MAX_TRAIN_STEPS="${DP_MAX_TRAIN_STEPS:-3000}"
DP_LR="${DP_LR:-1e-5}"
MILESTONE_CKPT="${MILESTONE_CKPT:-step3000}"
DUAL_MILESTONE_STEPS="${DUAL_MILESTONE_STEPS:-500,1000,1500,2000,2500,3000}"
DP_DUAL_ALIGN_MODE="${DP_DUAL_ALIGN_MODE:-grad_steps}"
DP_GRAD_MILESTONE_SAVE="${DP_GRAD_MILESTONE_SAVE:-1}"
GPU_ID="${GPU_ID:-0}"
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/outputs/dp_multi3t_aloha550/logs}"
BATCH_TAG="${BATCH_TAG:-multi3t_$(date +%Y%m%d_%H%M%S)}"
TASKS="${TASKS:-move_playingcard_away place_object_stand turn_switch}"
WANDB_MODE="${WANDB_MODE:-offline}"

mkdir -p "${LOG_DIR}"
MAIN_LOG="${LOG_DIR}/${BATCH_TAG}.log"

MULTI_STEM="$(python3 - <<PY
import os, sys
sys.path.insert(0, "${REPO_ROOT}/script")
from dp_multi_paths import multi_zarr_stem, parse_tasks
tasks = parse_tasks("${TASKS}")
print(multi_zarr_stem("${TASK_CONFIG}", int("${EXPERT_DATA_NUM}"), num_tasks=len(tasks)))
PY
)"
CKPT_DIR="${REPO_ROOT}/policy/DP/checkpoints/${MULTI_STEM}-${SEED}"
MILESTONE_PATH="${CKPT_DIR}/${MILESTONE_CKPT}.ckpt"

if [[ "${DP_FRESH_TRAIN}" != "1" && -f "${MILESTONE_PATH}" ]]; then
  echo "[dp-multi3t-launch] already done: ${MILESTONE_PATH}"
  exit 0
fi

echo "[dp-multi3t-launch] batch=${BATCH_TAG} zarr_stem=${MULTI_STEM}" | tee "${MAIN_LOG}"
echo "[dp-multi3t-launch] batch_size=${DP_BATCH_SIZE} lr=${DP_LR} epochs=${DP_NUM_EPOCHS}" | tee -a "${MAIN_LOG}"
echo "[dp-multi3t-launch] milestones=${DUAL_MILESTONE_STEPS} target=${MILESTONE_CKPT}" | tee -a "${MAIN_LOG}"

robotwin_require_gpu_count 1
nvidia-smi -L || true

export REPO_ROOT TASK_CONFIG EXPERT_DATA_NUM ACTION_DIM SEED TASKS SKIP_PROCESS
export DP_FRESH_TRAIN DP_NUM_EPOCHS DP_CHECKPOINT_EVERY DP_BATCH_SIZE DP_LR WANDB_MODE
export DP_RESUME DP_RESUME_CKPT
export DP_MAX_TRAIN_STEPS
export WANDB_DISABLED WANDB_API_KEY WANDB_ENTITY WANDB_PROJECT WANDB_RUN_NAME WANDB_RUN_GROUP
export DUAL_MILESTONE_STEPS DP_DUAL_ALIGN_MODE DP_GRAD_MILESTONE_SAVE GPU_ID
export DP_MULTI_TASK=1

bash "${REPO_ROOT}/script/setup_dp_multi3t_data.sh" 2>&1 | tee -a "${MAIN_LOG}"

cd "${REPO_ROOT}/policy/DP"
bash train_multi.sh 2>&1 | tee -a "${MAIN_LOG}"

echo "[dp-multi3t-launch] done. ckpt_dir=${CKPT_DIR}" | tee -a "${MAIN_LOG}"
