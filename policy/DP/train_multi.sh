#!/usr/bin/env bash
# Dual-aligned multi-task DP training (single model, merged 3-task zarr).
#
# Matches Dual 3t setup:
#   - one model on mixed 3 tasks
#   - global batch = 64  (batch_size=64, single GPU)
#   - lr = 1e-5
#   - grad-step milestones: step10000,20000,... via DP_GRAD_MILESTONE_SAVE
#
# Usage (inside GPU node, from RoboTwin/policy/DP):
#   bash train_multi.sh
#   DP_FRESH_TRAIN=1 bash train_multi.sh
set -eo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DP_DIR="${REPO_ROOT}/policy/DP"
cd "${DP_DIR}"

TASK_CONFIG="${TASK_CONFIG:-demo_aloha_550}"
EXPERT_DATA_NUM="${EXPERT_DATA_NUM:-550}"
SEED="${SEED:-0}"
ACTION_DIM="${ACTION_DIM:-14}"
GPU_ID="${GPU_ID:-0}"
TASKS="${TASKS:-move_playingcard_away place_object_stand turn_switch}"

DP_BATCH_SIZE="${DP_BATCH_SIZE:-128}"
DP_LR="${DP_LR:-1e-5}"
DP_NUM_EPOCHS="${DP_NUM_EPOCHS:-5}"
DP_CHECKPOINT_EVERY="${DP_CHECKPOINT_EVERY:-120}"
# Hard cap on optimizer steps (dual-aligned). Empty = no cap (epoch-bound).
DP_MAX_TRAIN_STEPS="${DP_MAX_TRAIN_STEPS:-3000}"
DP_RESUME="${DP_RESUME:-True}"
WANDB_MODE="${WANDB_MODE:-offline}"
WANDB_PROJECT="${WANDB_PROJECT:-actionimages-dp-multi3t}"
WANDB_RUN_NAME="${WANDB_RUN_NAME:-dp_multi3t_bs${DP_BATCH_SIZE}_$(date +%Y%m%d_%H%M%S)}"
WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-dp-multi3t}"

if [[ "${DP_FRESH_TRAIN:-0}" == "1" ]]; then
  DP_RESUME=False
fi

export DP_DUAL_ALIGN_MODE="${DP_DUAL_ALIGN_MODE:-grad_steps}"
export DP_GRAD_MILESTONE_SAVE="${DP_GRAD_MILESTONE_SAVE:-1}"
export DUAL_MILESTONE_STEPS="${DUAL_MILESTONE_STEPS:-500,1000,1500,2000,2500,3000}"
export DP_MULTI_TASK=1

MULTI_STEM="$(python3 - <<PY
import sys
sys.path.insert(0, "${REPO_ROOT}/script")
from dp_multi_paths import multi_zarr_stem, parse_tasks
tasks = parse_tasks("${TASKS}")
print(multi_zarr_stem("${TASK_CONFIG}", int("${EXPERT_DATA_NUM}"), num_tasks=len(tasks)))
PY
)"
ZARR_PATH="data/${MULTI_STEM}.zarr"
CKPT_DIR="checkpoints/${MULTI_STEM}-${SEED}"

if [[ ! -d "${ZARR_PATH}" ]]; then
  echo "[train_multi] missing ${ZARR_PATH}; run setup_dp_multi3t_data.sh first" >&2
  exit 2
fi

if [[ "${DP_FRESH_TRAIN:-0}" == "1" && -d "${CKPT_DIR}" ]]; then
  backup="${CKPT_DIR}.bak_$(date +%Y%m%d_%H%M%S)"
  echo "[train_multi] backup ${CKPT_DIR} -> ${backup}"
  mv "${CKPT_DIR}" "${backup}"
fi
mkdir -p "${CKPT_DIR}"

echo "[train_multi] zarr=${ZARR_PATH} ckpt_dir=${CKPT_DIR}"
echo "[train_multi] batch=${DP_BATCH_SIZE} lr=${DP_LR} epochs=${DP_NUM_EPOCHS} gpu=${GPU_ID}"
echo "[train_multi] max_train_steps=${DP_MAX_TRAIN_STEPS:-<none>} milestones=${DUAL_MILESTONE_STEPS}"

export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

MAX_STEPS_OVERRIDE=()
if [[ -n "${DP_MAX_TRAIN_STEPS}" ]]; then
  MAX_STEPS_OVERRIDE=( training.max_train_steps="${DP_MAX_TRAIN_STEPS}" )
fi

alg_name="robot_dp_${ACTION_DIM}"
python train.py --config-name="${alg_name}.yaml" \
  task.name=multi3t_aloha550 \
  "task.dataset.zarr_path=${ZARR_PATH}" \
  task.dataset.batch_size="${DP_BATCH_SIZE}" \
  dataloader.batch_size="${DP_BATCH_SIZE}" \
  val_dataloader.batch_size="${DP_BATCH_SIZE}" \
  training.debug=False \
  training.seed="${SEED}" \
  training.device=cuda:0 \
  training.checkpoint_every="${DP_CHECKPOINT_EVERY}" \
  training.num_epochs="${DP_NUM_EPOCHS}" \
  training.resume="${DP_RESUME}" \
  "${MAX_STEPS_OVERRIDE[@]}" \
  optimizer.lr="${DP_LR}" \
  exp_name=multi3t_aloha550-robot_dp-train \
  logging.mode="${WANDB_MODE}" \
  logging.project="${WANDB_PROJECT}" \
  logging.name="${WANDB_RUN_NAME}" \
  logging.group="${WANDB_RUN_GROUP}" \
  setting="${TASK_CONFIG}" \
  expert_data_num="${EXPERT_DATA_NUM}" \
  head_camera_type=D435

DP_MULTI_TASK=1 bash "${REPO_ROOT}/script/dp_export_dual_step_ckpts.sh" \
  multi3t "${TASK_CONFIG}" "${EXPERT_DATA_NUM}" "${SEED}"
