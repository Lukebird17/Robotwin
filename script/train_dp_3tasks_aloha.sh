#!/usr/bin/env bash
# Inner segment: DP data prep + train for 3 tasks (run on GPU node).
set -eo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

EXPERT_DATA_NUM="${EXPERT_DATA_NUM:-550}"
TASK_CONFIG="${TASK_CONFIG:-demo_aloha_550}"
ACTION_DIM="${ACTION_DIM:-14}"
SEED="${SEED:-0}"
GPU_ID="${GPU_ID:-0}"
SKIP_PROCESS="${SKIP_PROCESS:-0}"
WANDB_MODE="${WANDB_MODE:-online}"
if [[ -n "${TASKS:-}" ]]; then
  # shellcheck disable=SC2206
  TASKS=(${TASKS})
else
  TASKS=(move_playingcard_away place_object_stand turn_switch)
fi

bash script/setup_dp_3tasks_aloha_data.sh

DP_DIR="${REPO_ROOT}/policy/DP"
cd "${DP_DIR}"

export REPO_ROOT
# shellcheck disable=SC1091
source "${REPO_ROOT}/script/lib/dp_train_setup.sh"
PY="${REPO_ROOT}/.venv/bin/python"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"

for task in "${TASKS[@]}"; do
  zarr_path="data/${task}-${TASK_CONFIG}-${EXPERT_DATA_NUM}.zarr"
  echo "[dp] ===== ${task} ====="
  if [[ "${SKIP_PROCESS}" != "1" ]] || [[ ! -d "${zarr_path}" ]]; then
    echo "[dp] process_data -> ${zarr_path}"
    bash process_data.sh "${task}" "${TASK_CONFIG}" "${EXPERT_DATA_NUM}"
  else
    echo "[dp] skip process_data (exists ${zarr_path})"
  fi
  echo "[dp] train ${task}"
  bash train.sh "${task}" "${TASK_CONFIG}" "${EXPERT_DATA_NUM}" "${SEED}" "${ACTION_DIM}" "${GPU_ID}"
  bash script/dp_export_dual_step_ckpts.sh "${task}" "${TASK_CONFIG}" "${EXPERT_DATA_NUM}" "${SEED}"
done
echo "[dp] all 3 tasks done."
