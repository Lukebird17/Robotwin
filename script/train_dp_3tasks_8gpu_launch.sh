#!/usr/bin/env bash
# 在 **已分配 8 GPU** 的节点上，3 个 task 各用 1 张卡并行训练 DP（GPU 0/1/2）。
set -eo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

# shellcheck disable=SC1091
source "${REPO_ROOT}/script/lib/gs_context.sh"

EXPERT_DATA_NUM="${EXPERT_DATA_NUM:-550}"
TASK_CONFIG="${TASK_CONFIG:-demo_aloha_550}"
ACTION_DIM="${ACTION_DIM:-14}"
SEED="${SEED:-0}"
SKIP_PROCESS="${SKIP_PROCESS:-0}"
SKIP_DONE="${SKIP_DONE:-1}"
DP_FRESH_TRAIN="${DP_FRESH_TRAIN:-0}"
MILESTONE_CKPT="${MILESTONE_CKPT:-step30000}"
NUM_GPUS="${NUM_GPUS:-8}"
TRAIN_GPUS="${TRAIN_GPUS:-3}"
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/outputs/dp_3tasks_aloha_550/logs}"
BATCH_TAG="${BATCH_TAG:-train8g_$(date +%Y%m%d_%H%M%S)}"

if [[ -n "${TASKS:-}" ]]; then
  # shellcheck disable=SC2206
  TASKS=(${TASKS})
else
  TASKS=(move_playingcard_away place_object_stand turn_switch)
fi

mkdir -p "${LOG_DIR}"
DP_DIR="${REPO_ROOT}/policy/DP"

echo "[dp-8gpu-launch] batch=${BATCH_TAG} tasks=${TASKS[*]}"
echo "[dp-8gpu-launch] SKIP_DONE=${SKIP_DONE} SKIP_PROCESS=${SKIP_PROCESS}"
robotwin_require_gpu_count "${NUM_GPUS}"
nvidia-smi -L || true

bash script/setup_dp_3tasks_aloha_data.sh
export REPO_ROOT
# shellcheck disable=SC1091
source "${REPO_ROOT}/script/lib/dp_train_setup.sh"
cd "${DP_DIR}"

declare -a PIDS=()
declare -a WORKER_TAGS=()
fail=0

_train_one_task() {
  local task="$1"
  local gpu="$2"
  local tag="${BATCH_TAG}_g${gpu}_${task}"

  local ckpt_dir="${DP_DIR}/checkpoints/${task}-${TASK_CONFIG}-${EXPERT_DATA_NUM}-${SEED}"
  local milestone="${ckpt_dir}/${MILESTONE_CKPT}.ckpt"
  if [[ "${SKIP_DONE}" == "1" && -f "${milestone}" ]]; then
    echo "[dp-8gpu-launch] skip ${task} (done: ${milestone})"
    return 0
  fi

  if [[ "${DP_FRESH_TRAIN}" == "1" && -d "${ckpt_dir}" ]]; then
    if [[ ! -f "${milestone}" ]]; then
      backup="${ckpt_dir}.bak_$(date +%Y%m%d_%H%M%S)"
      echo "[dp-8gpu-launch] backup old ckpts ${ckpt_dir} -> ${backup}"
      mv "${ckpt_dir}" "${backup}"
    fi
  fi
  mkdir -p "${ckpt_dir}"

  local zarr_path="data/${task}-${TASK_CONFIG}-${EXPERT_DATA_NUM}.zarr"
  if [[ "${SKIP_PROCESS}" != "1" ]] || [[ ! -d "${zarr_path}" ]]; then
    echo "[dp-8gpu-launch] GPU${gpu} process_data ${task}"
    bash process_data.sh "${task}" "${TASK_CONFIG}" "${EXPERT_DATA_NUM}"
  else
    echo "[dp-8gpu-launch] GPU${gpu} skip process_data ${task}"
  fi

  echo "[dp-8gpu-launch] GPU${gpu} train ${task} (epochs=${DP_NUM_EPOCHS:-600}, ckpt_every=${DP_CHECKPOINT_EVERY:-120})"
  export CUDA_VISIBLE_DEVICES="${gpu}"
  export DP_FRESH_TRAIN DP_NUM_EPOCHS DP_CHECKPOINT_EVERY DP_RESUME WANDB_MODE
  export DUAL_MILESTONE_STEPS DP_DUAL_ALIGN_MODE DP_GRAD_MILESTONE_SAVE
  bash train.sh "${task}" "${TASK_CONFIG}" "${EXPERT_DATA_NUM}" "${SEED}" "${ACTION_DIM}" "${gpu}"
}

for idx in "${!TASKS[@]}"; do
  if [[ "${idx}" -ge "${TRAIN_GPUS}" ]]; then
    echo "[fatal] TRAIN_GPUS=${TRAIN_GPUS} but ${#TASKS[@]} tasks requested" >&2
    exit 2
  fi
  task="${TASKS[$idx]}"
  gpu="${idx}"
  tag="${BATCH_TAG}_g${gpu}_${task}"
  WORKER_TAGS+=("${tag}")
  (
    set -eo pipefail
    cd "${DP_DIR}"
    export REPO_ROOT WANDB_MODE SKIP_PROCESS SKIP_DONE MILESTONE_CKPT
    export EXPERT_DATA_NUM TASK_CONFIG ACTION_DIM SEED
    export DP_FRESH_TRAIN DP_NUM_EPOCHS DP_CHECKPOINT_EVERY DP_RESUME
    export DUAL_MILESTONE_STEPS DP_DUAL_ALIGN_MODE DP_GRAD_MILESTONE_SAVE
    _train_one_task "${task}" "${gpu}"
  ) > "${LOG_DIR}/${tag}.log" 2>&1 &
  PIDS+=("$!")
done

for i in "${!PIDS[@]}"; do
  pid="${PIDS[$i]}"
  tag="${WORKER_TAGS[$i]}"
  if wait "${pid}"; then
    echo "[dp-8gpu-launch] worker ok: ${tag}"
  else
    echo "[dp-8gpu-launch] worker FAIL: ${tag} (see ${LOG_DIR}/${tag}.log)" >&2
    fail=1
  fi
done

if [[ "${fail}" -ne 0 ]]; then
  exit 1
fi
echo "[dp-8gpu-launch] all workers done."
