#!/usr/bin/env bash
# 在 **已分配 8 GPU** 的容器/节点内启动 DP 并行 closed-loop 评测。
# 3 task × TEST_NUM_PER_TASK episode，按 task 切分到 8 张卡（3+3+2）。
set -eo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

# shellcheck disable=SC1091
source "${REPO_ROOT}/script/lib/gs_context.sh"

TEST_NUM_PER_TASK="${TEST_NUM_PER_TASK:-10}"
NUM_GPUS="${NUM_GPUS:-8}"
TASKS="${TASKS:-move_playingcard_away place_object_stand turn_switch}"
POLICY_NAME="${POLICY_NAME:-DP}"
TASK_CONFIG="${TASK_CONFIG:-demo_clean}"
CKPT_SETTING="${CKPT_SETTING:-demo_aloha_550}"
EXPERT_DATA_NUM="${EXPERT_DATA_NUM:-550}"
SEED="${SEED:-0}"
CHECKPOINT_NUM="${CHECKPOINT_NUM:-step10000}"
SKIP_MISSING_CKPT="${SKIP_MISSING_CKPT:-1}"
DP_MULTI_TASK="${DP_MULTI_TASK:-1}"

EVAL_CKPT_LABEL="${EVAL_CKPT_LABEL:-${CHECKPOINT_NUM}}"
EVAL_CKPT_LABEL="${EVAL_CKPT_LABEL%.ckpt}"
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/eval_result/${POLICY_NAME}/${EVAL_CKPT_LABEL}}"
mkdir -p "${LOG_DIR}"

TASK_GPU_COUNTS=(3 3 2)
TASK_LIST=(${TASKS})
if [[ ${#TASK_LIST[@]} -ne ${#TASK_GPU_COUNTS[@]} ]]; then
  echo "[fatal] 需要 3 个 task，当前: ${TASKS}" >&2
  exit 1
fi

_split_counts() {
  local total="$1" parts="$2"
  python3 - <<PY
total, parts = int("${total}"), int("${parts}")
base, rem = divmod(total, parts)
print(" ".join(str(base + (1 if i < rem else 0)) for i in range(parts)))
PY
}

echo "[dp-8gpu-launch] policy=${POLICY_NAME} ckpt=${EVAL_CKPT_LABEL} TEST_NUM_PER_TASK=${TEST_NUM_PER_TASK}"
echo "[dp-8gpu-launch] DP_MULTI_TASK=${DP_MULTI_TASK} ckpt_setting=${CKPT_SETTING} checkpoint_num=${CHECKPOINT_NUM}"
echo "[dp-8gpu-launch] results -> ${LOG_DIR}"
robotwin_require_gpu_count "${NUM_GPUS}"
nvidia-smi -L || true

robotwin_sim_eval_env
# shellcheck disable=SC1091
source script/env_uv.sh

_resolve_ckpt_path() {
  local task="$1"
  python3 - <<PY
import os, sys
repo = "${REPO_ROOT}"
sys.path.insert(0, os.path.join(repo, "script"))
from dp_multi_paths import is_multi_task_enabled, multi_ckpt_path

multi = is_multi_task_enabled(env=True, flag="${DP_MULTI_TASK}")
if multi:
    path = multi_ckpt_path(repo, "${CKPT_SETTING}", int("${EXPERT_DATA_NUM}"), int("${SEED}"), "${CHECKPOINT_NUM}")
else:
    path = os.path.join(
        repo, "policy", "DP", "checkpoints",
        f"${task}-${CKPT_SETTING}-${EXPERT_DATA_NUM}-${SEED}",
        "${CHECKPOINT_NUM}.ckpt" if not "${CHECKPOINT_NUM}".endswith(".ckpt") else "${CHECKPOINT_NUM}",
    )
print(path)
PY
}

gpu_base=0
declare -a PIDS=()
declare -a WORKER_TAGS=()
skipped=0
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"

for t_idx in "${!TASK_LIST[@]}"; do
  task="${TASK_LIST[$t_idx]}"
  ckpt="$(_resolve_ckpt_path "${task}")"
  if [[ ! -f "${ckpt}" ]]; then
    if [[ "${SKIP_MISSING_CKPT}" == "1" ]]; then
      echo "[dp-8gpu-launch] skip ${task} (no ckpt: ${ckpt})"
      skipped=$((skipped + 1))
      gpu_base=$((gpu_base + TASK_GPU_COUNTS[t_idx]))
      continue
    fi
    echo "[fatal] missing checkpoint: ${ckpt}" >&2
    exit 2
  fi

  ngpu="${TASK_GPU_COUNTS[$t_idx]}"
  read -r -a counts <<< "$(_split_counts "${TEST_NUM_PER_TASK}" "${ngpu}")"
  st_seed=100000
  for i in "${!counts[@]}"; do
    cnt="${counts[$i]}"
    [[ "${cnt}" -gt 0 ]] || continue
    gpu=$((gpu_base + i))
    tag="${RUN_STAMP}_g${gpu}_${task}_s${st_seed}_n${cnt}"
    WORKER_TAGS+=("${tag}")
    echo "[dp-8gpu-launch] GPU${gpu} task=${task} st_seed=${st_seed} n=${cnt} tag=${tag}"
    (
      set -eo pipefail
      export CUDA_VISIBLE_DEVICES="${gpu}"
      export TEST_NUM="${cnt}"
      export ST_SEED_START="${st_seed}"
      export EVAL_RUN_TAG="${tag}"
      export EVAL_CKPT_LABEL="${EVAL_CKPT_LABEL}"
      export POLICY_NAME="${POLICY_NAME}"
      export CHECKPOINT_NUM="${CHECKPOINT_NUM}"
      export DP_MULTI_TASK="${DP_MULTI_TASK}"
      export ROBOTWIN_SKIP_GS_SRUN=1
      bash policy/DP/eval.sh "${task}" "${TASK_CONFIG}" "${CKPT_SETTING}" "${EXPERT_DATA_NUM}" "${SEED}" "${gpu}"
    ) > "${LOG_DIR}/${tag}.log" 2>&1 &
    PIDS+=("$!")
    st_seed=$((st_seed + cnt))
  done
  gpu_base=$((gpu_base + ngpu))
done

if [[ ${#PIDS[@]} -eq 0 ]]; then
  echo "[fatal] no workers started (${skipped} task(s) skipped for missing ckpt)" >&2
  exit 2
fi

fail=0
for idx in "${!PIDS[@]}"; do
  pid="${PIDS[$idx]}"
  tag="${WORKER_TAGS[$idx]}"
  if wait "${pid}"; then
    echo "[dp-8gpu-launch] worker ok: ${tag}"
  else
    echo "[dp-8gpu-launch] worker FAIL: ${tag} (see ${LOG_DIR}/${tag}.log)" >&2
    fail=1
  fi
done

python3 script/summarize_dp_sim_eval.py \
  --policy "${POLICY_NAME}" \
  --ckpt-label "${EVAL_CKPT_LABEL}" \
  --tasks ${TASKS} \
  --episodes-per-task "${TEST_NUM_PER_TASK}" \
  --ckpt-setting "${CKPT_SETTING}" \
  --output "${LOG_DIR}/summary.json" \
  --markdown "${LOG_DIR}/summary.md"

echo "[dp-8gpu-launch] summary -> ${LOG_DIR}/summary.md"
exit "${fail}"
