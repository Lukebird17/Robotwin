#!/usr/bin/env bash
# 在 **已分配 3 GPU** 的容器/节点内启动 Dual 并行 closed-loop 评测。
# 3 task × TEST_NUM_PER_TASK episode，每 task 独占 1 张卡。
set -eo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

# shellcheck disable=SC1091
source "${REPO_ROOT}/script/lib/gs_context.sh"

TEST_NUM_PER_TASK="${TEST_NUM_PER_TASK:-10}"
NUM_GPUS="${NUM_GPUS:-3}"
TASKS="${TASKS:-move_playingcard_away place_object_stand turn_switch}"
POLICY_NAME="${POLICY_NAME:-TesserAct_Dual}"
TASK_CONFIG="${TASK_CONFIG:-demo_clean}"
CKPT_SETTING="${CKPT_SETTING:-dual_3t_aloha_step30000}"
CKPT_PATH="${CKPT_PATH:-}"

if [[ -z "${EVAL_CKPT_LABEL:-}" ]]; then
  if [[ -n "${CKPT_PATH}" ]]; then
    EVAL_CKPT_LABEL="$(basename "${CKPT_PATH}" .ckpt)"
  else
    EVAL_CKPT_LABEL="${CKPT_SETTING}"
  fi
fi

LOG_DIR="${LOG_DIR:-${REPO_ROOT}/eval_result/${POLICY_NAME}/${EVAL_CKPT_LABEL}}"
mkdir -p "${LOG_DIR}"

TASK_GPU_COUNTS=(1 1 1)
TASK_LIST=(${TASKS})
if [[ ${#TASK_LIST[@]} -ne ${#TASK_GPU_COUNTS[@]} ]]; then
  echo "[fatal] 需要 3 个 task，当前: ${TASKS}" >&2
  exit 1
fi

if [[ -n "${CKPT_PATH}" && ! -f "${CKPT_PATH}" ]]; then
  echo "[fatal] ckpt not found: ${CKPT_PATH}" >&2
  exit 2
fi

_split_counts() {
  local total="$1" parts="$2"
  python3 - <<PY
total, parts = int("${total}"), int("${parts}")
base, rem = divmod(total, parts)
print(" ".join(str(base + (1 if i < rem else 0)) for i in range(parts)))
PY
}

echo "[dual-3gpu-launch] policy=${POLICY_NAME} ckpt=${EVAL_CKPT_LABEL} TEST_NUM_PER_TASK=${TEST_NUM_PER_TASK}"
echo "[dual-3gpu-launch] CKPT_PATH=${CKPT_PATH}"
echo "[dual-3gpu-launch] results -> ${LOG_DIR}"
robotwin_require_gpu_count "${NUM_GPUS}"
nvidia-smi -L || true

robotwin_sim_eval_env
bash script/setup_dual_sim_deps.sh

gpu_base=0
declare -a PIDS=()
declare -a WORKER_TAGS=()
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"

for t_idx in "${!TASK_LIST[@]}"; do
  task="${TASK_LIST[$t_idx]}"
  ngpu="${TASK_GPU_COUNTS[$t_idx]}"
  read -r -a counts <<< "$(_split_counts "${TEST_NUM_PER_TASK}" "${ngpu}")"
  st_seed=100000
  for i in "${!counts[@]}"; do
    cnt="${counts[$i]}"
    [[ "${cnt}" -gt 0 ]] || continue
    gpu=$((gpu_base + i))
    tag="${RUN_STAMP}_g${gpu}_${task}_s${st_seed}_n${cnt}"
    WORKER_TAGS+=("${tag}")
    echo "[dual-3gpu-launch] GPU${gpu} task=${task} st_seed=${st_seed} n=${cnt} tag=${tag}"
    (
      set -eo pipefail
      export CUDA_VISIBLE_DEVICES="${gpu}"
      export TEST_NUM="${cnt}"
      export ST_SEED_START="${st_seed}"
      export EVAL_RUN_TAG="${tag}"
      export EVAL_CKPT_LABEL="${EVAL_CKPT_LABEL}"
      export POLICY_NAME="${POLICY_NAME}"
      export CKPT_PATH="${CKPT_PATH}"
      export MVVA_INFER_OFFLOAD="${MVVA_INFER_OFFLOAD:-0}"
      export ROBOTWIN_SKIP_GS_SRUN=1
      bash policy/TesserAct_Dual/eval.sh "${task}" "${TASK_CONFIG}" "${CKPT_SETTING}" 0 "${gpu}"
    ) > "${LOG_DIR}/${tag}.log" 2>&1 &
    PIDS+=("$!")
    st_seed=$((st_seed + cnt))
  done
  gpu_base=$((gpu_base + ngpu))
done

fail=0
for idx in "${!PIDS[@]}"; do
  pid="${PIDS[$idx]}"
  tag="${WORKER_TAGS[$idx]}"
  if wait "${pid}"; then
    echo "[dual-3gpu-launch] worker ok: ${tag}"
  else
    echo "[dual-3gpu-launch] worker FAIL: ${tag} (see ${LOG_DIR}/${tag}.log)" >&2
    fail=1
  fi
done

python3 script/summarize_dual_sim_eval.py \
  --policy "${POLICY_NAME}" \
  --ckpt-label "${EVAL_CKPT_LABEL}" \
  --tasks ${TASKS} \
  --episodes-per-task "${TEST_NUM_PER_TASK}" \
  --ckpt-setting "${CKPT_SETTING}" \
  --output "${LOG_DIR}/summary.json" \
  --markdown "${LOG_DIR}/summary.md"

echo "[dual-3gpu-launch] summary -> ${LOG_DIR}/summary.md"
exit "${fail}"
