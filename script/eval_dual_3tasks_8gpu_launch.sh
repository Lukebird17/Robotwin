#!/usr/bin/env bash
# 在 **已分配 8 GPU** 的容器/节点内启动并行 closed-loop 评测。
# 3 task × TEST_NUM_PER_TASK episode，按 task 切分到 8 张卡（3+3+2）。
set -eo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

# shellcheck disable=SC1091
source "${REPO_ROOT}/script/lib/gs_context.sh"

TEST_NUM_PER_TASK="${TEST_NUM_PER_TASK:-10}"
NUM_GPUS="${NUM_GPUS:-8}"
TASKS="${TASKS:-move_playingcard_away place_object_stand turn_switch}"
EVAL_BATCH_TAG="${EVAL_BATCH_TAG:-batch_$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/eval_result/${EVAL_BATCH_TAG}}"
TASK_CONFIG="${TASK_CONFIG:-demo_clean}"
CKPT_SETTING="${CKPT_SETTING:-dual_base_step30000}"

mkdir -p "${LOG_DIR}"

# 每个 task 占用的 GPU 数（共 8 张：3+3+2）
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

echo "[8gpu-launch] batch=${EVAL_BATCH_TAG} TEST_NUM_PER_TASK=${TEST_NUM_PER_TASK} NUM_GPUS=${NUM_GPUS}"
echo "[8gpu-launch] logs -> ${LOG_DIR}"
nvidia-smi -L || true

robotwin_sim_eval_env
bash script/setup_dual_sim_deps.sh

gpu_base=0
declare -a PIDS=()
declare -a WORKER_TAGS=()

for t_idx in "${!TASK_LIST[@]}"; do
  task="${TASK_LIST[$t_idx]}"
  ngpu="${TASK_GPU_COUNTS[$t_idx]}"
  read -r -a counts <<< "$(_split_counts "${TEST_NUM_PER_TASK}" "${ngpu}")"
  st_seed=100000
  for i in "${!counts[@]}"; do
    cnt="${counts[$i]}"
    [[ "${cnt}" -gt 0 ]] || continue
    gpu=$((gpu_base + i))
    tag="${EVAL_BATCH_TAG}_g${gpu}_${task}_s${st_seed}_n${cnt}"
    WORKER_TAGS+=("${tag}")
    echo "[8gpu-launch] GPU${gpu} task=${task} st_seed=${st_seed} n=${cnt} tag=${tag}"
    (
      set -eo pipefail
      export CUDA_VISIBLE_DEVICES="${gpu}"
      export TEST_NUM="${cnt}"
      export ST_SEED_START="${st_seed}"
      export EVAL_RUN_TAG="${tag}"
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
    echo "[8gpu-launch] worker ok: ${tag}"
  else
    echo "[8gpu-launch] worker FAIL: ${tag} (see ${LOG_DIR}/${tag}.log)" >&2
    fail=1
  fi
done

python3 script/summarize_dual_sim_eval.py \
  --batch-tag "${EVAL_BATCH_TAG}" \
  --tasks ${TASKS} \
  --episodes-per-task "${TEST_NUM_PER_TASK}" \
  --output "${LOG_DIR}/summary.json" \
  --markdown "${LOG_DIR}/summary.md"

echo "[8gpu-launch] summary -> ${LOG_DIR}/summary.md"
exit "${fail}"
