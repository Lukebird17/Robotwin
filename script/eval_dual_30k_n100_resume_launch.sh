#!/usr/bin/env bash
# Resume Dual step30000_n100 eval: run only missing episodes (1 task / 1 GPU).
set -eo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

# shellcheck disable=SC1091
source "${REPO_ROOT}/script/lib/gs_context.sh"

POLICY_NAME="${POLICY_NAME:-TesserAct_Dual}"
TASK_CONFIG="${TASK_CONFIG:-demo_clean}"
CKPT_SETTING="${CKPT_SETTING:-dual_3t_aloha_step30000}"
CKPT_PATH="${CKPT_PATH:-/mnt/data/hongxin/haoyu/LHL-ActionImages-Dex/outputs/robotwin2-dual-3tasks-aloha/h128_w128_f48_v2_bi_3t_aloha550/checkpoint-30000/step30000.ckpt}"
EVAL_CKPT_LABEL="${EVAL_CKPT_LABEL:-step30000_n100}"
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/eval_result/${POLICY_NAME}/${EVAL_CKPT_LABEL}}"
TARGET_PER_TASK="${TARGET_PER_TASK:-100}"

if [[ ! -f "${CKPT_PATH}" ]]; then
  echo "[fatal] ckpt not found: ${CKPT_PATH}" >&2
  exit 2
fi

mkdir -p "${LOG_DIR}"

# task:st_seed:count (auto-detect missing seeds if RESUME_SPECS unset)
if [[ -z "${RESUME_SPECS:-}" ]]; then
  mapfile -t RESUME_SPECS < <(
    python3 - <<PY
import os, re
base = "${LOG_DIR}"
target = int("${TARGET_PER_TASK}")
all_seeds = list(range(100000, 100000 + target))
for task in ["move_playingcard_away", "place_object_stand", "turn_switch"]:
    td = os.path.join(base, task)
    done = set()
    if os.path.isdir(td):
        for f in os.listdir(td):
            m = re.search(r"seed(\d+)_(?:succ|fail)", f)
            if m:
                done.add(int(m.group(1)))
    missing = [s for s in all_seeds if s not in done]
    if missing:
        print(f"{task}:{missing[0]}:{len(missing)}")
PY
  )
fi

if [[ ${#RESUME_SPECS[@]} -eq 0 ]]; then
  echo "[resume-dual-n100] nothing to run (all tasks complete)"
  bash "${REPO_ROOT}/script/summarize_dual_n100_from_videos.sh" "${EVAL_CKPT_LABEL}"
  exit 0
fi

echo "[resume-dual-n100] ckpt=${EVAL_CKPT_LABEL} LOG_DIR=${LOG_DIR}"
echo "[resume-dual-n100] specs: ${RESUME_SPECS[*]}"

robotwin_require_gpu_count "${#RESUME_SPECS[@]}"
nvidia-smi -L || true
robotwin_sim_eval_env
bash script/setup_dual_sim_deps.sh

declare -a PIDS=()
declare -a WORKER_TAGS=()
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
gpu=0

for spec in "${RESUME_SPECS[@]}"; do
  IFS=':' read -r task st_seed cnt <<< "${spec}"
  tag="${RUN_STAMP}_g${gpu}_${task}_s${st_seed}_n${cnt}"
  WORKER_TAGS+=("${tag}")
  echo "[resume-dual-n100] GPU${gpu} task=${task} st_seed=${st_seed} n=${cnt} tag=${tag}"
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
  gpu=$((gpu + 1))
done

fail=0
for idx in "${!PIDS[@]}"; do
  pid="${PIDS[$idx]}"
  tag="${WORKER_TAGS[$idx]}"
  if wait "${pid}"; then
    echo "[resume-dual-n100] worker ok: ${tag}"
  else
    echo "[resume-dual-n100] worker FAIL: ${tag} (see ${LOG_DIR}/${tag}.log)" >&2
    fail=1
  fi
done

bash "${REPO_ROOT}/script/summarize_dual_n100_from_videos.sh" "${EVAL_CKPT_LABEL}"

exit "${fail}"
