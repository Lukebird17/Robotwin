#!/usr/bin/env bash
# Closed-loop sim eval for DP (needs GPU + Vulkan via gs-srun).
#
# Usage (from RoboTwin/):
#   bash policy/DP/eval.sh move_playingcard_away demo_clean demo_aloha_550 550 0 0
#   TEST_NUM=10 bash policy/DP/eval.sh move_playingcard_away demo_clean demo_aloha_550 550 0 0
#
# 已在 GPU Slurm 作业内时勿嵌套 gs-srun；可显式 ROBOTWIN_SKIP_GS_SRUN=1。
set -eo pipefail

policy_name=DP
task_name="${1:?task_name}"
task_config="${2:-demo_clean}"
ckpt_setting="${3:-demo_aloha_550}"
expert_data_num="${4:-550}"
seed="${5:-0}"
gpu_id="${6:-0}"
test_num="${TEST_NUM:-100}"
checkpoint_num="${CHECKPOINT_NUM:-step10000}"
DP_MULTI_TASK="${DP_MULTI_TASK:-1}"

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"

ckpt_file="$(python3 - <<PY
import os, sys
repo = "${REPO_ROOT}"
sys.path.insert(0, os.path.join(repo, "script"))
from dp_multi_paths import is_multi_task_enabled, multi_ckpt_path

if is_multi_task_enabled(env=True, flag="${DP_MULTI_TASK}"):
    print(multi_ckpt_path(repo, "${ckpt_setting}", int("${expert_data_num}"), int("${seed}"), "${checkpoint_num}"))
else:
    name = "${checkpoint_num}" if "${checkpoint_num}".endswith(".ckpt") else "${checkpoint_num}.ckpt"
    print(os.path.join(
        repo, "policy", "DP", "checkpoints",
        f"${task_name}-${ckpt_setting}-${expert_data_num}-${seed}",
        name,
    ))
PY
)"
if [[ ! -f "${ckpt_file}" ]]; then
  echo "[fatal] checkpoint not found: ${ckpt_file}" >&2
  exit 2
fi

# shellcheck disable=SC1091
source "${REPO_ROOT}/script/lib/gs_context.sh"

export CUDA_VISIBLE_DEVICES="${gpu_id}"
export SLURM_USER="${SLURM_USER:-}"
export DP_MULTI_TASK="${DP_MULTI_TASK}"
robotwin_sim_eval_env
export TEST_NUM="${test_num}"

_run_sim_eval() {
  cd "${REPO_ROOT}"
  # shellcheck disable=SC1091
  source script/env_uv.sh
  extra_overrides=()
  if [[ -n "${ST_SEED_START:-}" ]]; then
    extra_overrides+=(--st_seed_start "${ST_SEED_START}")
  fi
  if [[ -n "${EVAL_RUN_TAG:-}" ]]; then
    extra_overrides+=(--eval_run_tag "${EVAL_RUN_TAG}")
  fi
  PYTHONWARNINGS=ignore::UserWarning \
  python script/eval_policy.py \
    --config "policy/${policy_name}/deploy_policy.yml" \
    --overrides \
    --task_name "${task_name}" \
    --task_config "${task_config}" \
    --ckpt_setting "${ckpt_setting}" \
    --expert_data_num "${expert_data_num}" \
    --seed "${seed}" \
    --checkpoint_num "${checkpoint_num}" \
    --dp_multi_task "${DP_MULTI_TASK}" \
    --test_num "${test_num}" \
    "${extra_overrides[@]}"
}

if ! type gs-srun &>/dev/null 2>&1; then
  _robotwin_ensure_gs_srun || true
fi

echo "[eval-dp-sim] task=${task_name} config=${task_config} ckpt=${ckpt_file} test_num=${test_num} gpu=${gpu_id}"

if robotwin_need_gs_srun; then
  _robotwin_ensure_gs_srun || { echo "[fatal] gs-srun not found" >&2; exit 1; }
  robotwin_gs_srun bash -lc "
export ROBOTWIN_SKIP_GS_SRUN=1
export CUDA_VISIBLE_DEVICES='${gpu_id}'
export TEST_NUM='${test_num}'
export CHECKPOINT_NUM='${checkpoint_num}'
export DP_MULTI_TASK='${DP_MULTI_TASK}'
export ST_SEED_START='${ST_SEED_START:-}'
export EVAL_RUN_TAG='${EVAL_RUN_TAG:-}'
export EVAL_CKPT_LABEL='${EVAL_CKPT_LABEL:-}'
export MVVA_INFER_OFFLOAD='${MVVA_INFER_OFFLOAD:-0}'
export ROBOTWIN_SKIP_RENDER_TEST='${ROBOTWIN_SKIP_RENDER_TEST:-1}'
export ROBOTWIN_LOAD_MODEL_FIRST='${ROBOTWIN_LOAD_MODEL_FIRST:-0}'
bash '${REPO_ROOT}/policy/DP/eval.sh' '${task_name}' '${task_config}' '${ckpt_setting}' '${expert_data_num}' '${seed}' '${gpu_id}'
"
else
  _run_sim_eval
fi
