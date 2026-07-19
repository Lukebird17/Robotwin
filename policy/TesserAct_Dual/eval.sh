#!/usr/bin/env bash
# Closed-loop sim eval for TesserAct dual-base (needs GPU + Vulkan via gs-srun).
#
# Usage (from RoboTwin/):
#   bash policy/TesserAct_Dual/eval.sh move_playingcard_away demo_clean dual_base_step32000 0 0
#   bash policy/TesserAct_Dual/eval.sh place_object_stand demo_clean dual_base_step32000 0 0
#   bash policy/TesserAct_Dual/eval.sh turn_switch demo_clean dual_base_step32000 0 0
#
# 已在 GPU Slurm 作业内时勿嵌套 gs-srun；可显式 ROBOTWIN_SKIP_GS_SRUN=1。
set -eo pipefail

policy_name=TesserAct_Dual
task_name="${1:?task_name}"
task_config="${2:-demo_clean}"
ckpt_setting="${3:-dual_base_step32000}"
seed="${4:-0}"
gpu_id="${5:-0}"
test_num="${TEST_NUM:-20}"

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
LHL_REPO="${LHL_REPO:-/mnt/data/hongxin/haoyu/LHL-ActionImages-Dex}"
HL_INFER_SITE="${HL_INFER_SITE:-/mnt/data/hongxin/haoyu/HL-TesserAct/.venv/lib/python3.10/site-packages}"
HL_PYTHON="${HL_PYTHON:-/mnt/data/hongxin/haoyu/HL-TesserAct/.venv/bin/python}"

# shellcheck disable=SC1091
source "${REPO_ROOT}/script/lib/gs_context.sh"

export CUDA_VISIBLE_DEVICES="${gpu_id}"
export SLURM_USER="${SLURM_USER:-}"
robotwin_sim_eval_env
export TEST_NUM="${test_num}"

_run_sim_eval() {
  cd "${REPO_ROOT}"
  # shellcheck disable=SC1091
  source script/env_uv.sh
  export ROBOTWIN_REPO="${REPO_ROOT}"
  export LHL_REPO="${LHL_REPO}"
  export HL_INFER_SITE="${HL_INFER_SITE}"
  export MVVA_INFER_OFFLOAD="${MVVA_INFER_OFFLOAD:-0}"
  extra_overrides=()
  if [[ -n "${ST_SEED_START:-}" ]]; then
    extra_overrides+=(--st_seed_start "${ST_SEED_START}")
  fi
  if [[ -n "${EVAL_RUN_TAG:-}" ]]; then
    extra_overrides+=(--eval_run_tag "${EVAL_RUN_TAG}")
  fi
  if [[ -n "${CKPT_PATH:-}" ]]; then
    extra_overrides+=(--ckpt_path "${CKPT_PATH}")
  fi
  PYTHONWARNINGS=ignore::UserWarning \
  "${HL_PYTHON}" script/run_dual_sim_eval.py \
    --config "policy/${policy_name}/deploy_policy.yml" \
    --overrides \
    --task_name "${task_name}" \
    --task_config "${task_config}" \
    --ckpt_setting "${ckpt_setting}" \
    --seed "${seed}" \
    --policy_name "${policy_name}" \
    --test_num "${test_num}" \
    "${extra_overrides[@]}"
}

_need_gs_srun() {
  robotwin_need_gs_srun
}

if ! type gs-srun &>/dev/null 2>&1; then
  _robotwin_ensure_gs_srun || true
fi
export SLURM_USER="${SLURM_USER:-}"

echo "[eval-dual-sim] task=${task_name} config=${task_config} test_num=${test_num} gpu=${gpu_id}"

if _need_gs_srun; then
  _robotwin_ensure_gs_srun || { echo "[fatal] gs-srun not found" >&2; exit 1; }
  robotwin_gs_srun bash -lc "
export ROBOTWIN_SKIP_GS_SRUN=1
export CUDA_VISIBLE_DEVICES='${gpu_id}'
export TEST_NUM='${test_num}'
export ST_SEED_START='${ST_SEED_START:-}'
export EVAL_RUN_TAG='${EVAL_RUN_TAG:-}'
export EVAL_CKPT_LABEL='${EVAL_CKPT_LABEL:-}'
export CKPT_PATH='${CKPT_PATH:-}'
export MVVA_INFER_OFFLOAD='${MVVA_INFER_OFFLOAD}'
export ROBOTWIN_SKIP_RENDER_TEST='${ROBOTWIN_SKIP_RENDER_TEST}'
export ROBOTWIN_LOAD_MODEL_FIRST='${ROBOTWIN_LOAD_MODEL_FIRST}'
bash '${REPO_ROOT}/policy/TesserAct_Dual/eval.sh' '${task_name}' '${task_config}' '${ckpt_setting}' '${seed}' '${gpu_id}'
"
else
  _run_sim_eval
fi
