#!/usr/bin/env bash
# Sequential DP RoboTwin eval for multi3t checkpoints (step1000 -> step2000 -> step3000).
#
# Usage:
#   bash script/eval_dp_multi3t_sequential_gs.sh
#   DP_EVAL_STEPS=step1000,step2000 bash script/eval_dp_multi3t_sequential_gs.sh
set -u

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

# shellcheck disable=SC1091
source "${REPO_ROOT}/script/lib/gs_context.sh"

set +u
export SLURM_USER="${SLURM_USER:-}"
export SLURM_JOB_ID="${SLURM_JOB_ID:-}"
export GENESIS_IMAGE_VER="${GENESIS_IMAGE_VER:-1_24}"
_robotwin_ensure_gs_srun || true
set -u

TEST_NUM_PER_TASK="${TEST_NUM_PER_TASK:-10}"
DP_MULTI_TASK="${DP_MULTI_TASK:-1}"
TASKS="${TASKS:-move_playingcard_away place_object_stand turn_switch}"
TASK_CONFIG="${TASK_CONFIG:-demo_clean}"
CKPT_SETTING="${CKPT_SETTING:-demo_aloha_550}"
EXPERT_DATA_NUM="${EXPERT_DATA_NUM:-550}"
SEED="${SEED:-0}"
DP_EVAL_STEPS="${DP_EVAL_STEPS:-step1000,step2000,step3000}"

ROBOTWIN_GS_GPUS=3
ROBOTWIN_GS_PARTITION=rtx-mid
ROBOTWIN_GS_CPUS=16
ROBOTWIN_GS_MEM=256G
ROBOTWIN_GS_TIME="${ROBOTWIN_GS_TIME:-12:00:00}"

BATCH_TAG="seq_$(date +%Y%m%d_%H%M%S)"
LOG_ROOT="${LOG_ROOT:-${REPO_ROOT}/eval_result/DP}"
MAIN_LOG="${LOG_ROOT}/${BATCH_TAG}_submit.log"
mkdir -p "${LOG_ROOT}"

echo "[dp-seq-gs] steps=${DP_EVAL_STEPS} TEST_NUM_PER_TASK=${TEST_NUM_PER_TASK}" | tee "${MAIN_LOG}"
echo "[dp-seq-gs] DP_MULTI_TASK=${DP_MULTI_TASK} tasks=${TASKS}" | tee -a "${MAIN_LOG}"

_inner="set -eo pipefail
cd '${REPO_ROOT}'
export ROBOTWIN_SKIP_GS_SRUN=1
export DP_MULTI_TASK='${DP_MULTI_TASK}'
export TASKS='${TASKS}'
export TASK_CONFIG='${TASK_CONFIG}'
export CKPT_SETTING='${CKPT_SETTING}'
export EXPERT_DATA_NUM='${EXPERT_DATA_NUM}'
export SEED='${SEED}'
export TEST_NUM_PER_TASK='${TEST_NUM_PER_TASK}'
IFS=',' read -r -a _steps <<< '${DP_EVAL_STEPS}'
for step in \"\${_steps[@]}\"; do
  step=\"\${step// /}\"
  [[ -n \"\${step}\" ]] || continue
  export CHECKPOINT_NUM=\"\${step}\"
  export EVAL_CKPT_LABEL=\"\${step}\"
  export LOG_DIR='${LOG_ROOT}/'\${step}
  echo '========================================'
  echo \"[dp-seq] starting eval \${step}\"
  echo '========================================'
  bash script/eval_dp_3tasks_3gpu_launch.sh
done
echo '[dp-seq] all done'"

if robotwin_need_gs_srun; then
  robotwin_gs_srun bash -lc "${_inner}" 2>&1 | tee -a "${MAIN_LOG}"
else
  echo "[dp-seq-gs] already in GPU job — launch directly" | tee -a "${MAIN_LOG}"
  bash -lc "${_inner}" 2>&1 | tee -a "${MAIN_LOG}"
fi

echo "[dp-seq-gs] done. see ${LOG_ROOT}/step*/summary.md" | tee -a "${MAIN_LOG}"
