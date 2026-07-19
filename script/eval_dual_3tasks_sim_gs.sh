#!/usr/bin/env bash
# 三 task 仿真 closed-loop 评测（gs-srun: 1 卡 + 500G RAM）。
#
# Usage:
#   bash script/eval_dual_3tasks_sim_gs.sh
#   TEST_NUM=10 bash script/eval_dual_3tasks_sim_gs.sh
#   TASKS="move_playingcard_away" TEST_NUM=5 bash script/eval_dual_3tasks_sim_gs.sh
set -u

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

# shellcheck disable=SC1091
source "${REPO_ROOT}/script/lib/gs_context.sh"

set +u
export SLURM_USER="${SLURM_USER:-}"
export SLURM_ARRAY_JOB_ID="${SLURM_ARRAY_JOB_ID:-}"
export SLURM_JOB_ID="${SLURM_JOB_ID:-}"
export GENESIS_IMAGE_VER="${GENESIS_IMAGE_VER:-1_24}"
_robotwin_ensure_gs_srun || true
set -u

TEST_NUM="${TEST_NUM:-20}"
TASKS="${TASKS:-move_playingcard_away place_object_stand turn_switch}"
ROBOTWIN_GS_TIME="${ROBOTWIN_GS_TIME:-6:00:00}"
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/eval_result/sim_gs_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${LOG_DIR}"

_run_task() {
  local task="$1"
  local log="$2"
  echo "[eval-dual-3tasks-gs] launching ${task} -> ${log}"
  if robotwin_need_gs_srun; then
    robotwin_gs_srun bash -lc "
set -eo pipefail
cd '${REPO_ROOT}'
export ROBOTWIN_SKIP_GS_SRUN=1
export TEST_NUM='${TEST_NUM}'
export MVVA_INFER_OFFLOAD='${MVVA_INFER_OFFLOAD:-0}'
export CKPT_PATH='${CKPT_PATH:-}'
export CKPT_SETTING='${CKPT_SETTING:-}'
export ROBOTWIN_SKIP_RENDER_TEST='${ROBOTWIN_SKIP_RENDER_TEST:-1}'
export ROBOTWIN_LOAD_MODEL_FIRST='${ROBOTWIN_LOAD_MODEL_FIRST:-0}'
bash script/setup_dual_sim_deps.sh
bash policy/TesserAct_Dual/eval.sh '${task}' demo_clean dual_base_step32000 0 0
" 2>&1 | tee "${log}"
  else
    echo "[eval-dual-3tasks-gs] already in GPU job — skip gs-srun"
    (
      set -eo pipefail
      cd "${REPO_ROOT}"
      robotwin_sim_eval_env
      export TEST_NUM="${TEST_NUM}"
      bash script/setup_dual_sim_deps.sh
      bash policy/TesserAct_Dual/eval.sh "${task}" demo_clean dual_base_step32000 0 0
    ) 2>&1 | tee "${log}"
  fi
}

echo "[eval-dual-3tasks-gs] TEST_NUM=${TEST_NUM} tasks=${TASKS}"
echo "[eval-dual-3tasks-gs] gs-srun: gpus=${ROBOTWIN_GS_GPUS} partition=${ROBOTWIN_GS_PARTITION} cpus=${ROBOTWIN_GS_CPUS} mem=${ROBOTWIN_GS_MEM} time=${ROBOTWIN_GS_TIME}"
echo "[eval-dual-3tasks-gs] logs -> ${LOG_DIR}"

for task in ${TASKS}; do
  _run_task "${task}" "${LOG_DIR}/${task}.log"
done

echo "[eval-dual-3tasks-gs] done. logs in ${LOG_DIR}"
