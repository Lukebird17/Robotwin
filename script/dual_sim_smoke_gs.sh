#!/usr/bin/env bash
# 单 task 冒烟：login 节点起 **新** GPU 容器（1 卡 + 500G，不用 container-name 缓存）。
# 已在 GPU 容器内且 Vulkan 正常时可直接跑；attach 到旧容器会 Vulkan 失败。
set -u

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

# shellcheck disable=SC1091
source "${REPO_ROOT}/script/lib/gs_context.sh"

set +u
export SLURM_USER="${SLURM_USER:-}"
export SLURM_JOB_ID="${SLURM_JOB_ID:-}"
export SLURM_ARRAY_JOB_ID="${SLURM_ARRAY_JOB_ID:-}"
export GENESIS_IMAGE_VER="${GENESIS_IMAGE_VER:-1_24}"
_robotwin_ensure_gs_srun || true
set -u

TASK="${TASK:-move_playingcard_away}"
TEST_NUM="${TEST_NUM:-1}"
LOG="${LOG:-${REPO_ROOT}/eval_result/dual_sim_smoke_$(date +%Y%m%d_%H%M%S).log}"
mkdir -p "$(dirname "${LOG}")"

_run_smoke() {
  set -eo pipefail
  cd "${REPO_ROOT}"
  robotwin_sim_eval_env
  export TEST_NUM="${TEST_NUM}"
  bash script/setup_dual_sim_deps.sh
  bash policy/TesserAct_Dual/eval.sh "${TASK}" demo_clean dual_base_step32000 0 0
}

echo "[dual_sim_smoke_gs] task=${TASK} TEST_NUM=${TEST_NUM}"
echo "[dual_sim_smoke_gs] fresh container via gs_srun_robotwin (gpus=${ROBOTWIN_GS_GPUS} partition=${ROBOTWIN_GS_PARTITION} cpus=${ROBOTWIN_GS_CPUS} mem=${ROBOTWIN_GS_MEM})"
echo "[dual_sim_smoke_gs] log -> ${LOG}"

if robotwin_need_gs_srun; then
  robotwin_gs_srun bash -lc "
set -eo pipefail
cd '${REPO_ROOT}'
export ROBOTWIN_SKIP_GS_SRUN=1
export TEST_NUM='${TEST_NUM}'
export MVVA_INFER_OFFLOAD='${MVVA_INFER_OFFLOAD:-0}'
export ROBOTWIN_SKIP_RENDER_TEST='${ROBOTWIN_SKIP_RENDER_TEST:-1}'
export ROBOTWIN_LOAD_MODEL_FIRST='${ROBOTWIN_LOAD_MODEL_FIRST:-0}'
bash script/setup_dual_sim_deps.sh
bash policy/TesserAct_Dual/eval.sh '${TASK}' demo_clean dual_base_step32000 0 0
" 2>&1 | tee "${LOG}"
else
  echo "[dual_sim_smoke_gs] already in GPU job — skip gs-srun (hostname=$(hostname))"
  echo "[dual_sim_smoke_gs][warn] 若随后 Vulkan 失败，请 exit 当前容器，从 login 节点重新跑本脚本"
  _run_smoke 2>&1 | tee "${LOG}"
fi

echo "[dual_sim_smoke_gs] finished -> ${LOG}"
