#!/usr/bin/env bash
# Submit resume for Dual step30000_n100 (missing episodes only), 3 GPU, up to 24h.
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

EVAL_CKPT_LABEL="${EVAL_CKPT_LABEL:-step30000_n100}"
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/eval_result/TesserAct_Dual/${EVAL_CKPT_LABEL}}"
ROBOTWIN_GS_GPUS=3
ROBOTWIN_GS_PARTITION=rtx-mid
ROBOTWIN_GS_CPUS=16
ROBOTWIN_GS_MEM=256G
ROBOTWIN_GS_TIME="${ROBOTWIN_GS_TIME:-24:00:00}"

mkdir -p "${LOG_DIR}"
MAIN_LOG="${LOG_DIR}/resume_submit.log"

echo "[dual-n100-resume-gs] ckpt=${EVAL_CKPT_LABEL} time=${ROBOTWIN_GS_TIME}" | tee "${MAIN_LOG}"

_run_inside() {
  set -eo pipefail
  cd "${REPO_ROOT}"
  export ROBOTWIN_SKIP_GS_SRUN=1
  export EVAL_CKPT_LABEL LOG_DIR
  export MVVA_INFER_OFFLOAD="${MVVA_INFER_OFFLOAD:-0}"
  export ROBOTWIN_SKIP_RENDER_TEST="${ROBOTWIN_SKIP_RENDER_TEST:-1}"
  bash script/eval_dual_30k_n100_resume_launch.sh
}

_visible_gpus="$(robotwin_visible_gpu_count)"
if robotwin_need_gs_srun || [[ "${_visible_gpus}" -lt "${ROBOTWIN_GS_GPUS}" ]]; then
  robotwin_gs_srun bash -lc "
set -eo pipefail
cd '${REPO_ROOT}'
export ROBOTWIN_SKIP_GS_SRUN=1
export EVAL_CKPT_LABEL='${EVAL_CKPT_LABEL}'
export LOG_DIR='${LOG_DIR}'
export MVVA_INFER_OFFLOAD='${MVVA_INFER_OFFLOAD:-0}'
export ROBOTWIN_SKIP_RENDER_TEST='${ROBOTWIN_SKIP_RENDER_TEST:-1}'
bash script/eval_dual_30k_n100_resume_launch.sh
" 2>&1 | tee -a "${MAIN_LOG}"
else
  _run_inside 2>&1 | tee -a "${MAIN_LOG}"
fi

echo "[dual-n100-resume-gs] done. see ${LOG_DIR}/summary.md" | tee -a "${MAIN_LOG}"
