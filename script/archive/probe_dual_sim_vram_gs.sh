#!/usr/bin/env bash
set -eo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"
# shellcheck disable=SC1091
source "${REPO_ROOT}/script/lib/gs_context.sh"

HL_PYTHON="${HL_PYTHON:-/mnt/data/hongxin/haoyu/HL-TesserAct/.venv/bin/python}"

_run_probe() {
  robotwin_sim_eval_env
  export ROBOTWIN_REPO="${REPO_ROOT}"
  export LHL_REPO="${LHL_REPO:-/mnt/data/hongxin/haoyu/LHL-ActionImages-Dex}"
  export HL_INFER_SITE="${HL_INFER_SITE:-/mnt/data/hongxin/haoyu/HL-TesserAct/.venv/lib/python3.10/site-packages}"
  export MVVA_INFER_OFFLOAD="${MVVA_INFER_OFFLOAD:-0}"
  "${HL_PYTHON}" script/probe_dual_sim_vram.py
}

if robotwin_need_gs_srun; then
  robotwin_gs_srun bash -lc "
set -eo pipefail
export ROBOTWIN_SKIP_GS_SRUN=1
export MVVA_INFER_OFFLOAD='${MVVA_INFER_OFFLOAD:-0}'
export ROBOTWIN_REPO='${REPO_ROOT}'
export LHL_REPO='${LHL_REPO:-/mnt/data/hongxin/haoyu/LHL-ActionImages-Dex}'
export HL_PYTHON='${HL_PYTHON}'
cd '${REPO_ROOT}'
source script/lib/gs_context.sh
robotwin_sim_eval_env
\"${HL_PYTHON}\" script/probe_dual_sim_vram.py
"
else
  _run_probe
fi
