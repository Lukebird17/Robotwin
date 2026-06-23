#!/usr/bin/env bash
# 交互式进 GPU 容器（gs-srun，可能 attach 到已有容器）。
# 仿真评测请用: bash script/dual_sim_smoke_gs.sh （会起新容器，Vulkan 才稳定）
#
# Usage:
#   bash script/gs_interactive.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "${REPO_ROOT}/script/lib/gs_context.sh"

_robotwin_ensure_gs_srun || {
  echo "[fatal] gs-srun not found. source /mnt/data/shared/config/env.sh first." >&2
  exit 1
}

echo "[gs_interactive] gpus=${ROBOTWIN_GS_GPUS} partition=${ROBOTWIN_GS_PARTITION} cpus=${ROBOTWIN_GS_CPUS} mem=${ROBOTWIN_GS_MEM}"
echo "[gs_interactive] 注意: 仿真 closed-loop 请从 login 跑 dual_sim_smoke_gs.sh，勿在 attach 会话里嵌套提交"
exec robotwin_gs_interactive
