#!/usr/bin/env bash
# Run RoboTwin sim commands inside Genesis GPU container (gs-srun).
# SAPIEN/Vulkan 需要 NVIDIA_DRIVER_CAPABILITIES=all；裸容器 compute,utility 会 Render Error。
#
# Usage:
#   bash script/run_gs_gpu.sh script/test_render.py
#   bash script/run_gs_gpu.sh bash script/check_render_env.sh
#   bash script/run_gs_gpu.sh bash collect_data.sh move_playingcard_away demo_clean 0
#
# Optional env overrides:
#   ROBOTWIN_GS_PARTITION ROBOTWIN_GS_GPUS ROBOTWIN_GS_CPUS ROBOTWIN_GS_MEM ROBOTWIN_GS_TIME
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: bash script/run_gs_gpu.sh <command...>" >&2
  exit 2
fi

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "${REPO_ROOT}/script/lib/gs_context.sh"

_robotwin_ensure_gs_srun || {
  echo "[fatal] gs-srun not found. source /mnt/data/shared/config/env.sh first." >&2
  exit 1
}

# gs-srun 内部已设 NVIDIA_DRIVER_CAPABILITIES=all
exec robotwin_gs_srun bash -lc "cd '${REPO_ROOT}' && source script/env_uv.sh && $*"
