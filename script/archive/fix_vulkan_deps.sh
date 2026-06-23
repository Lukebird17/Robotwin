#!/usr/bin/env bash
# Fix / diagnose NVIDIA Vulkan for RoboTwin (SAPIEN).
#
# IMPORTANT: 在 CoreWeave/Genesis 集群上，请用 gs-srun 进容器（NVIDIA_DRIVER_CAPABILITIES=all）。
# 裸 shell 里只有 compute,utility 时 Vulkan ICD 会失败，与 apt 无关。
#
# Usage:
#   bash script/fix_vulkan_deps.sh --check-only
#   bash script/run_gs_gpu.sh bash script/test_render.py   # 推荐
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CHECK_ONLY=0
[[ "${1:-}" == "--check-only" ]] && CHECK_ONLY=1

# shellcheck disable=SC1091
source "${REPO_ROOT}/script/lib/render_env.sh"

echo "=== fix_vulkan_deps ==="
_caps="${NVIDIA_DRIVER_CAPABILITIES:-unset}"
echo "NVIDIA_DRIVER_CAPABILITIES=${_caps}"

if [[ "${_caps}" != *graphics* && "${_caps}" != "all" ]]; then
  echo ""
  echo "[fatal] 当前环境缺少 graphics capability（常见: compute,utility）。" >&2
  echo "  SAPIEN/Vulkan 在此环境下无法工作。" >&2
  echo "" >&2
  echo "  请改用 Genesis 容器（已验证可 Render Well）：" >&2
  echo "    source /mnt/data/shared/config/env.sh" >&2
  echo "    bash script/run_gs_gpu.sh bash script/test_render.py" >&2
  echo "" >&2
  echo "  或手动: gs-srun --gpus-per-node=1 --partition=rtx-mid bash" >&2
  echo "  （gs-srun 内部设置 NVIDIA_DRIVER_CAPABILITIES=all）" >&2
  exit 1
fi

_GLCX="$(ldconfig -p 2>/dev/null | grep 'libGLX_nvidia.so.0' | awk '{print $NF}' | head -1)"
if [[ -z "${_GLCX}" || ! -f "${_GLCX}" ]]; then
  echo "[fatal] libGLX_nvidia.so.0 not found" >&2
  exit 1
fi

echo "--- ldd libGLX_nvidia.so.0 ---"
_MISSING="$(ldd "${_GLCX}" 2>/dev/null | grep 'not found' || true)"
if [[ -n "${_MISSING}" ]]; then
  echo "${_MISSING}"
  echo "[hint] apt install libxext6 libegl1 vulkan-tools（勿装 libnvidia-gl-*，会与挂载 driver 版本冲突）"
else
  echo "[ok] no missing deps"
fi

if [[ "${CHECK_ONLY}" -eq 1 ]]; then
  exit 0
fi

# 勿 apt install libnvidia-gl-580：容器内已是 host mount 的 580.159.03，apt 会拉 580.167 导致 broken deps
if command -v apt-get >/dev/null 2>&1; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get install -y --no-install-recommends libxext6 libegl1 libgl1 libglvnd0 vulkan-tools 2>/dev/null || true
fi

VI="$(command -v vulkaninfo || true)"
[[ -z "${VI}" ]] && VI="/usr/bin/vulkaninfo"
[[ -x "${VI}" ]] || { echo "[fail] vulkaninfo missing" >&2; exit 1; }

echo "--- vulkaninfo ---"
if ! "${VI}" --summary 2>&1 | tee /tmp/robotwin_vulkaninfo_after_fix.log | sed -n '1,25p'; then
  echo "[fail] vulkaninfo — see /tmp/robotwin_vulkaninfo_after_fix.log" >&2
  exit 1
fi

PY="${REPO_ROOT}/.venv/bin/python"
if [[ -x "${PY}" ]]; then
  echo "--- sapien ---"
  "${PY}" - <<'PY'
import warnings; warnings.simplefilter("ignore")
import sapien
from sapien.render import set_global_config
set_global_config(max_num_materials=50000, max_num_textures=50000)
sapien.render.set_camera_shader_dir("rt")
print("[ok]", sapien.Scene())
PY
  echo "--- test_render ---"
  "${PY}" "${REPO_ROOT}/script/test_render.py"
fi

echo "=== done ==="
