#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="/mnt/data/hongxin/haoyu/RoboTwin"
cd "${REPO_ROOT}"
source script/lib/render_env.sh

echo "=== probe on $(hostname) ==="
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1

if ! command -v vulkaninfo >/dev/null 2>&1; then
  echo "[probe] installing vulkan-tools ..."
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq && apt-get install -y --no-install-recommends vulkan-tools libvulkan1 2>/dev/null || true
fi
command -v vulkaninfo || { echo "[fatal] no vulkaninfo"; exit 1; }

_GLCX="$(ldconfig -p | grep 'libGLX_nvidia.so.0' | awk '{print $NF}' | head -1)"
echo "libGLX=${_GLCX}"
ldd "${_GLCX}" | grep 'not found' || echo "ldd ok"

# Do NOT apt install libnvidia-gl-* (580.167 vs mounted 580.159 conflict)

try_vk() {
  local tag="$1"; shift
  echo ""
  echo ">>> ${tag}"
  "$@" 2>&1 | head -20
}

try_vk "default vulkaninfo" vulkaninfo --summary

# ICD api_version downgrade
cat > /tmp/nvidia_icd_130.json <<EOF
{
    "file_format_version": "1.0.0",
    "ICD": {
        "library_path": "${_GLCX}",
        "api_version": "1.3.0"
    }
}
EOF
try_vk "ICD api 1.3.0 abs path" env VK_ICD_FILENAMES=/tmp/nvidia_icd_130.json vulkaninfo --summary

# EGL ICD
_EGL="$(ldconfig -p | grep 'libEGL_nvidia.so.0' | awk '{print $NF}' | head -1)"
if [[ -n "${_EGL}" ]]; then
  cat > /tmp/nvidia_icd_egl.json <<EOF
{
    "file_format_version": "1.0.0",
    "ICD": {
        "library_path": "${_EGL}",
        "api_version": "1.3.0"
    }
}
EOF
  try_vk "EGL ICD" env VK_ICD_FILENAMES=/tmp/nvidia_icd_egl.json vulkaninfo --summary
fi

# sapien device summary if available
PY="${REPO_ROOT}/.venv/bin/python"
if [[ -x "${PY}" ]]; then
  echo ""
  echo ">>> sapien render device summary"
  "${PY}" - <<'PY' 2>&1 | head -30
import warnings; warnings.simplefilter("ignore")
try:
    import sapien.render as r
    print(r.get_device_summary())
except Exception as e:
    print("get_device_summary failed:", e)
try:
    import sapien
    from sapien.render import set_global_config
    set_global_config(max_num_materials=50000, max_num_textures=50000)
    sapien.render.set_camera_shader_dir("rt")
    print("Scene:", sapien.Scene())
except Exception as e:
    print("Scene failed:", e)
PY
fi
