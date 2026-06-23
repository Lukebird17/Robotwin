#!/usr/bin/env bash
# Diagnose SAPIEN / Vulkan rendering on GPU nodes.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

echo "=== RoboTwin render env check ==="
echo "hostname: $(hostname)"
echo "NVIDIA_DRIVER_CAPABILITIES (before fix)=${NVIDIA_DRIVER_CAPABILITIES:-unset}"

# shellcheck disable=SC1091
source "${REPO_ROOT}/script/lib/render_env.sh"

echo "NVIDIA_DRIVER_CAPABILITIES (after fix)=${NVIDIA_DRIVER_CAPABILITIES}"
echo "VK_ICD_FILENAMES=${VK_ICD_FILENAMES:-unset}"
echo "DISPLAY=${DISPLAY:-unset}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

if [[ "${NVIDIA_DRIVER_CAPABILITIES}" != *graphics* ]]; then
  echo "[fatal] 仍缺少 graphics capability — 当前环境可能是只开了 compute 的容器/作业" >&2
  echo "  解决：重启时加入 graphics，例如：" >&2
  echo "    export NVIDIA_DRIVER_CAPABILITIES=graphics,utility,compute,display" >&2
  echo "    docker run --gpus all -e NVIDIA_DRIVER_CAPABILITIES=graphics,utility,compute,display ..." >&2
  echo "    gs-srun / slurm: 确保 gres 作业带 graphics（不要只有 compute,utility）" >&2
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "--- nvidia-smi ---"
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -3
else
  echo "[warn] nvidia-smi not found"
fi

echo "--- libGLX_nvidia.so.0 dependencies (not found = Vulkan 必挂) ---"
_GLCX="$(ldconfig -p 2>/dev/null | grep 'libGLX_nvidia.so.0' | awk '{print $NF}' | head -1)"
if [[ -n "${_GLCX}" && -f "${_GLCX}" ]]; then
  echo "path=${_GLCX}"
  _MISSING="$(ldd "${_GLCX}" 2>/dev/null | grep 'not found' || true)"
  if [[ -n "${_MISSING}" ]]; then
    echo "[fatal] missing deps for libGLX_nvidia:"
    echo "${_MISSING}"
    echo ""
    echo "常见修复（容器内）："
    echo "  apt-get update && apt-get install -y libxext6 libegl1 libgl1 libglvnd0 vulkan-tools"
    echo "  apt-get install -y libnvidia-gl-580   # 版本号与 nvidia-smi driver 对齐"
  else
    echo "[ok] ldd: no missing libraries"
    ldd "${_GLCX}" 2>/dev/null | grep -E 'nvidia|EGL|GLX' | head -15
  fi
else
  echo "[warn] libGLX_nvidia.so.0 not resolved"
fi

echo "--- optional X/EGL packages ---"
for pkg in libxext6 libegl1 libgl1 libglvnd0; do
  dpkg -l 2>/dev/null | awk -v p="${pkg}" '$1=="ii" && $2 ~ p {print $2, $3}' || echo "[warn] not installed: ${pkg}"
done

echo "--- vulkan ICD ---"
if [[ -f "${VK_ICD_FILENAMES:-/nonexistent}" ]]; then
  cat "${VK_ICD_FILENAMES}"
else
  ls -la /usr/share/vulkan/icd.d/ 2>/dev/null || echo "[warn] no ICD dir"
fi

_VK_OK=0
if command -v vulkaninfo >/dev/null 2>&1; then
  echo "--- vulkaninfo ---"
  if vulkaninfo --summary 2>&1 | tee /tmp/robotwin_vulkaninfo.log | sed -n '1,50p'; then
    _VK_OK=1
  else
    echo "[fail] vulkaninfo 失败，完整日志: /tmp/robotwin_vulkaninfo.log"
    grep -iE 'error|warn|GPU|deviceName|cannot open|Ignoring' /tmp/robotwin_vulkaninfo.log | head -30 || true
  fi
else
  echo "[warn] vulkaninfo not installed → apt install vulkan-tools"
fi

PY="${REPO_ROOT}/.venv/bin/python"
if [[ ! -x "${PY}" ]]; then
  echo "[error] .venv missing — run: bash script/setup_uv.sh" >&2
  exit 1
fi

echo "--- sapien scene probe ---"
set +e
"${PY}" - <<'PY'
import traceback
import warnings
warnings.simplefilter("ignore")

print("probing sapien.Scene() ...")
try:
    import sapien
    from sapien.render import set_global_config
    set_global_config(max_num_materials=50000, max_num_textures=50000)
    sapien.render.set_camera_shader_dir("rt")
    scene = sapien.Scene()
    print("[ok] sapien.Scene() created:", scene)
except Exception:
    traceback.print_exc()
    raise SystemExit(1)
PY
_SAPIEN_RC=$?
set -e

if [[ "${_SAPIEN_RC}" -ne 0 ]]; then
  echo ""
  echo "=== FAIL ==="
  echo "SAPIEN 需要 Vulkan。若 /dev/nvidia* 和 driver 版本都正常，通常是 libGLX_nvidia 依赖缺失："
  echo "  ldd /usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0 | grep 'not found'"
  echo ""
  echo "一键修复："
  echo "  bash script/fix_vulkan_deps.sh"
  echo ""
  echo "或手动："
  echo "  apt-get update && apt-get install -y libxext6 libegl1 libgl1 vulkan-tools libnvidia-gl-580"
  echo "  export NVIDIA_DRIVER_CAPABILITIES=graphics,utility,compute,display"
  echo "  /usr/bin/vulkaninfo --summary"
  exit 1
fi

echo "=== OK: rendering device available ==="
