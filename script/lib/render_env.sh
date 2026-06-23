#!/usr/bin/env bash
# Configure Vulkan / NVIDIA offscreen rendering for SAPIEN 3.0 (headless GPU nodes).
# Usage: source script/lib/render_env.sh
#
# Common failure: RuntimeError: failed to find a rendering device
# Root cause (containers): NVIDIA_DRIVER_CAPABILITIES 缺少 graphics

_robotwin_find_nvidia_icd() {
  local f
  for f in \
    /usr/share/vulkan/icd.d/nvidia_icd.json \
    /etc/vulkan/icd.d/nvidia_icd.json \
    /usr/share/vulkan/icd.d/nvidia_icd.x86_64.json; do
    if [[ -f "${f}" ]]; then
      printf '%s' "${f}"
      return 0
    fi
  done
  return 1
}

_robotwin_ensure_graphics_capability() {
  local caps="${NVIDIA_DRIVER_CAPABILITIES:-}"
  if [[ "${caps}" == *graphics* ]]; then
    return 0
  fi
  if [[ -n "${caps}" ]]; then
    export NVIDIA_DRIVER_CAPABILITIES="graphics,${caps}"
  else
    export NVIDIA_DRIVER_CAPABILITIES="graphics,utility,compute,display"
  fi
  echo "[render_env][warn] NVIDIA_DRIVER_CAPABILITIES 原先缺少 graphics，已改为: ${NVIDIA_DRIVER_CAPABILITIES}" >&2
  echo "[render_env][warn] 若 vulkaninfo 仍失败，需用 graphics capability 重启容器/Slurm 作业（见 script/archive/check_render_env.sh）" >&2
}

setup_robotwin_render_env() {
  _robotwin_ensure_graphics_capability
  export __GLX_VENDOR_LIBRARY_NAME="${__GLX_VENDOR_LIBRARY_NAME:-nvidia}"

  if [[ -z "${VK_ICD_FILENAMES:-}" ]]; then
    local icd=""
    icd="$(_robotwin_find_nvidia_icd 2>/dev/null || true)"
    if [[ -n "${icd}" ]]; then
      export VK_ICD_FILENAMES="${icd}"
    fi
  fi
}

setup_robotwin_render_env
