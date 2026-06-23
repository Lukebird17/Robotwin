#!/usr/bin/env bash
# Extended Vulkan / NVIDIA diagnostics for SAPIEN (Blackwell / container nodes).
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

# shellcheck disable=SC1091
source "${REPO_ROOT}/script/lib/render_env.sh"

echo "=== RoboTwin vulkan deep check ==="

echo "--- nvidia devices ---"
ls -la /dev/nvidia* 2>/dev/null || echo "[fatal] /dev/nvidia* missing — container 未挂载 GPU 设备节点"

if [[ -r /proc/driver/nvidia/version ]]; then
  echo "--- kernel driver ---"
  cat /proc/driver/nvidia/version
fi

echo "--- userspace driver libs ---"
ldconfig -p 2>/dev/null | grep -E 'libnvidia-glcore|libnvidia-gpucomp|libGLX_nvidia|libnvidia-glvkspirv' || true

echo "--- vulkaninfo binary ---"
if command -v vulkaninfo >/dev/null 2>&1; then
  readlink -f "$(command -v vulkaninfo)" || true
  vulkaninfo --version 2>/dev/null || true
else
  echo "[warn] vulkaninfo not in PATH"
fi

echo "--- ICD json ---"
ICD="${VK_ICD_FILENAMES:-/usr/share/vulkan/icd.d/nvidia_icd.json}"
if [[ -f "${ICD}" ]]; then
  cat "${ICD}"
  # Resolve library_path
  LIB_NAME="$(python3 -c "import json;print(json.load(open('${ICD}'))['ICD']['library_path'])" 2>/dev/null || true)"
  if [[ -n "${LIB_NAME}" ]]; then
    echo "ICD library_path=${LIB_NAME}"
    ldconfig -p 2>/dev/null | grep -F "${LIB_NAME}" || echo "[warn] ICD lib not in ldconfig: ${LIB_NAME}"
  fi
fi

_probe_vulkan() {
  local label="$1"
  shift
  echo ""
  echo "--- vulkan probe: ${label} ---"
  # shellcheck disable=SC2068
  $@ 2>&1 | head -25
}

# 1) default
_probe_vulkan "default" vulkaninfo --summary

# 2) force API 1.3 (loader 1.4.x vs driver 1.4.303 mismatch)
if command -v vulkaninfo >/dev/null 2>&1; then
  _probe_vulkan "api-version 1.3" vulkaninfo --summary --api-version 1.3.0
fi

# 3) absolute ICD path copy (some loaders fail on bare soname)
TMP_ICD="/tmp/robotwin_nvidia_icd_abs.json"
if [[ -f "${ICD}" ]]; then
  python3 - <<PY
import json, ldconfig, os, subprocess
icd_path = "${ICD}"
data = json.load(open(icd_path))
lib = data["ICD"]["library_path"]
# resolve via ldconfig
out = subprocess.check_output(["ldconfig", "-p"], text=True, stderr=subprocess.DEVNULL)
resolved = None
for line in out.splitlines():
    if lib in line and "=>" in line:
        resolved = line.split("=>", 1)[1].strip().split()[0]
        break
if resolved and os.path.isfile(resolved):
    data["ICD"]["library_path"] = resolved
json.dump(data, open("${TMP_ICD}", "w"), indent=4)
print("wrote", "${TMP_ICD}", "library_path=", data["ICD"]["library_path"])
PY
  _probe_vulkan "absolute ICD" env VK_ICD_FILENAMES="${TMP_ICD}" vulkaninfo --summary
fi

# 4) loader debug snippet
if command -v vulkaninfo >/dev/null 2>&1; then
  echo ""
  echo "--- VK_LOADER_DEBUG=error (last 20 lines) ---"
  VK_LOADER_DEBUG=error vulkaninfo --summary 2>&1 | tail -20
fi

echo ""
echo "=== hints ==="
cat <<'EOF'
若看到 vk_icdGetInstanceProcAddr / ERROR_INCOMPATIBLE_DRIVER：

1) 驱动 userspace vs kernel 不一致（容器常见）
   - nvidia-smi 能跑 ≠ Vulkan 一定能跑
   - 对比 /proc/driver/nvidia/version 与 libnvidia-glvkspirv.so.* 版本号

2) vulkaninfo 来自过新的 SDK（日志里 /vulkan-sdk/1.4.321）
   - 试: apt install vulkan-tools  然后用 /usr/bin/vulkaninfo
   - 或: vulkaninfo --api-version 1.3.0

3) 设备节点缺失
   - 需要 /dev/nvidia0 /dev/nvidiactl /dev/nvidia-uvm
   - 重启容器: NVIDIA_DRIVER_CAPABILITIES=graphics,utility,compute,display

4) 仍失败 → 联系集群管理员：Blackwell + driver 580 节点需确认 Vulkan 已启用
   （部分虚拟化/MIG 切分不支持 Vulkan）
EOF
