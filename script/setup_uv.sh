#!/usr/bin/env bash
# RoboTwin 2.0 simulation env via uv (mirrors script/_install.sh + README install flow).
#
# Usage (from repo root):
#   bash script/setup_uv.sh              # full install (deps + patches + pytorch3d + curobo)
#   bash script/setup_uv.sh --deps-only  # skip pytorch3d/curobo (faster smoke test)
#   bash script/setup_uv.sh --assets     # also download HF assets (~large)
#   ROBOTWIN_TORCH_INDEX=cpu bash script/setup_uv.sh   # CPU-only torch
#   ROBOTWIN_CUDA_ARCH_LIST="9.0+PTX" bash script/setup_uv.sh  # Blackwell 交叉编译（默认自动）
#
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

DEPS_ONLY=0
DOWNLOAD_ASSETS=0
SKIP_CUROBO=0
for arg in "$@"; do
  case "${arg}" in
    --deps-only) DEPS_ONLY=1 ;;
    --assets) DOWNLOAD_ASSETS=1 ;;
    --skip-curobo) SKIP_CUROBO=1 ;;
    -h|--help)
      sed -n '2,10p' "$0"
      exit 0
      ;;
    *) echo "[error] unknown arg: ${arg}" >&2; exit 2 ;;
  esac
done

TORCH_INDEX="${ROBOTWIN_TORCH_INDEX:-cu124}"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-${REPO_ROOT}/.venv}"

echo "[robotwin-uv] repo=${REPO_ROOT}"
echo "[robotwin-uv] python target=3.10  venv=${UV_PROJECT_ENVIRONMENT}"
echo "[robotwin-uv] torch index=${TORCH_INDEX}"

if ! command -v uv >/dev/null 2>&1; then
  echo "[error] uv not found. Install: https://docs.astral.sh/uv/" >&2
  exit 1
fi

uv python install 3.10
if [[ ! -x "${UV_PROJECT_ENVIRONMENT}/bin/python" ]]; then
  uv venv --python 3.10 "${UV_PROJECT_ENVIRONMENT}"
else
  echo "[robotwin-uv] reusing existing venv: ${UV_PROJECT_ENVIRONMENT}"
fi
uv sync --python "${UV_PROJECT_ENVIRONMENT}/bin/python"

if [[ "${TORCH_INDEX}" == "cpu" ]]; then
  echo "[robotwin-uv] reinstalling torch/torchvision (CPU wheels) ..."
  uv pip install --python "${UV_PROJECT_ENVIRONMENT}/bin/python" \
    torch==2.4.1 torchvision==0.19.1 \
    --index-url https://download.pytorch.org/whl/cpu
fi

_patch_site_packages() {
  "${UV_PROJECT_ENVIRONMENT}/bin/python" - <<'PY'
import pathlib
import re

def patch_file(path: pathlib.Path, old: str, new: str, label: str) -> None:
    text = path.read_text(encoding="utf-8")
    if new in text:
        print(f"[patch] {label}: already patched")
        return
    if old not in text:
        raise SystemExit(f"[patch] {label}: expected snippet not found in {path}")
    path.write_text(text.replace(old, new), encoding="utf-8")
    print(f"[patch] {label}: ok")

import sapien
import mplib

sapien_root = pathlib.Path(sapien.__file__).resolve().parent
urdf_loader = sapien_root / "wrapper" / "urdf_loader.py"
patch_file(
    urdf_loader,
    'with open(urdf_file, "r") as f:',
    'with open(urdf_file, "r", encoding="utf-8") as f:',
    "sapien urdf_loader open(urdf)",
)
patch_file(
    urdf_loader,
    'srdf_file = urdf_file[:-4] + "srdf"',
    'srdf_file = urdf_file[:-4] + ".srdf"',
    "sapien urdf_loader srdf suffix",
)
text = urdf_loader.read_text(encoding="utf-8")
text2 = text.replace('with open(srdf_file, "r") as f:', 'with open(srdf_file, "r", encoding="utf-8") as f:')
if text2 != text:
    urdf_loader.write_text(text2, encoding="utf-8")
    print("[patch] sapien urdf_loader open(srdf): ok")
else:
    print("[patch] sapien urdf_loader open(srdf): already patched")

mplib_planner = pathlib.Path(mplib.__file__).resolve().parent / "planner.py"
text = mplib_planner.read_text(encoding="utf-8")
old = "if np.linalg.norm(delta_twist) < 1e-4 or collide or not within_joint_limit:"
new = "if np.linalg.norm(delta_twist) < 1e-4 or not within_joint_limit:"
if new in text:
    print("[patch] mplib planner.py: already patched")
elif old in text:
    mplib_planner.write_text(text.replace(old, new), encoding="utf-8")
    print("[patch] mplib planner.py: ok")
else:
    raise SystemExit(f"[patch] mplib planner.py: expected snippet not found in {mplib_planner}")
PY
}

_setup_cuda_build_env() {
  _detect_cuda_home || true
  local arch="${ROBOTWIN_CUDA_ARCH_LIST:-}"
  if [[ -z "${arch}" ]]; then
    arch="$("${UV_PROJECT_ENVIRONMENT}/bin/python" - <<'PY'
try:
    import torch
except Exception:
    print("9.0+PTX")
    raise SystemExit(0)
if not torch.cuda.is_available():
    print("9.0+PTX")
    raise SystemExit(0)
maj, mn = torch.cuda.get_device_capability(0)
# torch 2.4 cpp_extension 只认到 9.0；Blackwell sm_100 会报 Unknown CUDA arch (10.0)
if maj >= 10:
    print("9.0+PTX")
else:
    print(f"{maj}.{mn}+PTX")
PY
)"
  fi
  export TORCH_CUDA_ARCH_LIST="${arch}"
  export MAX_JOBS="${MAX_JOBS:-$(nproc 2>/dev/null || echo 8)}"
  if [[ -n "${CUDA_HOME:-}" ]]; then
    for cub in "${CUDA_HOME}/include/cub" "${CUDA_HOME}/targets/x86_64-linux/include/cub"; do
      if [[ -d "${cub}" ]]; then
        export CUB_HOME="$(dirname "${cub}")"
        break
      fi
    done
  fi
  echo "[robotwin-uv] build flags: TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} MAX_JOBS=${MAX_JOBS} CUB_HOME=${CUB_HOME:-auto}"
}

_install_pytorch3d() {
  _setup_cuda_build_env
  echo "[robotwin-uv] installing pytorch3d (git, may take several minutes) ..."
  uv pip install --python "${UV_PROJECT_ENVIRONMENT}/bin/python" \
    "git+https://github.com/facebookresearch/pytorch3d.git@stable" \
    --no-build-isolation
}

_install_curobo() {
  if [[ "${SKIP_CUROBO}" -eq 1 ]]; then
    echo "[robotwin-uv] skip curobo (--skip-curobo)"
    return 0
  fi
  _patch_curobo_warp_compat
  _detect_cuda_home || true
  if [[ -z "${CUDA_HOME:-}" || ! -x "${CUDA_HOME}/bin/nvcc" ]]; then
    echo "[robotwin-uv][warn] CUDA_HOME/nvcc not found — skip curobo (required for motion planning)." >&2
    echo "  On a GPU node with nvcc, rerun:" >&2
    echo "    export CUDA_HOME=/usr/local/cuda   # or your nvcc parent dir" >&2
    echo "    bash script/setup_uv.sh" >&2
    return 0
  fi
  echo "[robotwin-uv] CUDA_HOME=${CUDA_HOME}"
  _setup_cuda_build_env
  local curobo_dir="${REPO_ROOT}/envs/curobo"
  if [[ ! -d "${curobo_dir}/src/curobo" ]]; then
    echo "[robotwin-uv] cloning curobo v0.7.8 ..."
    rm -rf "${curobo_dir}"
    git clone --branch v0.7.8 --depth 1 https://github.com/NVlabs/curobo.git "${curobo_dir}"
  fi
  echo "[robotwin-uv] installing curobo (editable) ..."
  uv pip install --python "${UV_PROJECT_ENVIRONMENT}/bin/python" \
    -e "${curobo_dir}" --no-build-isolation
  _patch_curobo_warp_compat
}

_patch_curobo_warp_compat() {
  local f="${REPO_ROOT}/envs/curobo/src/curobo/geom/sdf/world_mesh.py"
  [[ -f "${f}" ]] || return 0
  if grep -q 'wp.device_from_torch(self.tensor_args.device)' "${f}"; then
    echo "[robotwin-uv] curobo warp compat patch already applied"
    return 0
  fi
  echo "[robotwin-uv] patching curobo for warp-lang>=1.13 (wp.torch removed) ..."
  "${UV_PROJECT_ENVIRONMENT}/bin/python" - <<PY
from pathlib import Path
p = Path("${f}")
text = p.read_text()
old = "        self._wp_device = wp.torch.device_from_torch(self.tensor_args.device)"
new = """        if hasattr(wp, "torch") and hasattr(wp.torch, "device_from_torch"):
            self._wp_device = wp.torch.device_from_torch(self.tensor_args.device)
        else:
            self._wp_device = wp.device_from_torch(self.tensor_args.device)"""
if old not in text and "wp.device_from_torch(self.tensor_args.device)" in text:
    print("[robotwin-uv] curobo warp compat patch already applied")
elif old not in text:
    raise SystemExit("[robotwin-uv] curobo world_mesh.py pattern not found")
else:
    p.write_text(text.replace(old, new, 1))
    print("[robotwin-uv] curobo warp compat patch ok")
PY
}

_detect_cuda_home() {
  if [[ -n "${ROBOTWIN_CUDA_HOME:-}" ]]; then
    export CUDA_HOME="${ROBOTWIN_CUDA_HOME}"
    export PATH="${CUDA_HOME}/bin:${PATH}"
    return 0
  fi
  if [[ -n "${CUDA_HOME:-}" && -x "${CUDA_HOME}/bin/nvcc" ]]; then
    return 0
  fi
  local nvcc_bin=""
  nvcc_bin="$(command -v nvcc 2>/dev/null || true)"
  if [[ -n "${nvcc_bin}" && -x "${nvcc_bin}" ]]; then
    export CUDA_HOME="$(cd "$(dirname "${nvcc_bin}")/.." && pwd)"
    export PATH="${CUDA_HOME}/bin:${PATH}"
  fi
}

_download_assets() {
  echo "[robotwin-uv] downloading assets from HuggingFace (background_texture, embodiments, objects) ..."
  (cd assets && uv run python _download.py)
  (cd assets && unzip -o background_texture.zip && rm -f background_texture.zip)
  (cd assets && unzip -o embodiments.zip && rm -f embodiments.zip)
  (cd assets && unzip -o objects.zip && rm -f objects.zip)
  uv run python script/update_embodiment_config_path.py
}

_patch_site_packages

if [[ "${DEPS_ONLY}" -eq 0 ]]; then
  _install_pytorch3d
  _install_curobo
fi

if [[ "${DOWNLOAD_ASSETS}" -eq 1 ]]; then
  _download_assets
fi

echo ""
echo "[robotwin-uv] done."
echo "  activate: source ${UV_PROJECT_ENVIRONMENT}/bin/activate"
echo "  or run:   uv run python script/test_render.py"
echo ""
if [[ ! -d "${REPO_ROOT}/assets/embodiments" ]]; then
  echo "[next] assets not found — download before sim/eval:"
  echo "       bash script/setup_uv.sh --assets"
  echo "  or:   bash script/_download_assets.sh  (after source .venv/bin/activate)"
fi
