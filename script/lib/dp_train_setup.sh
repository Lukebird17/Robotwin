#!/usr/bin/env bash
# Shared DP venv / deps setup (source from train scripts on GPU node).
set -eo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
DP_DIR="${REPO_ROOT}/policy/DP"

if [[ -f "${REPO_ROOT}/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/.venv/bin/activate"
fi
PY="${REPO_ROOT}/.venv/bin/python"
if [[ ! -x "${PY}" ]]; then
  echo "[fatal] RoboTwin .venv not found: ${PY}" >&2
  exit 2
fi

if ! "${PY}" -c "import diffusers" 2>/dev/null; then
  echo "[dp] installing DP dependencies (uv pip)..."
  UV="${UV:-$(command -v uv || true)}"
  if [[ -z "${UV}" ]]; then
    echo "[fatal] uv not found; install DP deps manually in RoboTwin .venv" >&2
    exit 2
  fi
  "${UV}" pip install --python "${PY}" \
    zarr==2.12.0 wandb omegaconf hydra-core==1.2.0 dill==0.3.5.1 einops==0.4.1 \
    diffusers==0.11.1 "huggingface_hub<0.26" numba==0.56.4 moviepy imageio av \
    matplotlib termcolor sympy opencv-python
  "${UV}" pip install --python "${PY}" -e "${DP_DIR}"
fi

if ! "${PY}" -c "
import torch
arch = getattr(torch.cuda, 'get_arch_list', lambda: [])() if torch.cuda.is_available() else []
cap = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None
ok = (not torch.cuda.is_available()) or (cap and cap[0] >= 10) or ('sm_120' in arch or 'sm_100' in arch)
raise SystemExit(0 if ok else 1)
" 2>/dev/null; then
  echo "[dp] upgrading PyTorch to cu128 for Blackwell (sm_120)..."
  "${PY}" -m pip install "torch>=2.7.0" torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu128 --no-cache-dir
fi

export WANDB_MODE="${WANDB_MODE:-online}"
