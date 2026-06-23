#!/usr/bin/env bash
# 仿真 closed-loop eval 依赖检查（RoboTwin venv 已有 sapien+curobo；推理用 HL-TesserAct venv）。
set -eo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LHL_REPO="${LHL_REPO:-/mnt/data/hongxin/haoyu/LHL-ActionImages-Dex}"
HL_PYTHON="${HL_PYTHON:-/mnt/data/hongxin/haoyu/HL-TesserAct/.venv/bin/python}"
RT_PYTHON="${REPO_ROOT}/.venv/bin/python"

if [[ ! -x "${RT_PYTHON}" ]]; then
  echo "[fatal] RoboTwin venv missing — run: bash script/setup_uv.sh" >&2
  exit 1
fi
if [[ ! -x "${HL_PYTHON}" ]]; then
  echo "[fatal] HL infer venv missing: ${HL_PYTHON}" >&2
  exit 1
fi

echo "[setup_dual_sim] RoboTwin sim env:"
"${RT_PYTHON}" -c "import sapien, curobo; print('  sapien', sapien.__file__); print('  curobo ok')"

echo "[setup_dual_sim] HL inference env:"
"${HL_PYTHON}" -c "import torch, diffsynth, xfuser; print('  torch', torch.__version__); print('  diffsynth ok')"

echo "[setup_dual_sim] launcher probe (pin RoboTwin sapien + HL torch):"
cd "${REPO_ROOT}"
export ROBOTWIN_REPO="${REPO_ROOT}"
export LHL_REPO="${LHL_REPO}"
export HL_INFER_SITE="$(dirname "$(dirname "${HL_PYTHON}")")/lib/python3.10/site-packages"
"${HL_PYTHON}" - <<'PY'
import os, sys
rt_site = os.path.join(os.environ["ROBOTWIN_REPO"], ".venv/lib/python3.10/site-packages")
hl_site = os.environ["HL_INFER_SITE"]
sys.path.insert(0, rt_site)
import sapien
sys.path.insert(0, hl_site)
import torch
assert "RoboTwin" in sapien.__file__, sapien.__file__
assert torch.__version__.startswith("2.1"), torch.__version__
print("  sapien pinned:", sapien.__file__)
print("  torch:", torch.__version__)
print("[setup_dual_sim] ok")
PY
