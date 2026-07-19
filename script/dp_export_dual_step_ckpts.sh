#!/usr/bin/env bash
# Write dual_step_mapping.json and ensure step10000/20000/30000 aliases exist.
#
# Default (DP_DUAL_ALIGN_MODE=grad_steps):
#   Training saves checkpoints/.../step{N}.ckpt when global_step >= N.
#   This script only writes the manifest if those files already exist.
#
# Legacy fraction mode (DP_DUAL_ALIGN_MODE=fraction):
#   dual 10k -> epoch 120 -> step10000.ckpt (symlink)
#
# Override:
#   DUAL_MILESTONE_STEPS=10000,20000,30000,25000
#   DP_DUAL_ALIGN_MODE=grad_steps
#   DP_GRAD_MILESTONE_SAVE=1
set -eo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DP_DIR="${REPO_ROOT}/policy/DP"

TASK="${1:?task_name}"
TASK_CONFIG="${2:-demo_aloha_550}"
EXPERT_DATA_NUM="${3:-550}"
SEED="${4:-0}"

if [[ "${TASK}" == "multi3t" || "${DP_MULTI_TASK:-0}" == "1" ]]; then
  CKPT_STEM="$(python3 - <<PY
import os, sys
sys.path.insert(0, "${REPO_ROOT}/script")
from dp_multi_paths import multi_ckpt_stem, parse_tasks
tasks = parse_tasks(os.environ.get("TASKS", ""))
print(multi_ckpt_stem("${TASK_CONFIG}", int("${EXPERT_DATA_NUM}"), int("${SEED}"), num_tasks=len(tasks)))
PY
)"
  CKPT_DIR="${DP_DIR}/checkpoints/${CKPT_STEM}"
else
  CKPT_DIR="${DP_DIR}/checkpoints/${TASK}-${TASK_CONFIG}-${EXPERT_DATA_NUM}-${SEED}"
fi
if [[ ! -d "${CKPT_DIR}" ]]; then
  echo "[dp-export] skip ${TASK}: no dir ${CKPT_DIR}" >&2
  exit 0
fi

export DP_DUAL_ALIGN_MODE="${DP_DUAL_ALIGN_MODE:-grad_steps}"

python3 "${REPO_ROOT}/script/dp_dual_step_mapping.py"

mapfile -t rows < <(
  python3 - <<PY
import sys
sys.path.insert(0, "${REPO_ROOT}/script")
from dp_dual_step_mapping import align_mode, compute_milestones, write_mapping_manifest
ms = compute_milestones()
write_mapping_manifest("${CKPT_DIR}", ms)
mode = align_mode()
for m in ms:
    print(f"{mode} {m.dp_epoch} {m.alias}")
PY
)

cd "${CKPT_DIR}"
linked=0
direct=0
for row in "${rows[@]}"; do
  mode="${row%% *}"
  rest="${row#* }"
  epoch="${rest%% *}"
  alias="${rest#* }"
  dst="${alias}.ckpt"

  if [[ -f "${dst}" && ! -L "${dst}" ]]; then
    echo "[dp-export] ${TASK}: ${dst} already saved (grad-step ckpt)"
    direct=$((direct + 1))
    continue
  fi
  if [[ -L "${dst}" ]]; then
    echo "[dp-export] ${TASK}: ${dst} symlink exists -> $(readlink "${dst}")"
    linked=$((linked + 1))
    continue
  fi

  if [[ "${mode}" == "grad_steps" ]]; then
    echo "[dp-export] missing ${dst} (train with DP_GRAD_MILESTONE_SAVE=1 to auto-save at global_step>=N)"
    continue
  fi

  src="${epoch}.ckpt"
  if [[ ! -f "${src}" ]]; then
    echo "[dp-export] missing ${src} (skip ${dst})"
    continue
  fi
  ln -sf "${src}" "${dst}"
  echo "[dp-export] ${TASK}: ${dst} -> ${src} (fraction legacy)"
  linked=$((linked + 1))
done

echo "[dp-export] ${TASK}: direct=${direct} linked=${linked} manifest -> ${CKPT_DIR}/dual_step_mapping.json"
