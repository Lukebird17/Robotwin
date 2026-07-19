#!/usr/bin/env bash
# Build per-task zarr (if needed) and merge into one multi3t zarr for Dual-aligned DP training.
set -eo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DP_DIR="${REPO_ROOT}/policy/DP"
cd "${DP_DIR}"

TASK_CONFIG="${TASK_CONFIG:-demo_aloha_550}"
EXPERT_DATA_NUM="${EXPERT_DATA_NUM:-550}"
ACTION_DIM="${ACTION_DIM:-14}"
SEED="${SEED:-0}"
TASKS="${TASKS:-move_playingcard_away place_object_stand turn_switch}"
SKIP_PROCESS="${SKIP_PROCESS:-0}"

# shellcheck disable=SC2206
TASK_ARR=(${TASKS})

echo "[setup_dp_multi3t] tasks=${TASKS} config=${TASK_CONFIG} expert=${EXPERT_DATA_NUM}"

bash "${REPO_ROOT}/script/setup_dp_3tasks_aloha_data.sh"

for task in "${TASK_ARR[@]}"; do
  zarr_path="data/${task}-${TASK_CONFIG}-${EXPERT_DATA_NUM}.zarr"
  if [[ "${SKIP_PROCESS}" == "1" && -d "${zarr_path}" ]]; then
    echo "[setup_dp_multi3t] skip process_data ${task} (exists)"
    continue
  fi
  echo "[setup_dp_multi3t] process_data ${task}"
  bash process_data.sh "${task}" "${TASK_CONFIG}" "${EXPERT_DATA_NUM}"
done

MERGED_STEM="$(python3 - <<PY
import sys
sys.path.insert(0, "${REPO_ROOT}/script")
from dp_multi_paths import multi_zarr_stem, parse_tasks
tasks = parse_tasks("${TASKS}")
print(multi_zarr_stem("${TASK_CONFIG}", int("${EXPERT_DATA_NUM}"), num_tasks=len(tasks)))
PY
)"
MERGED_ZARR="data/${MERGED_STEM}.zarr"

if [[ "${SKIP_PROCESS}" == "1" && -d "${MERGED_ZARR}/data" ]]; then
  echo "[setup_dp_multi3t] skip merge (exists): ${MERGED_ZARR}"
else
  python3 process_data_multi.py \
    --task-config "${TASK_CONFIG}" \
    --expert-data-num "${EXPERT_DATA_NUM}" \
    --tasks "${TASKS// /,}"
fi

echo "[setup_dp_multi3t] merged zarr -> ${DP_DIR}/data/${MERGED_STEM}.zarr"
