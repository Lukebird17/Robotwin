#!/usr/bin/env bash
# Merge aloha clean_50 + randomized_500 -> RoboTwin/data/{task}/demo_aloha_550/
# Same 550 episodes/task as LHL dual training (3 tasks).
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/mnt/data/hongxin/haoyu/HL-TesserAct/data/RoboTwin2.0/dataset}"
ROBOTWIN_DATA="${ROBOTWIN_DATA:-$(cd "$(dirname "$0")/.." && pwd)/data}"
TASK_CONFIG="${TASK_CONFIG:-demo_aloha_550}"
TASKS=(move_playingcard_away place_object_stand turn_switch)

for task in "${TASKS[@]}"; do
  dest="${ROBOTWIN_DATA}/${task}/${TASK_CONFIG}/data"
  mkdir -p "${dest}"
  for i in $(seq 0 49); do
    ln -sfn "${DATA_ROOT}/${task}/aloha-agilex_clean_50/data/episode${i}.hdf5" \
      "${dest}/episode${i}.hdf5"
  done
  for i in $(seq 0 499); do
    ln -sfn "${DATA_ROOT}/${task}/aloha-agilex_randomized_500/data/episode${i}.hdf5" \
      "${dest}/episode$((i + 50)).hdf5"
  done
  n=$(ls "${dest}"/episode*.hdf5 2>/dev/null | wc -l)
  echo "[setup_dp_data] ${task}/${TASK_CONFIG}: ${n} episodes"
done
