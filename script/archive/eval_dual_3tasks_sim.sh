#!/usr/bin/env bash
# 三 task 仿真 closed-loop 评测（dual-base step30000）。
# 首次请先（GPU 节点）: bash script/setup_dual_sim_deps.sh
# Usage: bash script/eval_dual_3tasks_sim.sh
#   TEST_NUM=10 bash script/eval_dual_3tasks_sim.sh
set -eo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TEST_NUM="${TEST_NUM:-20}"
export TEST_NUM

for task in move_playingcard_away place_object_stand turn_switch; do
  echo "========== sim eval: ${task} =========="
  bash "${REPO_ROOT}/policy/TesserAct_Dual/eval.sh" \
    "${task}" demo_clean dual_base_step30000 0 0
done
