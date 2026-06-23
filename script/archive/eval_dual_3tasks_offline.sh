#!/usr/bin/env bash
# 在 RoboTwin2 三个训练 task 上跑 dual 离线推理（非仿真 success rate）。
# task 下标（packed 排序）: 0-49 move_playingcard_away, 50-99 place_object_stand, 100-149 turn_switch
#
# 最新 dual ckpt（2026-06，LHL-ActionImages-Dex train_dual_base_gs.sh）：
#   outputs/robotwin2-dual-base/h128_w128_f48_v2_bi_base/checkpoint-30000/step30000.ckpt
# HL-TesserAct train_robotwin2_dual.sh 新默认（尚无 ckpt）：
#   outputs/robotwin2-dual-v2-narrow/h128_w128_f32/
# 旧实验（勿再当 latest）：outputs/robotwin2-dual/h128_w128_f48_v2_bi_rw/
#
# Usage:
#   bash script/eval_dual_3tasks_offline.sh
#   CKPT_PATH=.../step30000.ckpt SAMPLES_PER_TASK=5 bash script/eval_dual_3tasks_offline.sh
set -eo pipefail

DUAL_REPO="${DUAL_REPO:-/mnt/data/hongxin/haoyu/LHL-ActionImages-Dex}"
HL_REPO="${HL_REPO:-/mnt/data/hongxin/haoyu/HL-TesserAct}"
CKPT_PATH="${CKPT_PATH:-${DUAL_REPO}/outputs/robotwin2-dual-base/h128_w128_f48_v2_bi_base/checkpoint-30000/step30000.ckpt}"
SAMPLES_PER_TASK="${SAMPLES_PER_TASK:-3}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-30}"
MVVA_ACTION_CHUNK_SMOOTH="${MVVA_ACTION_CHUNK_SMOOTH:-0}"
SAVE="${SAVE:-concat}"
GS_PARTITION="${GS_PARTITION:-rtx-mid}"

if [[ ! -f "${CKPT_PATH}" ]]; then
  echo "[fatal] ckpt not found: ${CKPT_PATH}" >&2
  exit 1
fi

# 每个 task 取前 SAMPLES_PER_TASK 条（也可改成 spread）
_build_indices() {
  python3 - <<PY
n = int("${SAMPLES_PER_TASK}")
parts = []
for base, name in [(0, "move_playingcard_away"), (50, "place_object_stand"), (100, "turn_switch")]:
    parts.extend(str(base + i) for i in range(n))
print(",".join(parts))
PY
}
INDICES="$(_build_indices)"

STAMP="$(date +%Y%m%d_%H%M%S)"
RESULTS_DIR="${RESULTS_DIR:-${DUAL_REPO}/results/dual_base_3tasks_${STAMP}}"

echo "[eval_3tasks] ckpt=${CKPT_PATH}"
echo "[eval_3tasks] indices=${INDICES}"
echo "[eval_3tasks] results=${RESULTS_DIR}"

if ! type gs-srun &>/dev/null 2>&1; then
  export SLURM_USER="${SLURM_USER:-}"
  # shellcheck disable=SC1091
  source /mnt/data/shared/config/env.sh
fi
export SLURM_USER="${SLURM_USER:-}"
type gs-srun &>/dev/null || { echo "[fatal] gs-srun not found" >&2; exit 1; }

gs-srun \
  --gpus-per-node=1 \
  --partition="${GS_PARTITION}" \
  --time="${GS_TIME:-02:00:00}" \
  bash -lc "
set -eo pipefail
cd '${DUAL_REPO}'
export CKPT_PATH='${CKPT_PATH}'
export AUTO_CKPT=false
export MVVA_INFER_INDICES='${INDICES}'
export MVVA_INFER_MAX_BATCHES='$(echo "${INDICES}" | awk -F, '{print NF}')'
export NUM_INFERENCE_STEPS='${NUM_INFERENCE_STEPS}'
export MVVA_ACTION_CHUNK_SMOOTH='${MVVA_ACTION_CHUNK_SMOOTH}'
export SAVE='${SAVE}'
export RESULTS_DIR='${RESULTS_DIR}'
bash scripts/inference_dual_base.sh --no_action_chunk_smooth
"
