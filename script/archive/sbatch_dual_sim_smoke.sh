#!/usr/bin/env bash
#SBATCH --job-name=dual_sim_smoke
#SBATCH --partition=rtx-mid
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=500G
#SBATCH --time=02:00:00
#SBATCH --output=/mnt/data/hongxin/haoyu/RoboTwin/eval_result/dual_sim_smoke_%j.log
#SBATCH --error=/mnt/data/hongxin/haoyu/RoboTwin/eval_result/dual_sim_smoke_%j.log

set -eo pipefail
cd /mnt/data/hongxin/haoyu/RoboTwin

# shellcheck disable=SC1091
source /mnt/data/shared/config/env.sh 2>/dev/null || true
export SLURM_USER="${SLURM_USER:-hongxin}"
export TEST_NUM="${TEST_NUM:-1}"
export MVVA_INFER_OFFLOAD="${MVVA_INFER_OFFLOAD:-0}"
export ROBOTWIN_SKIP_RENDER_TEST="${ROBOTWIN_SKIP_RENDER_TEST:-1}"
export ROBOTWIN_LOAD_MODEL_FIRST="${ROBOTWIN_LOAD_MODEL_FIRST:-0}"

bash script/dual_sim_smoke_gs.sh
