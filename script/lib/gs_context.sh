#!/usr/bin/env bash
# Shared helpers: detect whether we are already inside a GPU Slurm/Genesis job.

ROBOTWIN_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# Default Slurm resources for RoboTwin sim + Wan 5B closed-loop eval (single GPU).
ROBOTWIN_GS_GPUS="${ROBOTWIN_GS_GPUS:-1}"
ROBOTWIN_GS_PARTITION="${ROBOTWIN_GS_PARTITION:-rtx-mid}"
ROBOTWIN_GS_CPUS="${ROBOTWIN_GS_CPUS:-16}"
ROBOTWIN_GS_MEM="${ROBOTWIN_GS_MEM:-500G}"
ROBOTWIN_GS_TIME="${ROBOTWIN_GS_TIME:-2:00:00}"

_robotwin_ensure_gs_srun() {
  if type gs-srun &>/dev/null 2>&1; then
    return 0
  fi
  # shellcheck disable=SC1091
  [[ -r /mnt/data/shared/config/env.sh ]] && source /mnt/data/shared/config/env.sh
  type gs-srun &>/dev/null 2>&1
}

# Submit a **fresh** Genesis GPU container for sim (no --container-name → avoids attach/Vulkan break).
# Same resources as: gs-srun --gpus-per-node=1 --partition=rtx-mid --cpus-per-task=16 --mem=500G
robotwin_gs_srun() {
  bash "${ROBOTWIN_REPO_ROOT}/script/gs_srun_robotwin.sh" \
    --gpus-per-node="${ROBOTWIN_GS_GPUS}" \
    --partition="${ROBOTWIN_GS_PARTITION}" \
    --cpus-per-task="${ROBOTWIN_GS_CPUS}" \
    --mem="${ROBOTWIN_GS_MEM}" \
    --time="${ROBOTWIN_GS_TIME}" \
    "$@"
}

# Interactive shell (may attach to cached container — fine for dev, not for sim eval).
robotwin_gs_interactive() {
  if ! _robotwin_ensure_gs_srun; then
    echo "[fatal] gs-srun not found — source /mnt/data/shared/config/env.sh" >&2
    return 127
  fi
  gs-srun \
    --gpus-per-node="${ROBOTWIN_GS_GPUS}" \
    --partition="${ROBOTWIN_GS_PARTITION}" \
    --cpus-per-task="${ROBOTWIN_GS_CPUS}" \
    --mem="${ROBOTWIN_GS_MEM}" \
    --time="${ROBOTWIN_GS_TIME}" \
    --pty bash
}

# Count visible CUDA devices (0 if nvidia-smi unavailable).
robotwin_visible_gpu_count() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo 0
    return
  fi
  nvidia-smi -L 2>/dev/null | wc -l | tr -d ' '
}

# Return 0 when a fresh gs-srun launch is needed.
robotwin_need_gs_srun() {
  if [[ -n "${ROBOTWIN_SKIP_GS_SRUN:-}" ]]; then
    return 1
  fi
  if [[ -n "${SLURM_JOB_ID:-}" ]] && command -v nvidia-smi >/dev/null 2>&1; then
    if nvidia-smi -L >/dev/null 2>&1; then
      return 1
    fi
  fi
  return 0
}

# Refuse multi-GPU parallel eval when the current job exposes too few GPUs.
robotwin_require_gpu_count() {
  local need="$1"
  local have
  have="$(robotwin_visible_gpu_count)"
  if [[ "${have}" -lt "${need}" ]]; then
    echo "[fatal] need ${need} visible GPU(s), but only ${have} in this session." >&2
    echo "  不要在 1 卡 gs-srun / interactive 容器里直接跑 8 卡并行脚本。" >&2
    echo "  请先 exit 当前 GPU 会话，在 login 节点执行：" >&2
    echo "    cd ${ROBOTWIN_REPO_ROOT} && bash script/eval_dual_3tasks_8gpu_gs.sh" >&2
    return 1
  fi
  return 0
}

# Resolve cluster username for container bind mounts (avoid /mnt/home/root when shell is root).
robotwin_cluster_user() {
  local u="${SLURM_USER:-}"
  if [[ -z "${u}" || "${u}" == "root" ]]; then
    if [[ "${HOME:-}" =~ ^/mnt/home/([^/]+)$ ]]; then
      u="${BASH_REMATCH[1]}"
    else
      u="${USER:-$(whoami)}"
    fi
  fi
  if [[ "${u}" == "root" ]]; then
    u="$(logname 2>/dev/null || true)"
  fi
  printf '%s' "${u:-root}"
}

# Env exports passed into sim eval jobs.
robotwin_sim_eval_env() {
  export ROBOTWIN_SKIP_GS_SRUN=1
  # DualExpert 含 Conv1d / 自定义 action 模块，layer-wise offload 易 device mismatch；单卡 500G job 直接全 GPU。
  export MVVA_INFER_OFFLOAD="${MVVA_INFER_OFFLOAD:-0}"
  export ROBOTWIN_SKIP_RENDER_TEST="${ROBOTWIN_SKIP_RENDER_TEST:-1}"
  # 先建 SAPIEN 场景（Vulkan），再加载 Wan；避免 torch CUDA 初始化后 Vulkan 失败
  export ROBOTWIN_LOAD_MODEL_FIRST="${ROBOTWIN_LOAD_MODEL_FIRST:-0}"
}
