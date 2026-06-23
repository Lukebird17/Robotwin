#!/usr/bin/env bash
# Fresh Genesis GPU container for RoboTwin sim (no --container-name → avoids attach/Vulkan break).
# Same resources as gs-srun --gpus-per-node=1 --partition=rtx-mid --cpus-per-task=16 --mem=500G
# Usage: bash script/gs_srun_robotwin.sh --gpus-per-node=1 --partition=rtx-mid --time=2:00:00 bash -lc '...'
set -eo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "${REPO_ROOT}/script/lib/gs_context.sh"

if ! command -v srun >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  [[ -r /mnt/data/shared/config/env.sh ]] && source /mnt/data/shared/config/env.sh
fi
command -v srun >/dev/null 2>&1 || {
  echo "[fatal] srun not found" >&2
  exit 1
}

USER="$(robotwin_cluster_user)"
GENESIS_IMAGE_VER="${GENESIS_IMAGE_VER:-1_24}"
IMAGE="/mnt/data/images/genesis-v${GENESIS_IMAGE_VER}.sqsh"

BASH_PROFILE="/mnt/data/shared/config/${USER}/.bash_profile"
[[ -f "${BASH_PROFILE}" ]] || BASH_PROFILE="/mnt/data/shared/config/.bash_profile"
PIP_CONFIG="/mnt/data/shared/config/${USER}/pip.conf"
[[ -f "${PIP_CONFIG}" ]] || PIP_CONFIG="/mnt/data/shared/config/pip.conf"

MUNGE_DYLIB="/usr/lib/x86_64-linux-gnu/libmunge.so.2"
MUNGE_DYLIB_REALPATH="$(readlink -f "${MUNGE_DYLIB}")"
SLURM_MOUNTS="/etc/slurm:/etc/slurm,/run/munge:/run/munge,/usr/local/lib/slurm:/usr/local/lib/slurm,/usr/include/slurm:/usr/include/slurm,/usr/lib/x86_64-linux-gnu/slurm:/usr/lib/x86_64-linux-gnu/slurm,${MUNGE_DYLIB}:${MUNGE_DYLIB},${MUNGE_DYLIB_REALPATH}:${MUNGE_DYLIB_REALPATH},/usr/bin/scontrol:/usr/bin/scontrol,/usr/bin/scancel:/usr/bin/scancel,/usr/bin/sbatch:/usr/bin/sbatch,/usr/bin/squeue:/usr/bin/squeue,/usr/bin/sinfo:/usr/bin/sinfo,/usr/bin/sacct:/usr/bin/sacct,/usr/bin/srun:/usr/bin/srun"

USER_HOME="/mnt/home/${USER}"
EXTRA_MOUNTS=""
_robotwin_optional_mount() {
  local host_path="$1"
  local container_path="$2"
  if [[ -e "${host_path}" ]]; then
    EXTRA_MOUNTS+=",${host_path}:${container_path}"
  fi
}
_robotwin_optional_mount "${BASH_PROFILE}" "/root/.bash_profile:ro"
_robotwin_optional_mount "${PIP_CONFIG}" "/root/.pip/pip.conf:ro"
_robotwin_optional_mount "${USER_HOME}/.gitconfig" "/root/.gitconfig:ro"
_robotwin_optional_mount "${USER_HOME}/.netrc" "/root/.netrc:ro"
_robotwin_optional_mount "${USER_HOME}/.aws" "/root/.aws:ro"
if [[ -d "${USER_HOME}" ]]; then
  EXTRA_MOUNTS+=",${USER_HOME}:${USER_HOME}"
fi

mkdir -p "/mnt/data/runs/${USER}"

ROBOTWIN_SRUN_MEM="${ROBOTWIN_SRUN_MEM:-500G}"
ROBOTWIN_SRUN_CPUS="${ROBOTWIN_SRUN_CPUS:-16}"

exec env -i \
  NVIDIA_DRIVER_CAPABILITIES=all \
  USER="${USER}" \
  HOME="${USER_HOME}" \
  PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
  srun \
  --mem="${ROBOTWIN_SRUN_MEM}" \
  --cpus-per-task="${ROBOTWIN_SRUN_CPUS}" \
  --container-image="${IMAGE}" \
  --container-mounts="${SLURM_MOUNTS},/mnt/data:/mnt/data,/mnt/data/runs/${USER}:/mnt/data/runs/root,/mnt/data/shared/config/nvoptix.bin:/usr/share/nvidia/nvoptix.bin${EXTRA_MOUNTS}" \
  --container-workdir="${USER_HOME}" \
  --export=ALL,TERM=linux,GENESIS_IMAGE_VER=${GENESIS_IMAGE_VER},SLURM_USER=${USER},HF_HOME=/mnt/data/hf_cache/${USER}/ \
  --no-container-mount-home \
  "$@"
