#!/usr/bin/env bash
# Source RoboTwin uv venv. Usage: source script/env_uv.sh
_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-${_REPO_ROOT}/.venv}"
if [[ ! -x "${UV_PROJECT_ENVIRONMENT}/bin/python" ]]; then
  echo "[env_uv] venv missing — run: bash script/setup_uv.sh" >&2
  return 1 2>/dev/null || exit 1
fi
# shellcheck disable=SC1091
source "${UV_PROJECT_ENVIRONMENT}/bin/activate"
cd "${_REPO_ROOT}"
export PYTHONPATH="${_REPO_ROOT}:${PYTHONPATH:-}"
# shellcheck disable=SC1091
source "${_REPO_ROOT}/script/lib/render_env.sh"
echo "[env_uv] RoboTwin uv env active: ${UV_PROJECT_ENVIRONMENT}"
echo "[env_uv] VK_ICD_FILENAMES=${VK_ICD_FILENAMES:-unset}"
