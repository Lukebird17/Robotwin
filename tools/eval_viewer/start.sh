#!/usr/bin/env bash
# Start RoboTwin eval viewer on 0.0.0.0:${PORT:-8765}
set -euo pipefail
cd "$(dirname "$0")/../.."
PORT="${PORT:-8765}"
export PORT
echo "[eval-viewer] http://0.0.0.0:${PORT}"
exec python3 tools/eval_viewer/server.py
