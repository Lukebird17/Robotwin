#!/usr/bin/env bash
# Run eval viewer on slurm-login-0 (easier to SSH-tunnel from laptop).
set -euo pipefail
LOGIN="${LOGIN_NODE:-slurm-login-0}"
PORT="${PORT:-8765}"
REPO="/mnt/data/hongxin/haoyu/RoboTwin"

echo "[eval-viewer] starting on ${LOGIN}:${PORT} ..."
ssh -o StrictHostKeyChecking=accept-new "${LOGIN}" bash -s <<EOF
set -euo pipefail
pkill -u "\$(whoami)" -f 'eval_viewer/server.py' 2>/dev/null || true
sleep 1
cd "${REPO}"
nohup python3 tools/eval_viewer/server.py > /tmp/eval_viewer_${PORT}.log 2>&1 &
sleep 2
if curl -sf "http://127.0.0.1:${PORT}/api/policies" >/dev/null; then
  echo "[eval-viewer] OK on login node port ${PORT}"
else
  echo "[eval-viewer] FAILED — see /tmp/eval_viewer_${PORT}.log" >&2
  tail -20 /tmp/eval_viewer_${PORT}.log >&2 || true
  exit 1
fi
EOF

echo ""
echo "=== 在你本地电脑终端执行（保持窗口开着）==="
echo "  ssh -L ${PORT}:127.0.0.1:${PORT} genesis-coreweave"
echo "  或: ssh -L ${PORT}:127.0.0.1:${PORT} ${USER}@${LOGIN}"
echo ""
echo "然后浏览器打开: http://localhost:${PORT}"
