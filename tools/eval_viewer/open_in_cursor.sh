#!/usr/bin/env bash
# Print access options when Cursor port auto-forward does not work.
PORT="${PORT:-8765}"
echo "RoboTwin Eval Viewer — 访问方式"
echo ""
echo "方式 A（Cursor 内，推荐先试）"
echo "  1. 底部面板点「Ports / 端口」"
echo "  2. 点「Forward a Port / 转发端口」→ 输入 ${PORT}"
echo "  3. 点地球图标，或浏览器打开 http://localhost:${PORT}"
echo ""
echo "方式 B（Cursor Simple Browser，无需本地浏览器）"
echo "  Cmd/Ctrl+Shift+P → 「Simple Browser: Show」"
echo "  输入: http://127.0.0.1:${PORT}"
echo ""
echo "方式 C（本地 SSH 隧道 + login 节点服务）"
echo "  bash $(dirname "$0")/start_on_login.sh"
echo ""
if curl -sf "http://127.0.0.1:${PORT}/" >/dev/null 2>&1; then
  echo "当前节点服务状态: 运行中 (127.0.0.1:${PORT})"
else
  echo "当前节点服务状态: 未运行 — 先执行 bash $(dirname "$0")/start.sh"
fi
