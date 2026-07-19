#!/usr/bin/env bash
# Build summary.md/json for dual eval by counting seed*_succ/fail videos per task.
set -eo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

CKPT_LABEL="${1:-step30000_n100}"
POLICY="${POLICY_NAME:-TesserAct_Dual}"
TARGET="${TARGET_PER_TASK:-100}"
TASKS=(move_playingcard_away place_object_stand turn_switch)
RUN_ROOT="${REPO_ROOT}/eval_result/${POLICY}/${CKPT_LABEL}"
EXT="${ROBOTWIN_EVAL_VIDEO_EXT:-mp4}"

python3 - <<PY
import json, os, re
from pathlib import Path

repo = Path("${REPO_ROOT}")
run_root = repo / "eval_result" / "${POLICY}" / "${CKPT_LABEL}"
tasks = ["move_playingcard_away", "place_object_stand", "turn_switch"]
target = int("${TARGET}")
ext = "${EXT}".lstrip(".")

summary = {"policy": "${POLICY}", "ckpt_label": "${CKPT_LABEL}", "episodes_per_task": target, "tasks": {}}
lines = [
    f"# Dual Sim Eval — \`${POLICY}/${CKPT_LABEL}\`",
    "",
    f"- Layout: \`eval_result/{POLICY}/${CKPT_LABEL}/{{task}}/seed*_{{succ|fail}}.{ext}\`",
    f"- Episodes per task (target): **{target}**",
    "- Summary source: **video file counts** (all workers / resume runs)",
    "",
    "| Task | Success | Rate | Episodes |",
    "|------|---------|------|----------|",
]

for task in tasks:
    td = run_root / task
    succ = fail = 0
    if td.is_dir():
        for f in td.iterdir():
            if f.suffix != f".{ext}":
                continue
            if "_succ." in f.name:
                succ += 1
            elif "_fail." in f.name:
                fail += 1
    eps = succ + fail
    rate = (succ / eps) if eps else 0.0
    summary["tasks"][task] = {"success_count": succ, "episodes": eps, "success_rate": rate}
    lines.append(f"| `{task}` | {succ}/{eps} | {rate * 100:.1f}% | {eps} |")

out_json = run_root / "summary.json"
out_md = run_root / "summary.md"
out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"[summarize-videos] {out_md}")
PY
