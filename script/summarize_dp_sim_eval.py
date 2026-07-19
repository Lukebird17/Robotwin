#!/usr/bin/env python3
"""Aggregate parallel DP sim eval worker _result.txt files."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_result_layout import find_worker_results, policy_slug


def _parse_result(path: Path, tasks: list[str]) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    out = {"path": str(path)}
    for key in (
        "eval_run_tag",
        "task_name",
        "policy_name",
        "ckpt_label",
        "st_seed_start",
        "episodes",
        "success_count",
        "success_rate",
    ):
        m = re.search(rf"^{key}:\s*(.+)$", text, re.M)
        if m:
            out[key] = m.group(1).strip()
    if "task_name" not in out:
        tag = out.get("eval_run_tag", "")
        m = re.search(r"_g\d+_(.+)_s\d+_n\d+", tag)
        if m and m.group(1) in tasks:
            out["task_name"] = m.group(1)
        else:
            parts = path.parts
            try:
                idx = parts.index("eval_result")
                if len(parts) > idx + 3 and parts[idx + 3] != "_meta":
                    out["task_name"] = parts[idx + 3]
                else:
                    out["task_name"] = parts[idx + 1]
            except ValueError:
                out["task_name"] = "unknown"
    out["task"] = out.get("task_name", "unknown")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="DP")
    p.add_argument("--ckpt-label", default="")
    p.add_argument("--batch-tag", default="", help="deprecated alias for --ckpt-label")
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--episodes-per-task", type=int, default=10)
    p.add_argument("--repo", default=".")
    p.add_argument("--output", required=True)
    p.add_argument("--markdown", required=True)
    p.add_argument("--ckpt-setting", default="demo_aloha_550")
    p.add_argument("--task-config", default="demo_clean")
    p.add_argument("--policy-name", default="DP")
    args = p.parse_args()

    ckpt_label = (args.ckpt_label or args.batch_tag or args.ckpt_setting).strip()
    if ckpt_label == args.ckpt_setting and (os.environ.get("CHECKPOINT_NUM") or "").strip():
        ckpt_label = os.environ["CHECKPOINT_NUM"].strip().removesuffix(".ckpt")
    policy = policy_slug(args.policy or args.policy_name)

    repo = Path(args.repo)
    result_files = find_worker_results(repo, args.policy or args.policy_name, ckpt_label, args.tasks)
    results = [_parse_result(rf, args.tasks) for rf in result_files]

    by_task: dict[str, list[dict]] = {t: [] for t in args.tasks}
    for r in results:
        by_task.setdefault(r.get("task", "unknown"), []).append(r)

    run_root = repo / "eval_result" / policy / ckpt_label
    preview_count = sum(1 for _ in run_root.glob("*/*_preview.jpg")) if run_root.is_dir() else 0
    layout = f"eval_result/{policy}/{ckpt_label}/{{task}}/seed*_{{succ|fail}}.gif"

    summary = {
        "policy": policy,
        "ckpt_label": ckpt_label,
        "layout": layout,
        "episodes_per_task": args.episodes_per_task,
        "workers": len(results),
        "preview_jpg_count": preview_count,
        "tasks": {},
    }
    lines = [
        f"# DP Sim Eval — `{policy}/{ckpt_label}`",
        "",
        f"- Layout: `{layout}`",
        f"- IDE previews: `*_preview.jpg` ({preview_count} files)",
        f"- Browser index: `eval_result/{policy}/{ckpt_label}/index.html`",
        f"- Episodes per task (target): **{args.episodes_per_task}**",
        f"- Workers: **{len(results)}**",
        f"- ckpt_setting: `{args.ckpt_setting}`",
        "",
        "| Task | Success | Rate | Workers |",
        "|------|---------|------|---------|",
    ]

    for task in args.tasks:
        rows = by_task.get(task, [])
        suc = sum(int(float(r.get("success_count", 0))) for r in rows)
        eps = sum(int(float(r.get("episodes", 0))) for r in rows) or args.episodes_per_task
        rate = suc / eps if eps else 0.0
        summary["tasks"][task] = {
            "success_count": suc,
            "episodes": eps,
            "success_rate": rate,
            "workers": rows,
        }
        if rows:
            lines.append(f"| {task} | {suc}/{eps} | {rate:.1%} | {len(rows)} |")
        else:
            lines.append(f"| {task} | — | — | 0 (no ckpt / skipped) |")

    Path(args.output).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    Path(args.markdown).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.output} and {args.markdown}")

    subprocess.run(
        [
            "python3",
            "script/build_eval_preview_index.py",
            "--policy",
            policy,
            "--ckpt-label",
            ckpt_label,
            "--repo",
            str(repo),
        ],
        cwd=str(repo),
        check=False,
    )


if __name__ == "__main__":
    main()
