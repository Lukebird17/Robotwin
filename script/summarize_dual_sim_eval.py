#!/usr/bin/env python3
"""Aggregate parallel dual sim eval worker _result.txt files."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def _parse_result(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    out = {"path": str(path)}
    for key in ("eval_run_tag", "st_seed_start", "episodes", "success_count", "success_rate"):
        m = re.search(rf"^{key}:\s*(.+)$", text, re.M)
        if m:
            out[key] = m.group(1).strip()
    # task from path: eval_result/<task>/TesserAct_Dual/...
    parts = path.parts
    try:
        idx = parts.index("eval_result")
        out["task"] = parts[idx + 1]
    except ValueError:
        out["task"] = "unknown"
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--batch-tag", required=True)
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--episodes-per-task", type=int, default=10)
    p.add_argument("--repo", default=".")
    p.add_argument("--output", required=True)
    p.add_argument("--markdown", required=True)
    args = p.parse_args()

    repo = Path(args.repo)
    pattern = f"{args.batch_tag}_*"
    results = []
    for task in args.tasks:
        base = repo / "eval_result" / task / "TesserAct_Dual" / "demo_clean" / "dual_base_step30000"
        if not base.is_dir():
            continue
        for d in sorted(base.glob(pattern)):
            rf = d / "_result.txt"
            if rf.is_file():
                results.append(_parse_result(rf))

    by_task: dict[str, list[dict]] = {t: [] for t in args.tasks}
    for r in results:
        by_task.setdefault(r.get("task", "unknown"), []).append(r)

    summary = {
        "batch_tag": args.batch_tag,
        "episodes_per_task": args.episodes_per_task,
        "workers": len(results),
        "tasks": {},
    }
    lines = [
        f"# Dual Sim Eval Summary — `{args.batch_tag}`",
        "",
        f"- Episodes per task (target): **{args.episodes_per_task}**",
        f"- Workers: **{len(results)}**",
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
        lines.append(f"| `{task}` | {suc}/{eps} | {rate * 100:.1f}% | {len(rows)} |")

    lines.extend(["", "## Worker details", ""])
    for r in sorted(results, key=lambda x: x.get("eval_run_tag", "")):
        lines.append(
            f"- `{r.get('eval_run_tag', '?')}`: "
            f"{r.get('success_count', '?')}/{r.get('episodes', '?')} "
            f"(seed {r.get('st_seed_start', '?')})"
        )

    out_json = Path(args.output)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    out_md = Path(args.markdown)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[summarize] {out_md}")


if __name__ == "__main__":
    main()
