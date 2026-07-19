#!/usr/bin/env python3
"""RoboTwin eval results viewer — serves summaries + rollout videos."""

from __future__ import annotations

import json
import mimetypes
import os
import re
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

EVAL_ROOT = Path(__file__).resolve().parents[2] / "eval_result"
STATIC_DIR = Path(__file__).resolve().parent / "static"
HOST = "0.0.0.0"
PORT = int(os.environ.get("PORT", "8765"))

POLICY_DIRS = {
    "DP": "DP",
    "Dual": "TesserAct_Dual",
}

TASK_LABELS = {
    "move_playingcard_away": "Move Playingcard Away",
    "place_object_stand": "Place Object Stand",
    "turn_switch": "Turn Switch",
}

EPISODE_RE = re.compile(r"^seed(\d+)_(succ|fail)\.(mp4|gif)$", re.I)
CKPT_NUM_RE = re.compile(r"(\d+)")


def _ckpt_sort_key(label: str) -> tuple:
    nums = [int(x) for x in CKPT_NUM_RE.findall(label)]
    primary = nums[0] if nums else 0
    invalid = 1 if "invalid" in label.lower() else 0
    partial = 1 if "partial" in label.lower() else 0
    return (invalid, partial, primary, label)


def _read_summary(ckpt_dir: Path) -> dict | None:
    path = ckpt_dir / "summary.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return None


def _scan_episodes(ckpt_dir: Path, task: str) -> list[dict]:
    task_dir = ckpt_dir / task
    if not task_dir.is_dir():
        return []
    episodes: list[dict] = []
    for f in sorted(task_dir.iterdir()):
        m = EPISODE_RE.match(f.name)
        if not m:
            continue
        seed, outcome, ext = m.group(1), m.group(2).lower(), m.group(3).lower()
        rel = f.relative_to(EVAL_ROOT).as_posix()
        episodes.append(
            {
                "seed": int(seed),
                "outcome": outcome,
                "filename": f.name,
                "url": f"/media/{rel}",
                "ext": ext,
            }
        )
    return episodes


def _list_tasks(ckpt_dir: Path, summary: dict | None) -> list[str]:
    if summary and summary.get("tasks"):
        return list(summary["tasks"].keys())
    tasks = []
    for p in sorted(ckpt_dir.iterdir()):
        if p.is_dir() and p.name not in {"_meta", "__pycache__"} and not p.name.startswith("."):
            if any(EPISODE_RE.match(f.name) for f in p.iterdir() if f.is_file()):
                tasks.append(p.name)
    return tasks


def _ckpt_meta(policy_key: str, label: str, ckpt_dir: Path) -> dict:
    summary = _read_summary(ckpt_dir)
    tasks: dict[str, dict] = {}
    complete = summary is not None

    if summary and summary.get("tasks"):
        for task, info in summary["tasks"].items():
            tasks[task] = {
                "success_count": info.get("success_count", 0),
                "episodes": info.get("episodes", 0),
                "success_rate": info.get("success_rate", 0.0),
                "complete": True,
            }
    else:
        for task in _list_tasks(ckpt_dir, summary):
            eps = _scan_episodes(ckpt_dir, task)
            succ = sum(1 for e in eps if e["outcome"] == "succ")
            total = len(eps)
            tasks[task] = {
                "success_count": succ,
                "episodes": total,
                "success_rate": (succ / total) if total else 0.0,
                "complete": False,
            }
        complete = False

    rates = [t["success_rate"] for t in tasks.values() if t["episodes"] > 0]
    avg = sum(rates) / len(rates) if rates else None

    flags = []
    if "invalid" in label.lower():
        flags.append("invalid")
    if not complete:
        flags.append("partial")

    return {
        "policy": policy_key,
        "policy_dir": POLICY_DIRS[policy_key],
        "label": label,
        "complete": complete and "invalid" not in label.lower(),
        "flags": flags,
        "episodes_per_task": summary.get("episodes_per_task") if summary else None,
        "tasks": tasks,
        "avg_success_rate": avg,
    }


def _list_checkpoints(policy_key: str) -> list[dict]:
    policy_dir = EVAL_ROOT / POLICY_DIRS[policy_key]
    if not policy_dir.is_dir():
        return []
    ckpts = []
    for p in policy_dir.iterdir():
        if not p.is_dir() or p.name.startswith("."):
            continue
        summary = _read_summary(p)
        has_videos = any(
            EPISODE_RE.match(f.name)
            for sub in p.iterdir()
            if sub.is_dir()
            for f in sub.iterdir()
            if f.is_file()
        )
        if summary or has_videos:
            ckpts.append(_ckpt_meta(policy_key, p.name, p))
    ckpts.sort(key=lambda c: _ckpt_sort_key(c["label"]))
    return ckpts


def _json_response(handler: BaseHTTPRequestHandler, data: object, status: int = 200) -> None:
    body = json.dumps(data, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.end_headers()
    handler.wfile.write(body)


def _file_response(handler: BaseHTTPRequestHandler, path: Path) -> None:
    if not path.is_file():
        handler.send_error(404)
        return
    ctype, _ = mimetypes.guess_type(str(path))
    if not ctype:
        ctype = "application/octet-stream"
    data = path.read_bytes()
    handler.send_response(200)
    handler.send_header("Content-Type", ctype)
    handler.send_header("Content-Length", str(len(data)))
    handler.send_header("Accept-Ranges", "bytes")
    handler.end_headers()
    handler.wfile.write(data)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        print(f"[eval-viewer] {self.address_string()} - {fmt % args}")

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            index = STATIC_DIR / "index.html"
            return _file_response(self, index)

        if path.startswith("/static/"):
            rel = unquote(path[len("/static/") :])
            return _file_response(self, STATIC_DIR / rel)

        if path.startswith("/media/"):
            rel = unquote(path[len("/media/") :])
            target = (EVAL_ROOT / rel).resolve()
            if not str(target).startswith(str(EVAL_ROOT.resolve())):
                self.send_error(403)
                return
            return _file_response(self, target)

        if path == "/api/policies":
            return _json_response(
                self,
                [{"key": k, "dir": v} for k, v in POLICY_DIRS.items()],
            )

        if path == "/api/checkpoints":
            policy = qs.get("policy", ["DP"])[0]
            if policy not in POLICY_DIRS:
                return _json_response(self, {"error": "unknown policy"}, 400)
            ckpts = _list_checkpoints(policy)
            return _json_response(
                self,
                {
                    "policy": policy,
                    "eval_root": str(EVAL_ROOT),
                    "task_labels": TASK_LABELS,
                    "checkpoints": ckpts,
                },
            )

        if path == "/api/episodes":
            policy = qs.get("policy", [""])[0]
            label = qs.get("ckpt", [""])[0]
            task = qs.get("task", [""])[0]
            if policy not in POLICY_DIRS or not label or not task:
                return _json_response(self, {"error": "policy, ckpt, task required"}, 400)
            ckpt_dir = EVAL_ROOT / POLICY_DIRS[policy] / label
            if not ckpt_dir.is_dir():
                return _json_response(self, {"error": "checkpoint not found"}, 404)
            meta = _ckpt_meta(policy, label, ckpt_dir)
            episodes = _scan_episodes(ckpt_dir, task)
            return _json_response(
                self,
                {
                    "policy": policy,
                    "ckpt": label,
                    "task": task,
                    "task_label": TASK_LABELS.get(task, task),
                    "meta": meta.get("tasks", {}).get(task),
                    "episodes": episodes,
                },
            )

        self.send_error(404)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()


def main() -> None:
    if not EVAL_ROOT.is_dir():
        raise SystemExit(f"eval_result not found: {EVAL_ROOT}")
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"[eval-viewer] eval_root={EVAL_ROOT}")
    print(f"[eval-viewer] listening on http://{HOST}:{PORT}")
    httpd.serve_forever()


if __name__ == "__main__":
    main()
