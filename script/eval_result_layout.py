"""Eval result layout: eval_result/{policy}/{ckpt}/{task}/*.mp4 + _meta/."""

from __future__ import annotations

import os
import re
from pathlib import Path


def policy_slug(policy_name: str) -> str:
    name = (policy_name or "unknown").strip()
    return re.sub(r"[^\w\-+.]+", "_", name)


def infer_ckpt_label(
    *,
    ckpt_path: str | None = None,
    checkpoint_num: str | int | None = None,
    ckpt_setting: str | None = None,
) -> str:
    env = (os.environ.get("EVAL_CKPT_LABEL") or "").strip()
    if env:
        return env

    for raw in (ckpt_path, os.environ.get("CKPT_PATH")):
        if raw:
            stem = Path(str(raw)).stem
            if stem:
                return stem

    if checkpoint_num is not None:
        num = str(checkpoint_num).removesuffix(".ckpt")
        if num:
            if num.isdigit():
                return f"epoch{num}"
            return num

    env_ckpt = (os.environ.get("CHECKPOINT_NUM") or "").strip().removesuffix(".ckpt")
    if env_ckpt:
        if env_ckpt.isdigit():
            return f"epoch{env_ckpt}"
        return env_ckpt

    setting = (ckpt_setting or "").strip()
    if setting:
        m = re.search(r"step(\d+)", setting, flags=re.I)
        if m:
            return f"step{m.group(1)}"
        return setting

    return "default"


def eval_run_root(policy_name: str, ckpt_label: str) -> Path:
    return Path("eval_result") / policy_slug(policy_name) / ckpt_label


def resolve_eval_dirs(
    task_name: str,
    *,
    policy_name: str,
    ckpt_label: str,
) -> tuple[Path, Path, Path]:
    """Return (run_root, task_video_dir, meta_dir)."""
    root = eval_run_root(policy_name, ckpt_label)
    task_dir = root / task_name
    meta_dir = root / "_meta"
    task_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    return root, task_dir, meta_dir


def worker_result_path(meta_dir: Path, run_tag: str) -> Path:
    return meta_dir / f"{run_tag}_result.txt"


def find_worker_results(repo: Path, policy_name: str, ckpt_label: str, tasks: list[str]) -> list[Path]:
    meta = repo / "eval_result" / policy_slug(policy_name) / ckpt_label / "_meta"
    if meta.is_dir():
        return sorted(meta.glob("*_result.txt"))

    # Legacy: eval_result/{batch}/_meta
    legacy_batch = repo / "eval_result" / ckpt_label / "_meta"
    if legacy_batch.is_dir():
        return sorted(legacy_batch.glob("*_result.txt"))

    # Legacy nested layout
    legacy: list[Path] = []
    policy = policy_slug(policy_name)
    for task in tasks:
        for pol in (policy, "TesserAct_Dual", "DP"):
            for cfg in ("demo_clean",):
                base = repo / "eval_result" / task / pol / cfg
                if not base.is_dir():
                    continue
                for ckpt_dir in base.glob("*"):
                    if not ckpt_dir.is_dir():
                        continue
                    for d in sorted(ckpt_dir.glob(f"{ckpt_label}_*")):
                        rf = d / "_result.txt"
                        if rf.is_file():
                            legacy.append(rf)
    return legacy
