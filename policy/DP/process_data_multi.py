#!/usr/bin/env python3
"""Merge per-task DP zarr datasets into one multi-task zarr (Dual-aligned 3-task mix)."""

from __future__ import annotations

import argparse
import os
import shutil
import sys

import numpy as np
import zarr

SCRIPT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "script")
sys.path.insert(0, os.path.abspath(SCRIPT_DIR))
from dp_multi_paths import (  # noqa: E402
    DEFAULT_MULTI3T_TASKS,
    multi_zarr_relpath,
    parse_tasks,
)


def _task_zarr_path(task: str, task_config: str, expert_data_num: int) -> str:
    return f"data/{task}-{task_config}-{expert_data_num}.zarr"


def merge_task_zarrs(src_paths: list[str], dst_path: str) -> dict:
    if os.path.exists(dst_path):
        shutil.rmtree(dst_path)

    keys = ("head_camera", "left_camera", "right_camera", "state", "action")
    chunks_ref: dict[str, tuple] = {}
    compressor_ref = None
    parts: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    episode_ends: list[int] = []
    total = 0
    src_episodes = 0

    for zp in src_paths:
        if not os.path.isdir(zp):
            raise FileNotFoundError(f"missing zarr: {zp}")
        src = zarr.open(zp, mode="r")
        ep_arr = src["meta"]["episode_ends"]
        n_ep = int(len(ep_arr))
        ep_ends = np.asarray(ep_arr[:], dtype=np.int64)
        src_episodes += n_ep

        for k in keys:
            arr = src["data"][k]
            if k not in chunks_ref:
                chunks_ref[k] = tuple(arr.chunks)
                if compressor_ref is None:
                    compressor_ref = arr.compressor

        for i in range(n_ep):
            start = 0 if i == 0 else int(ep_ends[i - 1])
            end = int(ep_ends[i])
            for k in keys:
                parts[k].append(np.asarray(src["data"][k][start:end]))
            total += end - start
            episode_ends.append(total)

    if not episode_ends:
        raise RuntimeError("no episodes merged")

    root = zarr.group(dst_path)
    data_grp = root.create_group("data")
    meta_grp = root.create_group("meta")
    compressor = compressor_ref or zarr.Blosc(cname="zstd", clevel=3, shuffle=1)

    for k in keys:
        merged = np.concatenate(parts[k], axis=0)
        chunk = chunks_ref.get(k) or (100,) + merged.shape[1:]
        data_grp.create_dataset(
            k,
            data=merged,
            chunks=chunk,
            dtype=merged.dtype,
            overwrite=True,
            compressor=compressor,
        )

    meta_grp.create_dataset(
        "episode_ends",
        data=np.asarray(episode_ends, dtype=np.int64),
        dtype="int64",
        overwrite=True,
        compressor=compressor,
    )

    stats = {
        "dst_path": dst_path,
        "source_zarrs": src_paths,
        "num_episodes": src_episodes,
        "num_steps": total,
        "episode_ends": episode_ends,
    }
    return stats


def main() -> None:
    p = argparse.ArgumentParser(description="Merge per-task DP zarr into multi3t zarr.")
    p.add_argument("--task-config", default=os.environ.get("TASK_CONFIG", "demo_aloha_550"))
    p.add_argument("--expert-data-num", type=int, default=int(os.environ.get("EXPERT_DATA_NUM", "550")))
    p.add_argument("--tasks", default=os.environ.get("TASKS", ",".join(DEFAULT_MULTI3T_TASKS)))
    p.add_argument("--output", default="", help="Override output zarr path (relative to policy/DP).")
    args = p.parse_args()

    tasks = parse_tasks(args.tasks)
    rel_out = args.output or multi_zarr_relpath(
        args.task_config, args.expert_data_num, num_tasks=len(tasks)
    )
    dst_path = rel_out

    src_paths = [
        _task_zarr_path(task, args.task_config, args.expert_data_num) for task in tasks
    ]
    missing = [p for p in src_paths if not os.path.isdir(p)]
    if missing:
        raise SystemExit(
            "missing per-task zarr (run process_data.sh first):\n  " + "\n  ".join(missing)
        )

    stats = merge_task_zarrs(src_paths, dst_path)
    print(
        f"[process_data_multi] wrote {dst_path}: "
        f"{stats['num_episodes']} episodes, {stats['num_steps']} steps "
        f"from {len(src_paths)} task zarr(s)"
    )


if __name__ == "__main__":
    main()
