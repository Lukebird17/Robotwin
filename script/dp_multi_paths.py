"""Naming helpers for DP multi-task (3-task merged) training aligned with Dual."""

from __future__ import annotations

import os

DEFAULT_MULTI3T_TASKS = (
    "move_playingcard_away",
    "place_object_stand",
    "turn_switch",
)


def parse_tasks(raw: str | None = None) -> tuple[str, ...]:
    text = (raw or os.environ.get("TASKS") or ",".join(DEFAULT_MULTI3T_TASKS)).strip()
    return tuple(t.strip() for t in text.replace(",", " ").split() if t.strip())


def multi_zarr_stem(
    task_config: str,
    expert_data_num: int,
    *,
    num_tasks: int | None = None,
) -> str:
    n_tasks = num_tasks if num_tasks is not None else len(parse_tasks())
    total_eps = int(expert_data_num) * int(n_tasks)
    return f"multi3t-{task_config}-{total_eps}"


def multi_zarr_relpath(
    task_config: str,
    expert_data_num: int,
    *,
    num_tasks: int | None = None,
) -> str:
    return f"data/{multi_zarr_stem(task_config, expert_data_num, num_tasks=num_tasks)}.zarr"


def multi_ckpt_stem(
    task_config: str,
    expert_data_num: int,
    seed: int,
    *,
    num_tasks: int | None = None,
) -> str:
    return f"{multi_zarr_stem(task_config, expert_data_num, num_tasks=num_tasks)}-{int(seed)}"


def multi_ckpt_dir(
    repo_root: str,
    task_config: str,
    expert_data_num: int,
    seed: int,
    *,
    num_tasks: int | None = None,
) -> str:
    return os.path.join(
        repo_root,
        "policy",
        "DP",
        "checkpoints",
        multi_ckpt_stem(task_config, expert_data_num, seed, num_tasks=num_tasks),
    )


def multi_ckpt_path(
    repo_root: str,
    task_config: str,
    expert_data_num: int,
    seed: int,
    checkpoint_num: str,
    *,
    num_tasks: int | None = None,
) -> str:
    ckpt_num = checkpoint_num if str(checkpoint_num).endswith(".ckpt") else f"{checkpoint_num}.ckpt"
    return os.path.join(
        multi_ckpt_dir(repo_root, task_config, expert_data_num, seed, num_tasks=num_tasks),
        ckpt_num,
    )


def is_multi_task_enabled(
    *,
    env: bool = True,
    ckpt_setting: str | None = None,
    flag: str | bool | None = None,
) -> bool:
    if flag is not None:
        if isinstance(flag, bool):
            return flag
        return str(flag).strip().lower() in ("1", "true", "yes", "on")
    if ckpt_setting and str(ckpt_setting).startswith("multi3t"):
        return True
    if not env:
        return False
    return (os.environ.get("DP_MULTI_TASK") or "").strip().lower() in ("1", "true", "yes", "on")
