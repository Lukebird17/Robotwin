"""Tests for DP multi-task path helpers and zarr merge."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
import zarr

SCRIPT_DIR = os.path.join(os.path.dirname(__file__))
DP_DIR = os.path.join(SCRIPT_DIR, "..", "policy", "DP")
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, DP_DIR)

from dp_multi_paths import (  # noqa: E402
    is_multi_task_enabled,
    multi_ckpt_path,
    multi_zarr_stem,
    parse_tasks,
)
from process_data_multi import merge_task_zarrs  # noqa: E402


def _write_mini_zarr(path: str, episodes: int = 2, steps_per_ep: int = 3) -> None:
    if os.path.exists(path):
        shutil.rmtree(path)
    root = zarr.group(path)
    data = root.create_group("data")
    meta = root.create_group("meta")
    total = episodes * steps_per_ep
    data.create_dataset("head_camera", data=np.zeros((total, 3, 4, 4), dtype=np.uint8))
    data.create_dataset("state", data=np.zeros((total, 14), dtype=np.float32))
    data.create_dataset("action", data=np.zeros((total, 14), dtype=np.float32))
    meta.create_dataset(
        "episode_ends",
        data=np.arange(steps_per_ep, total + 1, steps_per_ep, dtype=np.int64),
    )


class TestDpMultiPaths(unittest.TestCase):
    def test_multi_stem(self):
        self.assertEqual(multi_zarr_stem("demo_aloha_550", 550, num_tasks=3), "multi3t-demo_aloha_550-1650")

    def test_multi_ckpt_path(self):
        path = multi_ckpt_path("/tmp/rt", "demo_aloha_550", 550, 0, "step25000")
        self.assertTrue(path.endswith("multi3t-demo_aloha_550-1650-0/step25000.ckpt"))

    def test_is_multi_task_enabled(self):
        self.assertTrue(is_multi_task_enabled(flag=True))
        self.assertTrue(is_multi_task_enabled(flag="1"))
        self.assertFalse(is_multi_task_enabled(flag=False, env=False))


class TestProcessDataMulti(unittest.TestCase):
    def test_merge_task_zarrs(self):
        with tempfile.TemporaryDirectory() as tmp:
            src_a = os.path.join(tmp, "a.zarr")
            src_b = os.path.join(tmp, "b.zarr")
            dst = os.path.join(tmp, "merged.zarr")
            _write_mini_zarr(src_a, episodes=2, steps_per_ep=3)
            _write_mini_zarr(src_b, episodes=1, steps_per_ep=4)
            stats = merge_task_zarrs([src_a, src_b], dst)
            self.assertEqual(stats["num_episodes"], 3)
            self.assertEqual(stats["num_steps"], 10)
            merged = zarr.open(dst, "r")
            self.assertEqual(int(len(merged["meta"]["episode_ends"])), 3)


if __name__ == "__main__":
    unittest.main()
