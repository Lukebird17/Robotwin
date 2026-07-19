#!/usr/bin/env python3
"""Unit tests for DualSimPolicy closed-loop history window."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

_POLICY_DIR = Path(__file__).resolve().parent
if str(_POLICY_DIR) not in sys.path:
    sys.path.insert(0, str(_POLICY_DIR))

from dual_model import DualSimPolicy, raw16_to_sim_ee  # noqa: E402


def _obs(step: int) -> dict:
    return {"step": step, "endpose": {}, "observation": {}}


class TestWindowForInfer(unittest.TestCase):
    def _policy(self, num_frames: int = 48) -> DualSimPolicy:
        return DualSimPolicy(
            {
                "ckpt_path": "/tmp/dummy.ckpt",
                "num_frames": num_frames,
            }
        )

    def test_single_obs_all_current(self):
        p = self._policy(8)
        p.update_obs(_obs(0))
        w = p._window_for_infer()
        self.assertEqual(len(w), 8)
        self.assertEqual(w[0]["step"], 0)
        self.assertTrue(all(x["step"] == 0 for x in w))

    def test_step30_replan_conditions_on_current_not_start(self):
        p = self._policy(48)
        for s in range(31):
            p.update_obs(_obs(s))
        w = p._window_for_infer()
        self.assertEqual(len(w), 48)
        self.assertEqual(w[0]["step"], 30, "index 0 must be latest obs for i2va pin")
        self.assertEqual(w[1]["step"], 29)
        self.assertEqual(w[2]["step"], 28)
        self.assertNotEqual(w[1]["step"], 0, "must not jump back to episode start at index 1")

    def test_full_history_reverse_recency(self):
        p = self._policy(8)
        for s in range(20):
            p.update_obs(_obs(s))
        w = p._window_for_infer()
        self.assertEqual([x["step"] for x in w], [19, 18, 17, 16, 15, 14, 13, 12])

    def test_raw16_to_sim_ee_layout(self):
        a = np.arange(16, dtype=np.float32)
        out = raw16_to_sim_ee(a)
        self.assertEqual(out.shape, (16,))


if __name__ == "__main__":
    unittest.main()
