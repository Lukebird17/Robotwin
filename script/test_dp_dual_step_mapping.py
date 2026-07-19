"""Tests for DP <-> dual grad-step checkpoint alignment."""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from dp_dual_step_mapping import (  # noqa: E402
    compute_milestones,
    dual_step_to_dp_epoch_grad,
    dual_step_to_dp_epoch_fraction,
)


class TestDpDualStepMapping(unittest.TestCase):
    def test_grad_mode_epochs(self):
        self.assertEqual(dual_step_to_dp_epoch_grad(10000, batches_per_epoch=471), 21)
        self.assertEqual(dual_step_to_dp_epoch_grad(25000, batches_per_epoch=471), 53)

    def test_fraction_mode_epochs(self):
        self.assertEqual(
            dual_step_to_dp_epoch_fraction(10000, dual_ref_max=50000, dp_num_epochs=600),
            120,
        )

    def test_compute_milestones_grad(self):
        ms = compute_milestones(
            [10000, 20000],
            mode="grad_steps",
            batches_per_epoch=471,
            dual_ref_max=50000,
        )
        self.assertEqual(ms[0].dp_epoch, 21)
        self.assertEqual(ms[0].dp_grad_steps_approx, 10000)
        self.assertEqual(ms[0].alias, "step10000")
        self.assertEqual(ms[1].dp_grad_steps_approx, 20000)


if __name__ == "__main__":
    unittest.main()
