"""Regression checks for future independence and bounded window allocation."""

from __future__ import annotations

from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from src.config import make_config
from src.temporal_windows import CausalWindowPlan, enforce_tensor_budget


def samples(days=7, cases=("A",)):
    return [SimpleNamespace(case_id=case, source_start=pd.Timestamp("2024-01-01") + pd.Timedelta(days=day),
                            source_end=pd.Timestamp("2024-01-01 23:00") + pd.Timedelta(days=day),
                            target_time=pd.Timestamp("2024-01-02") + pd.Timedelta(days=day))
            for case in cases for day in range(days)]


class TemporalWindowTests(unittest.TestCase):
    def test_past_notebook_layout_matches_literal_hstack_for_complete_history(self):
        items = samples()
        values = np.arange(7 * 3 * 2).reshape(7, 3, 2).astype(np.float32)
        plan = CausalWindowPlan(items, 5)
        actual = plan.batch(values, np.array([4, 5]), layout="notebook")
        expected = np.stack([np.concatenate(list(values[i-4:i+1]), axis=0).reshape(3, 10) for i in (4, 5)])
        np.testing.assert_array_equal(actual, expected)

    def test_future_values_do_not_change_earlier_windows_and_cases_never_mix(self):
        items = samples(7, ("A", "B"))
        values = np.arange(14 * 3 * 2).reshape(14, 3, 2).astype(np.float32)
        plan = CausalWindowPlan(items, 5)
        before = plan.batch(values, np.array([2, 9]), output_2d=True)
        changed = values.copy()
        changed[3:7], changed[10:] = 1e6, -1e6
        np.testing.assert_array_equal(before, plan.batch(changed, np.array([2, 9]), output_2d=True))
        self.assertEqual(plan.history_indices[7].tolist(), [7] * 5)
        self.assertEqual(plan.history_indices[0].tolist(), [0] * 5)
        self.assertEqual(plan.history_indices[2].tolist(), [0, 0, 0, 1, 2])

    def test_channel_layout_and_batch_partition_invariance(self):
        values = np.arange(7 * 3 * 2).reshape(7, 3, 2).astype(np.float32)
        plan = CausalWindowPlan(samples(), 3)
        all_rows = np.arange(7)
        whole = plan.batch(values, all_rows, layout="channels", output_2d=True)
        batches = np.concatenate([plan.batch(values, all_rows[i:i+2], layout="channels", output_2d=True) for i in range(0, 7, 2)])
        np.testing.assert_array_equal(whole, batches)
        np.testing.assert_array_equal(whole[3, 1, 0], values[[1, 2, 3], 1, 0])
        self.assertEqual(plan.history_indices.nbytes, 7 * 3 * 8)

    def test_gaps_future_observations_and_invalid_indices_fail(self):
        items = samples()
        with self.assertRaisesRegex(ValueError, "consecutive"):
            CausalWindowPlan(items[:2] + items[3:], 3)
        items[0].source_end = items[0].target_time
        with self.assertRaisesRegex(ValueError, "before"):
            CausalWindowPlan(items, 1)
        plan = CausalWindowPlan(samples(), 1)
        with self.assertRaises(ValueError):
            plan.batch(np.ones((7, 3, 2)), np.array([1.5]))
        with self.assertRaises(ValueError):
            plan.batch(np.ones((7, 3, 2)), np.array([-1]))

    def test_tensor_budget_fails_before_window_materialization(self):
        cfg = make_config("sliding", {"max_tensor_mb": 1, "batch_size": 4})
        with self.assertRaises(MemoryError):
            enforce_tensor_budget((200, 1440, 29), cfg)
        self.assertGreater(enforce_tensor_budget((1, 4, 2), cfg), 0)
        with self.assertRaises(MemoryError):
            enforce_tensor_budget((1, 4, 2), cfg, batch_size=100000)


if __name__ == "__main__":
    unittest.main()
