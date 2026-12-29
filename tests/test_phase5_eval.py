"""Unit tests for Phase 5 metric error evaluator and variant comparison."""

import os
import sys
import unittest

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

import eval_metric_error as ev  # noqa: E402


class TestPhase5Eval(unittest.TestCase):
    def test_compute_error_metrics(self):
        gt = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        pred = np.array([1.02, 1.98, 3.04, 3.96], dtype=np.float32)
        m = ev.compute_error_metrics(pred, gt)
        self.assertEqual(m["count"], 4)
        self.assertAlmostEqual(m["mae_m"], 0.03, places=4)
        self.assertAlmostEqual(m["max_error_m"], 0.04, places=4)
        self.assertAlmostEqual(m["bias_m"], 0.0, places=4)
        self.assertLess(m["abs_rel_pct"], 2.0)

    def test_evaluate_point_measurements_pass_and_fail(self):
        good = [
            {"label": "wall_a", "pred_m": 2.41, "gt_m": 2.40},
            {"label": "wall_b", "pred_m": 3.12, "gt_m": 3.10},
        ]
        bad = [
            {"label": "glass", "pred_m": 3.90, "gt_m": 2.40},
        ]
        self.assertTrue(ev.evaluate_point_measurements(good)["passed"])
        self.assertFalse(ev.evaluate_point_measurements(bad)["passed"])

    def test_evaluate_and_compare_reports(self):
        rep_b = {
            "hardware_variant": "alpha_b",
            "session_id": "s_demo",
            "calibrated_shots": 2,
            "reliable_shots": 2,
            "shots": [
                {"residual_rmse_m": 0.025, "outliers_rejected": 4, "total_valid": 64},
                {"residual_rmse_m": 0.035, "outliers_rejected": 8, "total_valid": 64},
            ],
        }
        summary = ev.evaluate_calibration_report(rep_b)
        self.assertTrue(summary["passed"])
        self.assertAlmostEqual(summary["mean_rmse_m"], 0.03, places=4)
        self.assertAlmostEqual(summary["reliable_ratio"], 1.0, places=4)

        md = ev.compare_reports(report_a=None, report_b=rep_b)
        self.assertIn("Alpha-B (VL53L5CX)", md)
        self.assertIn("PASS", md)
        self.assertIn("Pending", md)


if __name__ == "__main__":
    unittest.main()
