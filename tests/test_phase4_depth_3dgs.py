"""Unit tests for Phase 4: depth-supervised 3DGS metric alignment, loss, and metadata."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

import step3b_depth_supervised_3dgs as s3b  # noqa: E402


class TestPhase4Depth3DGS(unittest.TestCase):
    def setUp(self):
        self.report = {
            "schema_version": "1.0",
            "session_id": "alpha_b_demo",
            "hardware_variant": "alpha_b",
            "calibrated_shots": 3,
            "reliable_shots": 2,
            "mean_rmse_m": 0.024,
            "median_scale_a": 2.4,
            "shots": [
                {"shot_id": "s1", "scale_a": 2.38, "shift_b": 1.1, "reliable": True},
                {"shot_id": "s2", "scale_a": 2.42, "shift_b": 1.12, "reliable": True},
                {"shot_id": "s3", "scale_a": 9.99, "shift_b": 0.0, "reliable": False},
            ],
        }

    def test_metric_scale_uses_reliable_shots_only(self):
        scale = s3b.compute_metric_scale_factor(self.report)
        self.assertAlmostEqual(scale, 2.4, places=3)

        scale_with_sfm = s3b.compute_metric_scale_factor(self.report, sfm_median_depth=1.155)
        self.assertAlmostEqual(scale_with_sfm, 2.0, places=2)

    def test_scale_transforms_preserves_rotation(self):
        rot = [
            [1.0, 0.0, 0.0, 0.5],
            [0.0, 0.866, -0.5, -1.0],
            [0.0, 0.5, 0.866, 2.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
        with tempfile.TemporaryDirectory() as tmp:
            t_in = Path(tmp) / "transforms.json"
            t_out = Path(tmp) / "transforms_metric.json"
            t_in.write_text(json.dumps({"frames": [{"file_path": "a.jpg", "transform_matrix": rot}]}))

            scaled = s3b.scale_transforms_json(t_in, t_out, scale_factor=2.5, hardware_variant="alpha_b")
            self.assertTrue(scaled["metric_scale_applied"])
            self.assertEqual(scaled["hardware_variant"], "alpha_b")

            m = scaled["frames"][0]["transform_matrix"]
            # Translations scaled by 2.5
            self.assertAlmostEqual(m[0][3], 1.25)
            self.assertAlmostEqual(m[1][3], -2.5)
            self.assertAlmostEqual(m[2][3], 5.0)
            # Rotation unchanged
            self.assertAlmostEqual(m[1][1], 0.866)
            self.assertAlmostEqual(m[1][2], -0.5)

    def test_scale_points_xyz(self):
        pts = np.array([[1.0, -2.0, 0.5]], dtype=np.float32)
        out = s3b.scale_points_xyz(pts, 2.0)
        np.testing.assert_allclose(out, [[2.0, -4.0, 1.0]])

    def test_depth_regularization_loss_huber_vs_l1(self):
        target = np.full((16, 16), 2.0, dtype=np.float32)
        # Zero loss when identical
        self.assertEqual(s3b.depth_regularization_loss(target, target, loss_type="huber"), 0.0)
        self.assertEqual(s3b.depth_regularization_loss(target, target, loss_type="l1"), 0.0)

        # With a small error + one large outlier, Huber penalizes less than L1
        rendered = target.copy()
        rendered[0, 0] = 6.0  # outlier +4.0m
        l1 = s3b.depth_regularization_loss(rendered, target, loss_type="l1", weight=1.0)
        huber = s3b.depth_regularization_loss(rendered, target, loss_type="huber", huber_delta=0.1, weight=1.0)
        self.assertGreater(l1, 0.0)
        self.assertGreater(huber, 0.0)
        self.assertLess(huber, l1)

    def test_write_model_metadata_sidecar(self):
        with tempfile.TemporaryDirectory() as tmp:
            meta_path = Path(tmp) / "splat.meta.json"
            meta = s3b.write_model_metadata(
                meta_path, self.report, scale_factor=2.4, model_filename="splat.ply"
            )
            self.assertTrue(meta_path.exists())
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["hardware_variant"], "alpha_b")
            self.assertEqual(loaded["model_file"], "splat.ply")
            self.assertEqual(loaded["calibration_summary"]["reliable_shots"], 2)
            self.assertTrue(loaded["depth_supervision"]["enabled"])
            self.assertEqual(meta["metric_scale_factor"], 2.4)


if __name__ == "__main__":
    unittest.main()
