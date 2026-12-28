"""End-to-end unit tests for Phase 3: Shot Bundle unpacking, Depth Anything V2
synthetic inference, and Alpha-B 64-point RANSAC + Huber metric calibration.
"""

import json
import os
import struct
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

import step2b_depth_anything as s2b  # noqa: E402
import step2c_metric_calibrate as s2c  # noqa: E402


def build_synthetic_alpha_b_bundle(
    zip_path: Path,
    shot_id: str,
    width: int,
    height: int,
    true_a: float,
    true_b: float,
    outlier_indices: list[int],
) -> None:
    """Create a realistic Alpha-B v1 Shot Bundle .zip matching shotStore.ts."""
    rel_depth = s2b.generate_synthetic_depth(width, height)
    pixels = s2c.project_tof8_to_pixels(width, height, cam_fov_h_deg=70.0)

    distances_mm = [0] * 64
    for zone_idx, u, v in pixels:
        d_pred = s2c.sample_depth_patch_median(rel_depth, u, v)
        actual_m = true_a * d_pred + true_b
        distances_mm[zone_idx] = int(round(actual_m * 1000.0))

    # Inject deliberate glass / window outliers
    for idx in outlier_indices:
        distances_mm[idx] = 3950 if idx % 2 == 0 else 450

    sensor_bin = struct.pack("<64H", *distances_mm)

    with tempfile.TemporaryDirectory() as tmp:
        img_path = Path(tmp) / f"{shot_id}.jpg"
        Image.fromarray(np.full((height, width, 3), 128, dtype=np.uint8)).save(img_path)

        manifest = {
            "schema_version": "1.0",
            "session_id": "test_session_01",
            "hardware_variant": "alpha_b",
            "shot_count": 1,
            "shots": [f"shots/{shot_id}.json"],
        }
        shot_meta = {
            "schema_version": "1.0",
            "shot_id": shot_id,
            "hardware_variant": "alpha_b",
            "captured_at_ms": 1798470000000,
            "delta_ms": 12,
            "device_pose": {"pitch_deg": 0.0, "roll_deg": 0.0, "yaw_compass_deg": 0.0},
            "camera_intrinsics": {"resolution": [width, height], "fov_horizontal_deg": 70.0},
            "sensor_data": {
                "format": "vl53l5cx_8x8_u16",
                "file": f"{shot_id}.bin",
                "points_count": 64,
            },
            "files": {"image": f"{shot_id}.jpg"},
        }

        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("manifest.json", json.dumps(manifest))
            zf.writestr(f"shots/{shot_id}.json", json.dumps(shot_meta))
            zf.writestr(f"shots/{shot_id}.bin", sensor_bin)
            zf.write(img_path, f"shots/{shot_id}.jpg")


class TestPhase3Calibration(unittest.TestCase):
    def test_alpha_b_bundle_pipeline_rejects_outliers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            zip_path = root / "bundle_alpha_b.zip"
            bundle_dir = root / "bundle"
            images_dir = root / "images"
            depth_dir = root / "depth_rel"
            metric_dir = root / "depth_metric"

            true_a = 2.4
            true_b = 1.1
            outliers = [0, 1, 2, 7, 8, 15, 24, 31, 40, 47, 56, 63]  # 12/64 outliers

            build_synthetic_alpha_b_bundle(
                zip_path=zip_path,
                shot_id="20261228_160000_001",
                width=640,
                height=360,
                true_a=true_a,
                true_b=true_b,
                outlier_indices=outliers,
            )

            manifest = s2c.unpack_shot_bundle(zip_path, bundle_dir, images_dir=images_dir)
            self.assertEqual(manifest["hardware_variant"], "alpha_b")
            self.assertTrue((images_dir / "20261228_160000_001.jpg").exists())

            saved_depths = s2b.run_depth_inference(images_dir, depth_dir, synthetic=True)
            self.assertEqual(len(saved_depths), 1)

            summary = s2c.calibrate_bundle(bundle_dir, depth_dir, metric_dir)
            self.assertEqual(summary["calibrated_shots"], 1)
            self.assertEqual(summary["reliable_shots"], 1)

            shot_report = summary["shots"][0]
            self.assertAlmostEqual(shot_report["scale_a"], true_a, delta=0.05)
            self.assertAlmostEqual(shot_report["shift_b"], true_b, delta=0.05)
            self.assertGreaterEqual(shot_report["outliers_rejected"], 10)
            self.assertLess(shot_report["residual_rmse_m"], 0.03)

            metric_npy = metric_dir / "20261228_160000_001_metric.npy"
            self.assertTrue(metric_npy.exists())
            arr = np.load(metric_npy)
            self.assertEqual(arr.shape, (360, 640))
            self.assertEqual(arr.dtype, np.float32)

    def test_unpack_rejects_zip_slip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad_zip = root / "evil.zip"
            with zipfile.ZipFile(bad_zip, "w") as zf:
                zf.writestr("../escape.txt", "boom")
            with self.assertRaises(ValueError):
                s2c.unpack_shot_bundle(bad_zip, root / "out")


if __name__ == "__main__":
    unittest.main()
