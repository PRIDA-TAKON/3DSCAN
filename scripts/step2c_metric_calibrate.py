#!/usr/bin/env python3
"""Step 2C: Metric scale calibration from sensor bundles (Alpha-B & Alpha-A hook).

Supports:
- Unpacking unified Shot Bundle (.zip) v1 into images/ and shots/
- Variant Alpha-B (VL53L5CX 8x8 Multi-Zone ToF):
    Projects 64 zones onto image pixel coordinates (45°x45° ToF FoV vs camera FoV)
    and fits Z_metric = a * D_pred + b using deterministic RANSAC + Huber IRLS
    to reject glass / window / out-of-range outliers.
- Variant Alpha-A (LD19 360° LiDAR): strategy hook for future phase.

Outputs per-shot calibrated metric depth maps (<shot_id>_metric.npy in meters)
and calibration_report.json with quality metrics (inliers, scale_a, shift_b, RMSE).
"""

import argparse
import json
import math
import shutil
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np

TOF8_MIN_VALID_MM = 20.0
TOF8_MAX_VALID_MM = 4000.0
TOF8_FOV_DEG = (45.0, 45.0)
GRID_SIZE = 8


def unpack_shot_bundle(zip_path: Path, bundle_dir: Path, images_dir: Path | None = None) -> dict:
    """Safely extract a Shot Bundle .zip and optionally copy RGB images to images_dir."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    bundle_root = bundle_dir.resolve()

    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target = (bundle_root / member.filename).resolve()
            if not str(target).startswith(str(bundle_root)):
                raise ValueError(f"Unsafe zip path detected: {member.filename}")
        zf.extractall(bundle_root)

    manifest_path = bundle_root / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest.json not found in bundle {zip_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if images_dir is not None:
        images_dir.mkdir(parents=True, exist_ok=True)
        for shot_rel in manifest.get("shots", []):
            shot_meta_path = bundle_root / shot_rel
            if not shot_meta_path.exists():
                continue
            shot_meta = json.loads(shot_meta_path.read_text(encoding="utf-8"))
            img_name = shot_meta.get("files", {}).get("image")
            if img_name:
                src_img = shot_meta_path.parent / img_name
                if src_img.exists():
                    shutil.copy2(src_img, images_dir / src_img.name)

    return manifest


def load_tof8_distances_mm(shot_meta: dict, shot_dir: Path) -> np.ndarray:
    """Load 64 zone distances (mm) from metadata JSON or binary .bin file."""
    sensor_data = shot_meta.get("sensor_data", {})
    if "distances_mm" in sensor_data and len(sensor_data["distances_mm"]) == 64:
        return np.array(sensor_data["distances_mm"], dtype=np.float32)

    bin_name = sensor_data.get("file")
    if bin_name:
        bin_path = shot_dir / bin_name
        raw = bin_path.read_bytes()
        if len(raw) < 128:
            raise ValueError(f"TOF8 binary too short ({len(raw)} bytes): {bin_path}")
        vals = struct.unpack("<64H", raw[:128])
        return np.array(vals, dtype=np.float32)

    raise ValueError("Shot metadata missing both distances_mm and sensor_data.file")


def project_tof8_to_pixels(
    width: int,
    height: int,
    cam_fov_h_deg: float = 70.0,
    tof_fov_deg: tuple[float, float] = TOF8_FOV_DEG,
) -> list[tuple[int, int, int]]:
    """Project 8x8 ToF zone centers onto image pixel coordinates (zone_idx, u, v)."""
    fov_hx = math.radians(cam_fov_h_deg / 2.0)
    fx = (width / 2.0) / math.tan(fov_hx)
    fy = fx  # square pixels assumption
    cx, cy = width / 2.0, height / 2.0

    tof_hx = math.radians(tof_fov_deg[0] / 2.0)
    tof_hy = math.radians(tof_fov_deg[1] / 2.0)

    coords: list[tuple[int, int, int]] = []
    for row in range(GRID_SIZE):
        # Normalized vertical angle in [-1, 1] at center of each row bin
        ny = -1.0 + (2.0 * (row + 0.5)) / GRID_SIZE
        ay = ny * tof_hy
        v = int(round(cy + fy * math.tan(ay)))
        for col in range(GRID_SIZE):
            nx = -1.0 + (2.0 * (col + 0.5)) / GRID_SIZE
            ax = nx * tof_hx
            u = int(round(cx + fx * math.tan(ax)))
            if 0 <= u < width and 0 <= v < height:
                coords.append((row * GRID_SIZE + col, u, v))
    return coords


def sample_depth_patch_median(depth_map: np.ndarray, u: int, v: int, radius: int = 4) -> float:
    """Robustly sample relative depth at (u, v) using a small median patch."""
    h, w = depth_map.shape
    x0, x1 = max(0, u - radius), min(w, u + radius + 1)
    y0, y1 = max(0, v - radius), min(h, v + radius + 1)
    return float(np.median(depth_map[y0:y1, x0:x1]))


def fit_affine_ransac_huber(
    pred: np.ndarray,
    actual_m: np.ndarray,
    inlier_thresh_m: float = 0.15,
    max_iters: int = 200,
    huber_delta: float = 0.10,
    seed: int = 42,
) -> dict:
    """Fit actual_m = a * pred + b with deterministic RANSAC + Huber IRLS refinement."""
    n = len(pred)
    if n < 2:
        raise ValueError(f"Need at least 2 valid points for affine calibration, got {n}")

    rng = np.random.default_rng(seed)
    best_inliers = np.zeros(n, dtype=bool)
    best_score = (-1, float("inf"))

    for _ in range(max_iters):
        i, j = rng.choice(n, size=2, replace=False)
        dx = float(pred[j] - pred[i])
        if abs(dx) < 1e-6:
            continue
        a = float(actual_m[j] - actual_m[i]) / dx
        b = float(actual_m[i] - a * pred[i])

        residuals = np.abs((a * pred + b) - actual_m)
        inliers = residuals <= inlier_thresh_m
        count = int(np.sum(inliers))
        if count == 0:
            continue
        mean_err = float(np.mean(residuals[inliers]))
        score = (count, -mean_err)
        if score > best_score:
            best_score = score
            best_inliers = inliers

    if int(np.sum(best_inliers)) < 2:
        # Fallback to OLS on all valid points if RANSAC found no consensus
        best_inliers = np.ones(n, dtype=bool)

    x_in = pred[best_inliers]
    y_in = actual_m[best_inliers]

    # Huber IRLS refinement (5 iterations)
    weights = np.ones_like(x_in)
    a, b = 1.0, 0.0
    for _ in range(5):
        w_sum = np.sum(weights)
        if w_sum < 1e-9:
            break
        x_mean = np.sum(weights * x_in) / w_sum
        y_mean = np.sum(weights * y_in) / w_sum
        denom = float(np.sum(weights * (x_in - x_mean) ** 2))
        if denom < 1e-9:
            a = 0.0
            b = float(y_mean)
            break
        a = float(np.sum(weights * (x_in - x_mean) * (y_in - y_mean)) / denom)
        b = float(y_mean - a * x_mean)
        res = np.abs((a * x_in + b) - y_in)
        weights = np.where(res <= huber_delta, 1.0, huber_delta / np.maximum(res, 1e-6))

    inlier_res = (a * x_in + b) - y_in
    rmse_m = float(np.sqrt(np.mean(inlier_res ** 2)))
    mae_m = float(np.mean(np.abs(inlier_res)))

    return {
        "scale_a": round(a, 6),
        "shift_b": round(b, 6),
        "inliers": int(np.sum(best_inliers)),
        "total_valid": int(n),
        "outliers_rejected": int(n - np.sum(best_inliers)),
        "residual_rmse_m": round(rmse_m, 5),
        "residual_mae_m": round(mae_m, 5),
    }


def calibrate_alpha_b_shot(shot_meta: dict, shot_dir: Path, depth_map: np.ndarray) -> tuple[np.ndarray, dict]:
    """Calibrate a single Alpha-B shot's relative depth map to metric meters."""
    height, width = depth_map.shape
    cam_fov_h = float(shot_meta.get("camera_intrinsics", {}).get("fov_horizontal_deg", 70.0))
    distances_mm = load_tof8_distances_mm(shot_meta, shot_dir)
    pixels = project_tof8_to_pixels(width, height, cam_fov_h_deg=cam_fov_h)

    pred_samples: list[float] = []
    actual_samples_m: list[float] = []
    for zone_idx, u, v in pixels:
        d_mm = float(distances_mm[zone_idx])
        if TOF8_MIN_VALID_MM < d_mm <= TOF8_MAX_VALID_MM:
            pred_samples.append(sample_depth_patch_median(depth_map, u, v))
            actual_samples_m.append(d_mm / 1000.0)

    fit = fit_affine_ransac_huber(
        np.array(pred_samples, dtype=np.float32),
        np.array(actual_samples_m, dtype=np.float32),
    )

    metric_depth = np.clip(fit["scale_a"] * depth_map + fit["shift_b"], 0.05, 50.0).astype(np.float32)
    report = {
        "shot_id": shot_meta.get("shot_id", shot_dir.name),
        "hardware_variant": "alpha_b",
        **fit,
        "reliable": fit["inliers"] >= 15 and fit["residual_rmse_m"] <= 0.15,
    }
    return metric_depth, report


def calibrate_bundle(bundle_dir: Path, depth_dir: Path, output_dir: Path) -> dict:
    """Calibrate all shots in an unpacked Shot Bundle directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = bundle_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    variant = manifest.get("hardware_variant", "alpha_b")

    shot_reports: list[dict] = []
    for shot_rel in manifest.get("shots", []):
        shot_meta_path = bundle_dir / shot_rel
        shot_meta = json.loads(shot_meta_path.read_text(encoding="utf-8"))
        shot_id = shot_meta["shot_id"]
        img_stem = Path(shot_meta["files"]["image"]).stem
        depth_path = depth_dir / f"{img_stem}.npy"
        if not depth_path.exists():
            print(f"[CALIB] Skipping {shot_id}: missing depth map {depth_path}", flush=True)
            continue

        rel_depth = np.load(depth_path).astype(np.float32)
        shot_variant = shot_meta.get("hardware_variant", variant)

        if shot_variant == "alpha_b":
            metric_depth, report = calibrate_alpha_b_shot(shot_meta, shot_meta_path.parent, rel_depth)
        elif shot_variant == "alpha_a":
            raise NotImplementedError(
                "Alpha-A LD19 extrinsic calibration strategy is scheduled after Alpha-B validation."
            )
        else:
            raise ValueError(f"Unsupported hardware_variant: {shot_variant}")

        np.save(output_dir / f"{shot_id}_metric.npy", metric_depth)
        shot_reports.append(report)

    rmse_vals = [r["residual_rmse_m"] for r in shot_reports]
    summary = {
        "schema_version": "1.0",
        "session_id": manifest.get("session_id"),
        "hardware_variant": variant,
        "calibrated_shots": len(shot_reports),
        "mean_rmse_m": round(float(np.mean(rmse_vals)), 5) if rmse_vals else None,
        "median_scale_a": round(float(np.median([r["scale_a"] for r in shot_reports])), 6) if shot_reports else None,
        "reliable_shots": sum(1 for r in shot_reports if r.get("reliable")),
        "shots": shot_reports,
    }

    report_path = output_dir / "calibration_report.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[CALIB] Wrote {report_path} ({summary['calibrated_shots']} shots)", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate relative depth maps to metric meters")
    parser.add_argument("--bundle_zip", type=Path, help="Optional .zip Shot Bundle to unpack first")
    parser.add_argument("--bundle_dir", required=True, type=Path, help="Directory for unpacked Shot Bundle")
    parser.add_argument("--images_dir", type=Path, help="Optional directory to copy extracted RGB images")
    parser.add_argument("--depth_dir", type=Path, help="Directory containing relative depth .npy maps")
    parser.add_argument("--output_dir", type=Path, help="Directory to write calibrated metric depth maps")
    parser.add_argument("--unpack_only", action="store_true", help="Only unpack bundle_zip and copy images")
    args = parser.parse_args()

    try:
        if args.bundle_zip:
            unpack_shot_bundle(args.bundle_zip, args.bundle_dir, images_dir=args.images_dir)
            print(f"[CALIB] Unpacked bundle {args.bundle_zip} -> {args.bundle_dir}", flush=True)
        if args.unpack_only:
            return
        if not args.depth_dir or not args.output_dir:
            raise ValueError("--depth_dir and --output_dir are required unless --unpack_only is set")
        calibrate_bundle(args.bundle_dir, args.depth_dir, args.output_dir)
    except Exception as exc:
        print(f"[CALIB] ERROR: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
