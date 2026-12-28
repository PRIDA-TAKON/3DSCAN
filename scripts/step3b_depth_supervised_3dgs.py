#!/usr/bin/env python3
"""Step 3B: Depth-Supervised 3DGS helpers & metric scale alignment.

Connects Phase 3 calibrated metric depth outputs (calibration_report.json and
<shot_id>_metric.npy) into Phase 4 3DGS training & export:
  1. Compute robust global metric scale factor from reliable shots.
  2. Scale SfM camera translations in transforms.json and sparse XYZ points
     into metric meters while preserving rotation matrices.
  3. Compute L1 / Huber depth regularization loss between rendered depth and
     calibrated metric depth maps.
  4. Write model metadata sidecar (<model>.meta.json) recording
     hardware_variant ("alpha_b" | "alpha_a") and calibration quality metrics.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def compute_metric_scale_factor(
    calibration_report: dict,
    sfm_median_depth: float | None = None,
) -> float:
    """Derive a positive global metric scale factor from calibration_report.json.

    Uses only reliable shots when available; falls back to all calibrated shots.
    If sfm_median_depth is provided (> 0), scales relative to median predicted
    metric depth; otherwise returns median_scale_a.
    """
    shots = calibration_report.get("shots", [])
    reliable = [s for s in shots if s.get("reliable")]
    pool = reliable if reliable else shots

    if not pool:
        return 1.0

    if sfm_median_depth is not None and sfm_median_depth > 1e-6:
        # Approximate metric depth per shot at mid normalized depth (0.5)
        est_depths = [
            float(s["scale_a"]) * 0.5 + float(s["shift_b"])
            for s in pool
            if (float(s["scale_a"]) * 0.5 + float(s["shift_b"])) > 0.05
        ]
        if est_depths:
            return round(float(np.median(est_depths)) / float(sfm_median_depth), 6)

    scales = [float(s["scale_a"]) for s in pool if float(s.get("scale_a", 0.0)) > 1e-6]
    if not scales:
        return 1.0
    return round(float(np.median(scales)), 6)


def scale_points_xyz(points_xyz: np.ndarray, scale_factor: float) -> np.ndarray:
    """Scale sparse/dense 3D point coordinates (N, 3) into metric units."""
    if scale_factor <= 0:
        raise ValueError(f"scale_factor must be positive, got {scale_factor}")
    return (np.asarray(points_xyz, dtype=np.float32) * float(scale_factor)).astype(np.float32)


def scale_transforms_json(
    transforms_in: Path,
    transforms_out: Path,
    scale_factor: float,
    hardware_variant: str = "alpha_b",
) -> dict:
    """Scale camera translation vectors in Nerfstudio transforms.json into meters.

    Preserves the 3x3 rotation block of each frame's transform_matrix.
    """
    if scale_factor <= 0:
        raise ValueError(f"scale_factor must be positive, got {scale_factor}")

    data = json.loads(transforms_in.read_text(encoding="utf-8"))
    for frame in data.get("frames", []):
        mat = frame.get("transform_matrix")
        if mat and len(mat) >= 3:
            for row in range(3):
                mat[row][3] = float(mat[row][3]) * float(scale_factor)

    data["metric_scale_applied"] = True
    data["metric_scale_factor"] = float(scale_factor)
    data["hardware_variant"] = hardware_variant

    transforms_out.parent.mkdir(parents=True, exist_ok=True)
    transforms_out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(
        f"[3DGS-ALIGN] Scaled {len(data.get('frames', []))} frames by {scale_factor:.6f} -> {transforms_out}",
        flush=True,
    )
    return data


def depth_regularization_loss(
    rendered_depth: np.ndarray,
    target_metric_depth: np.ndarray,
    valid_mask: np.ndarray | None = None,
    loss_type: str = "huber",
    huber_delta: float = 0.1,
    weight: float = 0.1,
) -> float:
    """Compute weighted L1 or Huber depth regularization loss (in meters).

    Used to supervise 3DGS geometry against calibrated metric depth maps,
    suppressing wall warping and floating Gaussians on textureless surfaces.
    """
    rendered = np.asarray(rendered_depth, dtype=np.float32)
    target = np.asarray(target_metric_depth, dtype=np.float32)
    if rendered.shape != target.shape:
        raise ValueError(f"Shape mismatch: rendered {rendered.shape} vs target {target.shape}")

    if valid_mask is None:
        mask = np.isfinite(rendered) & np.isfinite(target) & (target > 0.05) & (target < 50.0)
    else:
        mask = np.asarray(valid_mask, dtype=bool) & np.isfinite(rendered) & np.isfinite(target)

    if not np.any(mask):
        return 0.0

    err = np.abs(rendered[mask] - target[mask])
    if loss_type == "l1":
        loss = float(np.mean(err))
    elif loss_type == "huber":
        quad = np.minimum(err, huber_delta)
        lin = err - quad
        loss = float(np.mean(0.5 * (quad ** 2) / huber_delta + lin))
    else:
        raise ValueError(f"Unsupported loss_type: {loss_type} (use 'l1' or 'huber')")

    return round(loss * float(weight), 6)


def write_model_metadata(
    meta_output_path: Path,
    calibration_report: dict,
    scale_factor: float,
    model_filename: str | None = None,
    extra: dict | None = None,
) -> dict:
    """Write sidecar metadata JSON alongside exported .ply / .splat model."""
    metadata = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "hardware_variant": calibration_report.get("hardware_variant", "alpha_b"),
        "session_id": calibration_report.get("session_id"),
        "model_file": model_filename,
        "metric_scale_factor": float(scale_factor),
        "calibration_summary": {
            "calibrated_shots": calibration_report.get("calibrated_shots", 0),
            "reliable_shots": calibration_report.get("reliable_shots", 0),
            "mean_rmse_m": calibration_report.get("mean_rmse_m"),
            "median_scale_a": calibration_report.get("median_scale_a"),
        },
        "depth_supervision": {
            "enabled": True,
            "loss_type": "huber",
            "huber_delta_m": 0.1,
        },
    }
    if extra:
        metadata.update(extra)

    meta_output_path.parent.mkdir(parents=True, exist_ok=True)
    meta_output_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[3DGS-META] Wrote model metadata -> {meta_output_path}", flush=True)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Align SfM transforms & write depth-supervised 3DGS metadata")
    parser.add_argument("--calibration_report", required=True, type=Path)
    parser.add_argument("--transforms_in", type=Path, help="Input Nerfstudio transforms.json")
    parser.add_argument("--transforms_out", type=Path, help="Output metric-scaled transforms.json")
    parser.add_argument("--sfm_median_depth", type=float, default=None)
    parser.add_argument("--meta_out", type=Path, help="Output model sidecar .meta.json path")
    parser.add_argument("--model_file", type=str, default=None)
    args = parser.parse_args()

    try:
        report = json.loads(args.calibration_report.read_text(encoding="utf-8"))
        scale = compute_metric_scale_factor(report, sfm_median_depth=args.sfm_median_depth)
        variant = report.get("hardware_variant", "alpha_b")
        print(f"[3DGS-ALIGN] variant={variant} computed scale_factor={scale}", flush=True)

        if args.transforms_in and args.transforms_out and args.transforms_in.exists():
            scale_transforms_json(args.transforms_in, args.transforms_out, scale, hardware_variant=variant)

        if args.meta_out:
            write_model_metadata(args.meta_out, report, scale_factor=scale, model_filename=args.model_file)
    except Exception as exc:
        print(f"[3DGS-ALIGN] ERROR: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
