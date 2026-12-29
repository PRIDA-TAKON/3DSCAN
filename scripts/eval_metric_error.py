#!/usr/bin/env python3
"""Phase 5: Metric error evaluator & variant benchmark tool (Alpha-B / Alpha-A).

Compares predicted metric distances (from calibration reports or *_metric.npy
depth maps) against ground-truth measurements (tape / laser meter JSON or
reference depth maps) and reports MAE, RMSE, Max Error, AbsRel (%), and
pass/fail status against configurable accuracy thresholds.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def compute_error_metrics(pred_m: np.ndarray, gt_m: np.ndarray) -> dict:
    """Compute MAE, RMSE, Max Error, and AbsRel (%) for valid positive pairs."""
    pred = np.asarray(pred_m, dtype=np.float32).ravel()
    gt = np.asarray(gt_m, dtype=np.float32).ravel()
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs gt {gt.shape}")

    mask = np.isfinite(pred) & np.isfinite(gt) & (gt > 0.05) & (pred > 0.05)
    if not np.any(mask):
        raise ValueError("No valid finite positive distance pairs to evaluate")

    diff = pred[mask] - gt[mask]
    abs_err = np.abs(diff)
    mae_m = float(np.mean(abs_err))
    rmse_m = float(np.sqrt(np.mean(diff ** 2)))
    max_err_m = float(np.max(abs_err))
    abs_rel_pct = float(np.mean(abs_err / gt[mask]) * 100.0)
    bias_m = float(np.mean(diff))

    return {
        "count": int(np.sum(mask)),
        "mae_m": round(mae_m, 5),
        "rmse_m": round(rmse_m, 5),
        "max_error_m": round(max_err_m, 5),
        "abs_rel_pct": round(abs_rel_pct, 3),
        "bias_m": round(bias_m, 5),
    }


def evaluate_calibration_report(
    report: dict,
    max_mean_rmse_m: float = 0.08,
    min_reliable_ratio: float = 0.7,
) -> dict:
    """Summarize Phase 3 calibration_report.json quality metrics."""
    calibrated = int(report.get("calibrated_shots", 0))
    reliable = int(report.get("reliable_shots", 0))
    shots = report.get("shots", [])

    rmse_vals = [float(s["residual_rmse_m"]) for s in shots if "residual_rmse_m" in s]
    outlier_rates = [
        float(s["outliers_rejected"]) / max(1, int(s["total_valid"]))
        for s in shots
        if "outliers_rejected" in s and "total_valid" in s
    ]

    mean_rmse_m = round(float(np.mean(rmse_vals)), 5) if rmse_vals else None
    reliable_ratio = round(reliable / calibrated, 4) if calibrated > 0 else 0.0
    mean_outlier_rate = round(float(np.mean(outlier_rates)), 4) if outlier_rates else 0.0

    passed = (
        calibrated > 0
        and mean_rmse_m is not None
        and mean_rmse_m <= max_mean_rmse_m
        and reliable_ratio >= min_reliable_ratio
    )

    return {
        "hardware_variant": report.get("hardware_variant", "unknown"),
        "session_id": report.get("session_id"),
        "calibrated_shots": calibrated,
        "reliable_shots": reliable,
        "reliable_ratio": reliable_ratio,
        "mean_rmse_m": mean_rmse_m,
        "mean_outlier_rate": mean_outlier_rate,
        "passed": passed,
        "thresholds": {
            "max_mean_rmse_m": max_mean_rmse_m,
            "min_reliable_ratio": min_reliable_ratio,
        },
    }


def evaluate_point_measurements(measurements: list[dict], max_rmse_m: float = 0.08) -> dict:
    """Evaluate manual tape/laser ground-truth measurements against predicted distances.

    Each item should contain: {"label": str, "pred_m": float, "gt_m": float}.
    """
    preds = [float(m["pred_m"]) for m in measurements]
    gts = [float(m["gt_m"]) for m in measurements]
    metrics = compute_error_metrics(np.array(preds), np.array(gts))
    metrics["passed"] = metrics["rmse_m"] <= max_rmse_m
    metrics["max_rmse_threshold_m"] = max_rmse_m
    return metrics


def compare_reports(report_a: dict | None, report_b: dict | None) -> str:
    """Render a concise Markdown comparison table for Alpha-A vs Alpha-B."""
    rows = []
    for label, rep in [("Alpha-B (VL53L5CX)", report_b), ("Alpha-A (LD19)", report_a)]:
        if rep is None:
            rows.append(f"| {label} | - | - | - | - | Pending |")
            continue
        summary = evaluate_calibration_report(rep)
        rmse = f"{summary['mean_rmse_m']:.4f} m" if summary["mean_rmse_m"] is not None else "N/A"
        status = "PASS" if summary["passed"] else "WARN"
        rows.append(
            f"| {label} | {summary['reliable_shots']}/{summary['calibrated_shots']} "
            f"| {rmse} | {summary['mean_outlier_rate']*100:.1f}% | {summary['reliable_ratio']*100:.1f}% | {status} |"
        )

    header = (
        "| Variant | Reliable Shots | Mean RMSE | Outlier Rate | Reliability | Status |\n"
        "| :--- | :--- | :--- | :--- | :--- | :--- |\n"
    )
    return header + "\n".join(rows) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate metric depth/calibration accuracy")
    parser.add_argument("--alpha_b_report", type=Path, help="Path to Alpha-B calibration_report.json")
    parser.add_argument("--alpha_a_report", type=Path, help="Optional path to Alpha-A calibration_report.json")
    parser.add_argument("--gt_json", type=Path, help="Optional manual ground-truth measurements JSON")
    parser.add_argument("--pred_npy", type=Path, help="Optional predicted metric depth .npy")
    parser.add_argument("--gt_npy", type=Path, help="Optional ground-truth metric depth .npy")
    parser.add_argument("--out_json", type=Path, help="Optional output JSON report path")
    parser.add_argument("--out_md", type=Path, help="Optional output Markdown comparison path")
    args = parser.parse_args()

    try:
        result: dict = {}

        rep_a = json.loads(args.alpha_a_report.read_text(encoding="utf-8")) if args.alpha_a_report else None
        rep_b = json.loads(args.alpha_b_report.read_text(encoding="utf-8")) if args.alpha_b_report else None

        if rep_b:
            result["alpha_b"] = evaluate_calibration_report(rep_b)
        if rep_a:
            result["alpha_a"] = evaluate_calibration_report(rep_a)
        if args.gt_json:
            gt_items = json.loads(args.gt_json.read_text(encoding="utf-8"))
            result["point_measurements"] = evaluate_point_measurements(gt_items)
        if args.pred_npy and args.gt_npy:
            result["depth_map_metrics"] = compute_error_metrics(np.load(args.pred_npy), np.load(args.gt_npy))

        md = compare_reports(rep_a, rep_b)
        print(md, flush=True)
        print(json.dumps(result, indent=2), flush=True)

        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
        if args.out_md:
            args.out_md.parent.mkdir(parents=True, exist_ok=True)
            args.out_md.write_text(md, encoding="utf-8")
    except Exception as exc:
        print(f"[EVAL] ERROR: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
