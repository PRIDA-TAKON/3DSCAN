#!/usr/bin/env python3
"""Step 2B: Dense relative depth inference using Depth Anything V2.

Produces per-image float32 depth maps (<stem>.npy normalized to [0.0, 1.0])
consumed by scripts/step2c_metric_calibrate.py.

On GPU workers (RunPod / Cloud Run), loads HuggingFace transformers pipeline
for Depth Anything V2. When --synthetic is passed (e.g. unit tests / CPU CI
without torch weights), generates deterministic synthetic depth planes.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
DEFAULT_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"


def normalize_depth(depth: np.ndarray) -> np.ndarray:
    """Normalize a 2D depth array to float32 in [0.0, 1.0]."""
    arr = depth.astype(np.float32)
    d_min = float(np.nanmin(arr))
    d_max = float(np.nanmax(arr))
    if d_max - d_min < 1e-6:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - d_min) / (d_max - d_min)


def save_depth_preview(norm_depth: np.ndarray, out_path: Path) -> None:
    """Save 16-bit grayscale preview PNG of normalized depth."""
    arr16 = np.clip(norm_depth * 65535.0, 0, 65535).astype(np.uint16)
    Image.fromarray(arr16, mode="I;16").save(out_path)


def generate_synthetic_depth(width: int, height: int) -> np.ndarray:
    """Deterministic slanted plane depth in [0.0, 1.0] for CI/testing."""
    xs = np.linspace(0.0, 1.0, width, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, height, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xs, ys)
    # Closer on left/center, farther on right
    depth = 0.25 + 0.55 * grid_x + 0.15 * np.abs(grid_y - 0.5)
    return normalize_depth(depth)


def run_depth_inference(
    images_dir: Path,
    output_dir: Path,
    model_name: str = DEFAULT_MODEL,
    synthetic: bool = False,
    save_png: bool = False,
) -> list[Path]:
    """Run Depth Anything V2 (or synthetic fallback) over images_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not image_paths:
        raise FileNotFoundError(f"No images found in {images_dir}")

    estimator = None
    if not synthetic:
        try:
            import torch
            from transformers import pipeline

            device = 0 if torch.cuda.is_available() else -1
            estimator = pipeline(task="depth-estimation", model=model_name, device=device)
            print(f"[DEPTH] Loaded {model_name} on device={device}", flush=True)
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch / transformers not installed. Install GPU worker deps or run with --synthetic."
            ) from exc

    saved: list[Path] = []
    for img_path in image_paths:
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
            width, height = rgb.size

            if synthetic:
                norm_depth = generate_synthetic_depth(width, height)
            else:
                result = estimator(rgb)
                pred_np = np.array(result["predicted_depth"], dtype=np.float32)
                if pred_np.ndim == 3:
                    pred_np = pred_np[0]
                if pred_np.shape != (height, width):
                    resized = Image.fromarray(pred_np).resize((width, height), Image.BILINEAR)
                    pred_np = np.array(resized, dtype=np.float32)
                norm_depth = normalize_depth(pred_np)

        out_npy = output_dir / f"{img_path.stem}.npy"
        np.save(out_npy, norm_depth)
        saved.append(out_npy)

        if save_png:
            save_depth_preview(norm_depth, output_dir / f"{img_path.stem}_depth.png")

    print(f"[DEPTH] Saved {len(saved)} depth maps to {output_dir}", flush=True)
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Depth Anything V2 on RGB images")
    parser.add_argument("--images_dir", required=True, type=Path)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--synthetic", action="store_true", help="Generate synthetic depth maps (CI/test)")
    parser.add_argument("--save_png", action="store_true", help="Also export 16-bit PNG previews")
    args = parser.parse_args()

    try:
        run_depth_inference(
            images_dir=args.images_dir,
            output_dir=args.output_dir,
            model_name=args.model,
            synthetic=args.synthetic,
            save_png=args.save_png,
        )
    except Exception as exc:
        print(f"[DEPTH] ERROR: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
