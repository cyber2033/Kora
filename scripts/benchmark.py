"""Benchmark local inference latency and FPS across .pt and .onnx models."""
import argparse
import csv
from pathlib import Path
import platform
import sys
import time
import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import _configure_cpu_threads, _optimize_onnx_backend


def _load_frames(source, count, imgsz):
    if source is None:
        return [np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8) for _ in range(count)]

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open benchmark video: {source}")
    frames = []
    while len(frames) < count:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames read from: {source}")
    return frames


def benchmark_model(model_path, frames, imgsz=640, conf=0.35, warmup=5):
    """Measure warmup-adjusted inference latency and FPS for one model file."""
    _configure_cpu_threads()
    model = YOLO(str(model_path), task="detect")
    for idx in range(min(warmup, len(frames))):
        model.predict(frames[idx], imgsz=imgsz, conf=conf, verbose=False)
        if idx == 0:
            _optimize_onnx_backend(model, model_path, intra_threads=4)

    latencies_ms = []
    for frame in frames:
        t0 = time.perf_counter()
        model.predict(frame, imgsz=imgsz, conf=conf, verbose=False)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "model": model_path.name,
        "format": model_path.suffix.lstrip("."),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else f"CPU ({platform.processor() or 'unknown'})",
        "imgsz": imgsz,
        "frames": len(frames),
        "mean_ms": round(mean_ms, 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "fps": round(1000.0 / max(1e-6, mean_ms), 2),
    }


def main():
    """Run local benchmarks on specified model files and save CSV + Markdown reports."""
    parser = argparse.ArgumentParser(description="Benchmark YOLO11 local inference FPS")
    parser.add_argument("--models", nargs="+", default=[str(ROOT / "weights" / "best.pt")])
    parser.add_argument("--source", default=None, help="Optional video path (defaults to synthetic frames)")
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    frames = _load_frames(args.source, args.frames, args.imgsz)
    results = []
    for m_str in args.models:
        m_path = Path(m_str)
        if not m_path.exists():
            print(f"[WARN] Skipping missing model: {m_path}")
            continue
        results.append(benchmark_model(m_path, frames, imgsz=args.imgsz))

    if not results:
        raise FileNotFoundError("No valid model files found to benchmark.")

    out_dir = ROOT / "outputs" / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "benchmark.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    md_lines = [
        "# Local Inference Benchmark Report",
        "",
        "| Model | Format | Device | ImgSz | Mean (ms) | p50 (ms) | p95 (ms) | FPS |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        md_lines.append(
            f"| {r['model']} | {r['format']} | {r['device']} | {r['imgsz']} | "
            f"{r['mean_ms']} | {r['p50_ms']} | {r['p95_ms']} | {r['fps']} |"
        )
    md_path = out_dir / "benchmark_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n".join(md_lines))
    print(f"\nSaved reports to: {csv_path} and {md_path}")


if __name__ == "__main__":
    main()

