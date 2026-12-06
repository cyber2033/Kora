"""Fine-tune YOLO11 on the custom PPE dataset and save evaluation metrics."""
import argparse
import json
from pathlib import Path
import shutil
import torch
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
DATA_YAML = ROOT / "data.yaml"
CONFIG_YAML = ROOT / "config.yaml"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _has_images(folder):
    """Return True if folder contains at least one supported image file."""
    return any(p.is_file() and p.suffix.lower() in IMAGE_EXTS for p in folder.iterdir())


def _load_training_defaults():
    if not CONFIG_YAML.exists():
        return {}
    with open(CONFIG_YAML, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return cfg.get("training", {})


def _save_metrics_report(results, out_path):
    metrics = {}
    if hasattr(results, "results_dict") and isinstance(results.results_dict, dict):
        metrics = {k: float(v) for k, v in results.results_dict.items()}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


def main():
    """Validate dataset readiness, train YOLO11, export best.pt, and save metrics."""
    defaults = _load_training_defaults()
    parser = argparse.ArgumentParser(description="Train YOLO11 PPE detector")
    parser.add_argument("--backbone", default=defaults.get("backbone", "yolo11n.pt"))
    parser.add_argument("--epochs", type=int, default=int(defaults.get("epochs", 50)))
    parser.add_argument("--batch", type=int, default=int(defaults.get("batch", 16)))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None, help="CUDA index (0) or cpu")
    parser.add_argument("--resume", action="store_true", help="Resume last training checkpoint")
    args = parser.parse_args()

    if not DATA_YAML.exists():
        raise FileNotFoundError("data.yaml is missing")
    with open(DATA_YAML, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    required = [ROOT / data["path"] / data["train"], ROOT / data["path"] / data["val"]]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Dataset folders missing: " + ", ".join(missing))
    empty = [str(p) for p in required if not _has_images(p)]
    if empty:
        raise FileNotFoundError(
            "Dataset folders contain no images: " + ", ".join(empty)
            + ". Add YOLO-formatted images and matching .txt labels (or run scripts/prepare_dataset.py)."
        )

    device = args.device if args.device is not None else (0 if torch.cuda.is_available() else "cpu")
    use_amp = torch.cuda.is_available() and str(device).lower() != "cpu"
    run_name = f"ppe_{Path(args.backbone).stem}"

    model = YOLO(args.backbone)
    results = model.train(
        data=str(DATA_YAML),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        optimizer=defaults.get("optimizer", "AdamW"),
        lr0=float(defaults.get("lr0", 0.001)),
        patience=int(defaults.get("patience", 12)),
        device=device,
        workers=int(defaults.get("workers", 2)),
        project=str(ROOT / "runs"),
        name=run_name,
        exist_ok=True,
        pretrained=True,
        resume=args.resume,
        amp=use_amp,
        fliplr=0.5,
        scale=0.5,
        degrees=5.0,
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.4,
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.1,
        cos_lr=True,
        plots=True,
        seed=int(defaults.get("seed", 42)),
    )

    best = ROOT / "runs" / run_name / "weights" / "best.pt"
    if not best.exists():
        candidates = list((ROOT / "runs").glob(f"{run_name}*/weights/best.pt"))
        if not candidates:
            raise FileNotFoundError("Training finished but best.pt was not found in runs/")
        best = max(candidates, key=lambda p: p.stat().st_mtime)

    weights_dir = ROOT / "weights"
    weights_dir.mkdir(exist_ok=True)
    target_pt = weights_dir / "best.pt"
    shutil.copy2(best, target_pt)

    # Keep any existing ONNX export synchronized with the newly trained checkpoint
    target_onnx = weights_dir / "best.onnx"
    if target_onnx.exists():
        try:
            exported = YOLO(str(target_pt)).export(format="onnx", imgsz=args.imgsz)
            exported_path = Path(str(exported))
            if exported_path.resolve() != target_onnx.resolve() and exported_path.exists():
                shutil.move(str(exported_path), str(target_onnx))
            print(f"Updated ONNX model: {target_onnx}")
        except Exception as exc:
            target_onnx.unlink(missing_ok=True)
            print(f"[WARN] Removed stale {target_onnx.name} (ONNX re-export failed: {exc})")

    _save_metrics_report(results, ROOT / "outputs" / "reports" / "train_metrics.json")

    print(f"\nBest model copied to: {target_pt}")
    print(f"Metrics saved to: {ROOT / 'outputs' / 'reports' / 'train_metrics.json'}")
    print("Run: python detect.py --source 0")


if __name__ == "__main__":
    main()
