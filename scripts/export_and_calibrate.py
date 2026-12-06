"""Export trained weights to ONNX/OpenVINO and calibrate confidence thresholds."""
import argparse
import csv
from pathlib import Path
import sys
from ultralytics import YOLO
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.violation import normalize_name


def export_model(weights_path, fmt="onnx", imgsz=640):
    """Export YOLO .pt checkpoint to the requested local acceleration format."""
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")
    model = YOLO(str(weights_path))
    exported = model.export(format=fmt, imgsz=imgsz)
    print(f"[SUCCESS] Exported model ({fmt}): {exported}")
    return Path(str(exported))


def _validate_class_alignment(model, data_yaml):
    """Ensure checkpoint class IDs match data.yaml before running validation metrics."""
    with open(data_yaml, "r", encoding="utf-8") as f:
        meta = yaml.safe_load(f) or {}
    raw_names = meta.get("names", {})
    if isinstance(raw_names, list):
        yaml_names = {i: normalize_name(n) for i, n in enumerate(raw_names)}
    else:
        yaml_names = {int(k): normalize_name(v) for k, v in raw_names.items()}

    model_names = {int(k): normalize_name(v) for k, v in (model.names or {}).items()}
    if len(model_names) != len(yaml_names):
        raise ValueError(
            f"Model has {len(model_names)} classes ({list(model.names.values())}), "
            f"but {data_yaml.name} has {len(yaml_names)} classes ({list(raw_names.values())}). "
            "Pass a matching data.yaml or train locally with train.py first."
        )
    mismatches = [
        f"id {cid}: model='{model_names.get(cid)}' vs yaml='{yaml_names.get(cid)}'"
        for cid in sorted(yaml_names)
        if model_names.get(cid) != yaml_names.get(cid)
    ]
    if mismatches:
        raise ValueError("Class ID mismatch between model and data.yaml: " + "; ".join(mismatches))


def calibrate_thresholds(weights_path, data_yaml, imgsz=640, thresholds=None):
    """Sweep confidence thresholds on validation split and log optimal F1 point."""
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")
    if not data_yaml.exists():
        raise FileNotFoundError(f"data.yaml not found: {data_yaml}")

    thresholds = thresholds or [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    model = YOLO(str(weights_path))
    _validate_class_alignment(model, data_yaml)
    rows = []

    for conf in thresholds:
        metrics = model.val(data=str(data_yaml), imgsz=imgsz, conf=conf, verbose=False)
        precision = float(metrics.box.mp)
        recall = float(metrics.box.mr)
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        rows.append({
            "confidence": round(conf, 2),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "mAP50": round(float(metrics.box.map50), 4),
            "mAP50_95": round(float(metrics.box.map), 4),
        })

    out_csv = ROOT / "outputs" / "reports" / "calibration.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    best = max(rows, key=lambda r: r["f1"])
    print(f"\nCalibration saved to: {out_csv}")
    print(f"Recommended confidence (best F1={best['f1']}): {best['confidence']}")
    return rows


def main():
    """CLI entrypoint for model export and validation threshold calibration."""
    parser = argparse.ArgumentParser(description="Export and calibrate trained YOLO11 PPE model")
    parser.add_argument("--model", default=str(ROOT / "weights" / "best.pt"))
    parser.add_argument("--format", default="onnx", choices=["onnx", "openvino", "engine"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--skip-export", action="store_true")
    parser.add_argument("--calibrate", action="store_true")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not args.skip_export:
        export_model(model_path, fmt=args.format, imgsz=args.imgsz)
    if args.calibrate:
        calibrate_thresholds(model_path, ROOT / "data.yaml", imgsz=args.imgsz)


if __name__ == "__main__":
    main()

