"""Export trained weights to ONNX/OpenVINO and calibrate confidence thresholds."""
import argparse
import csv
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def export_model(weights_path, fmt="onnx", imgsz=640):
    """Export YOLO .pt checkpoint to the requested local acceleration format."""
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")
    model = YOLO(str(weights_path))
    exported = model.export(format=fmt, imgsz=imgsz)
    print(f"[SUCCESS] Exported model ({fmt}): {exported}")
    return Path(str(exported))


def calibrate_thresholds(weights_path, data_yaml, imgsz=640, thresholds=None):
    """Sweep confidence thresholds on validation split and log optimal F1 point."""
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")
    if not data_yaml.exists():
        raise FileNotFoundError(f"data.yaml not found: {data_yaml}")

    thresholds = thresholds or [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    model = YOLO(str(weights_path))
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

