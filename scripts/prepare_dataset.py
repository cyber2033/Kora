"""Dataset importer, class remapper, and integrity/leakage auditor for YOLO PPE data."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import cv2
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.violation import normalize_name

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
TARGET_NAMES = {
    0: "person",
    1: "helmet",
    2: "safety_vest",
    3: "no_helmet",
    4: "no_safety_vest",
}
CLASS_ALIASES = {
    "person": 0,
    "worker": 0,
    "workers": 0,
    "human": 0,
    "helmet": 1,
    "hardhat": 1,
    "hard_hat": 1,
    "safety_helmet": 1,
    "safety_vest": 2,
    "vest": 2,
    "safetyvest": 2,
    "reflective_vest": 2,
    "hi_vis": 2,
    "high_visibility_vest": 2,
    "no_helmet": 3,
    "no_hardhat": 3,
    "no_hard_hat": 3,
    "no_safety_vest": 4,
    "no_vest": 4,
}


def compute_dhash(image_bgr, hash_size=8):
    """Compute a 64-bit difference perceptual hash for duplicate/leakage detection."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    value = 0
    for bit in diff.flatten():
        value = (value << 1) | int(bit)
    return value


def _discover_splits(source_root):
    """Locate train/val image and label directories under standard Roboflow or YOLO layouts."""
    splits = {}
    candidates = {
        "train": [
            (source_root / "images" / "train", source_root / "labels" / "train"),
            (source_root / "train" / "images", source_root / "train" / "labels"),
        ],
        "val": [
            (source_root / "images" / "val", source_root / "labels" / "val"),
            (source_root / "images" / "valid", source_root / "labels" / "valid"),
            (source_root / "val" / "images", source_root / "val" / "labels"),
            (source_root / "valid" / "images", source_root / "valid" / "labels"),
        ],
        "test": [
            (source_root / "images" / "test", source_root / "labels" / "test"),
            (source_root / "test" / "images", source_root / "test" / "labels"),
        ],
    }
    for split, pairs in candidates.items():
        for img_dir, lbl_dir in pairs:
            if img_dir.exists() and lbl_dir.exists():
                splits[split] = (img_dir, lbl_dir)
                break
    return splits


def _build_id_map(data_yaml_path):
    """Map source class IDs to canonical IDs (0=person, 1=helmet, 2=safety_vest, 3=no_helmet, 4=no_safety_vest)."""
    default_map = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}
    if not data_yaml_path.exists():
        return default_map, {}

    with open(data_yaml_path, "r", encoding="utf-8") as f:
        meta = yaml.safe_load(f) or {}

    raw_names = meta.get("names", {})
    if isinstance(raw_names, list):
        id_to_name = {idx: name for idx, name in enumerate(raw_names)}
    elif isinstance(raw_names, dict):
        id_to_name = {int(k): v for k, v in raw_names.items()}
    else:
        return default_map, {}

    id_map = {}
    ignored = {}
    for src_id, raw_label in id_to_name.items():
        norm = normalize_name(raw_label)
        if norm in CLASS_ALIASES:
            id_map[src_id] = CLASS_ALIASES[norm]
        else:
            ignored[src_id] = raw_label
    return id_map, ignored


def remap_label_lines(lines, id_map):
    """Remap YOLO label rows to canonical IDs and validate normalized coordinates."""
    kept = []
    stats = {"dropped_classes": 0, "invalid_rows": 0, "clamped_boxes": 0}
    for raw in lines:
        parts = raw.strip().split()
        if not parts:
            continue
        if len(parts) < 5:
            stats["invalid_rows"] += 1
            continue
        try:
            src_id = int(float(parts[0]))
            xc, yc, w, h = map(float, parts[1:5])
        except ValueError:
            stats["invalid_rows"] += 1
            continue

        if src_id not in id_map:
            stats["dropped_classes"] += 1
            continue
        if w <= 0.0 or h <= 0.0:
            stats["invalid_rows"] += 1
            continue

        clamped = (
            min(max(xc, 0.0), 1.0),
            min(max(yc, 0.0), 1.0),
            min(max(w, 1e-4), 1.0),
            min(max(h, 1e-4), 1.0),
        )
        if clamped != (xc, yc, w, h):
            stats["clamped_boxes"] += 1
        target_id = id_map[src_id]
        kept.append(f"{target_id} {clamped[0]:.6f} {clamped[1]:.6f} {clamped[2]:.6f} {clamped[3]:.6f}")
    return kept, stats


def audit_dataset(dataset_root):
    """Audit dataset/images and dataset/labels for integrity, balance, and train/val leaks."""
    splits = _discover_splits(dataset_root)
    summary = {"splits": {}, "train_val_duplicates": []}
    hashes = {"train": {}, "val": {}, "test": {}}

    splits_to_audit = ["train", "val"] + (["test"] if "test" in splits else [])
    for split in splits_to_audit:
        if split not in splits:
            summary["splits"][split] = {"error": "split directories missing"}
            continue
        img_dir, lbl_dir = splits[split]
        images = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        class_counts = {name: 0 for name in TARGET_NAMES.values()}
        missing_labels = 0
        corrupt_images = 0
        invalid_boxes = 0

        for img_path in images:
            img = cv2.imread(str(img_path))
            if img is None:
                corrupt_images += 1
                continue
            hashes[split].setdefault(compute_dhash(img), []).append(img_path.name)

            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                missing_labels += 1
                continue
            with open(lbl_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if not parts:
                        continue
                    if len(parts) < 5:
                        invalid_boxes += 1
                        continue
                    try:
                        cid = int(float(parts[0]))
                        xc, yc, w, h = map(float, parts[1:5])
                    except ValueError:
                        invalid_boxes += 1
                        continue
                    if cid not in TARGET_NAMES or not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < w <= 1 and 0 < h <= 1):
                        invalid_boxes += 1
                        continue
                    class_counts[TARGET_NAMES[cid]] += 1

        summary["splits"][split] = {
            "images": len(images),
            "corrupt_images": corrupt_images,
            "missing_labels": missing_labels,
            "invalid_boxes": invalid_boxes,
            "class_counts": class_counts,
        }

    overlap = set(hashes["train"]).intersection(hashes["val"])
    for h_val in overlap:
        summary["train_val_duplicates"].append({
            "train": hashes["train"][h_val],
            "val": hashes["val"][h_val],
        })
    return summary


def import_and_remap(source_root, target_root):
    """Copy and remap a YOLO dataset from source_root into target_root."""
    splits = _discover_splits(source_root)
    if "train" not in splits or "val" not in splits:
        raise FileNotFoundError(
            f"Could not find train/val image & label folders under: {source_root}"
        )

    id_map, ignored = _build_id_map(source_root / "data.yaml")
    if ignored:
        print(f"[INFO] Ignored source classes (not in canonical 5 classes): {ignored}")

    totals = {"images": 0, "dropped_classes": 0, "invalid_rows": 0, "clamped_boxes": 0}
    for split, (src_imgs, src_lbls) in splits.items():
        dst_imgs = target_root / "images" / split
        dst_lbls = target_root / "labels" / split
        dst_imgs.mkdir(parents=True, exist_ok=True)
        dst_lbls.mkdir(parents=True, exist_ok=True)

        for img_path in sorted(src_imgs.iterdir()):
            if not (img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS):
                continue
            shutil.copy2(img_path, dst_imgs / img_path.name)
            totals["images"] += 1

            src_lbl = src_lbls / f"{img_path.stem}.txt"
            dst_lbl = dst_lbls / f"{img_path.stem}.txt"
            if src_lbl.exists():
                lines = src_lbl.read_text(encoding="utf-8").splitlines()
                kept, stats = remap_label_lines(lines, id_map)
                for k, v in stats.items():
                    totals[k] += v
                dst_lbl.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
            else:
                dst_lbl.write_text("", encoding="utf-8")

    return totals


def main():
    """CLI entrypoint for dataset import/remapping and quality auditing."""
    parser = argparse.ArgumentParser(description="Prepare and audit YOLO PPE dataset")
    parser.add_argument("--source", default=None, help="Source dataset directory containing data.yaml")
    parser.add_argument("--target", default=str(ROOT / "dataset"), help="Destination dataset directory")
    parser.add_argument("--audit-only", action="store_true", help="Audit existing target dataset in place")
    args = parser.parse_args()

    target = Path(args.target)
    if args.source and not args.audit_only:
        stats = import_and_remap(Path(args.source), target)
        print(f"[INFO] Imported dataset stats: {stats}")

    report = audit_dataset(target)
    report_path = ROOT / "outputs" / "reports" / "dataset_audit.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"\nAudit report saved to: {report_path}")


if __name__ == "__main__":
    main()

