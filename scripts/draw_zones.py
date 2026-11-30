"""Interactive OpenCV tool to draw polygonal danger zones and save to config.yaml."""
import argparse
from pathlib import Path
import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"


def _grab_sample_frame(source):
    src = int(source) if str(source).isdigit() else source
    if isinstance(src, str) and Path(src).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
        img = cv2.imread(src)
        if img is None:
            raise RuntimeError(f"Could not read image: {source}")
        return img
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {source}")
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not capture frame from: {source}")
    return frame


def main():
    """Let user click vertices to create normalized polygonal zones in config.yaml."""
    parser = argparse.ArgumentParser(description="Interactive Danger Zone Polygon Editor")
    parser.add_argument("--source", default="0", help="Camera index (0), image, or video path")
    args = parser.parse_args()

    base = _grab_sample_frame(args.source)
    h, w = base.shape[:2]
    zones = []
    current_pts = []
    win = "Zone Editor | L-Click=Add | R-Click=Finish Zone | R=Reset | S=Save | Q=Quit"

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            current_pts.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and len(current_pts) >= 3:
            name = input("Zone name (e.g. crane_bay): ").strip() or f"zone_{len(zones) + 1}"
            mode = input("Zone mode [require_ppe / restricted_entry] (default require_ppe): ").strip()
            if mode not in {"require_ppe", "restricted_entry"}:
                mode = "require_ppe"
            norm_pts = [[round(px / w, 4), round(py / h, 4)] for px, py in current_pts]
            zones.append({"name": name, "mode": mode, "normalized": True, "points": norm_pts})
            current_pts.clear()
            print(f"Added zone '{name}' ({mode}).")

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)

    while True:
        canvas = base.copy()
        for zone in zones:
            pts = np.array([(int(p[0] * w), int(p[1] * h)) for p in zone["points"]], dtype=np.int32)
            cv2.polylines(canvas, [pts], True, (0, 200, 255), 2)
            cv2.putText(canvas, f"{zone['name']} [{zone['mode']}]", tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)
        if current_pts:
            pts = np.array(current_pts, dtype=np.int32)
            cv2.polylines(canvas, [pts], False, (0, 255, 0), 2)
            for pt in current_pts:
                cv2.circle(canvas, pt, 4, (0, 255, 0), -1)

        cv2.imshow(win, canvas)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            break
        if key == ord("r"):
            current_pts.clear()
            zones.clear()
        if key == ord("s"):
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            cfg["danger_zones"] = zones
            with open(CONFIG_PATH, "w", encoding="utf-8") as f:
                yaml.safe_dump(cfg, f, sort_keys=False)
            print(f"Saved {len(zones)} zone(s) to {CONFIG_PATH}")
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

