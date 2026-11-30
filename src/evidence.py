"""Automatic violation snapshot and worker crop capture."""
from datetime import datetime
from pathlib import Path
import time
import cv2


class EvidenceManager:
    """Saves full-frame and cropped worker evidence images with cooldown."""

    def __init__(
        self,
        root_dir="outputs/screenshots",
        save_snapshots=True,
        save_crops=True,
        cooldown_seconds=15,
    ):
        self.root_dir = Path(root_dir)
        self.save_snapshots = save_snapshots
        self.save_crops = save_crops
        self.cooldown = cooldown_seconds
        self.last_captured = {}

    def capture(self, annotated_frame, worker_box, worker_id, tag="violation", event_time=None):
        """Capture evidence if enabled and cooldown has elapsed; return snapshot path."""
        if not self.save_snapshots and not self.save_crops:
            return ""

        now = time.monotonic() if event_time is None else float(event_time)
        key = (worker_id, tag)
        last_time = self.last_captured.get(key)
        if last_time is not None and (now - last_time) < self.cooldown:
            return ""
        self.last_captured[key] = now

        day_dir = self.root_dir / datetime.now().strftime("%Y-%m-%d")
        day_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%H%M%S_%f")[:10]
        wid = worker_id if worker_id is not None else "unknown"
        stem = f"w{wid}_{tag}_{stamp}"

        saved_path = ""
        if self.save_snapshots:
            full_path = day_dir / f"{stem}_full.jpg"
            cv2.imwrite(str(full_path), annotated_frame)
            saved_path = str(full_path)

        if self.save_crops:
            h, w = annotated_frame.shape[:2]
            x1, y1, x2, y2 = map(int, worker_box)
            pad_x = int(0.12 * max(1, x2 - x1))
            pad_y = int(0.12 * max(1, y2 - y1))
            cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
            cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
            if cx2 > cx1 and cy2 > cy1:
                crop_path = day_dir / f"{stem}_crop.jpg"
                cv2.imwrite(str(crop_path), annotated_frame[cy1:cy2, cx1:cx2])
                if not saved_path:
                    saved_path = str(crop_path)

        return saved_path

