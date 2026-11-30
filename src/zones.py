"""Polygonal danger-zone definitions and worker containment checks."""
from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(frozen=True)
class DangerZone:
    """Represents a monitored floor/work zone polygon."""

    name: str
    points: tuple[tuple[float, float], ...]
    mode: str = "require_ppe"  # "require_ppe" | "restricted_entry"
    normalized: bool = True

    def resolve_points(self, frame_shape):
        """Return integer pixel polygon coordinates for the given frame shape."""
        h, w = frame_shape[:2]
        if self.normalized:
            pts = [(int(round(px * w)), int(round(py * h))) for px, py in self.points]
        else:
            pts = [(int(round(px)), int(round(py))) for px, py in self.points]
        return np.array(pts, dtype=np.int32)


def point_in_polygon(point, polygon_pts):
    """Return True when (x, y) lies inside or on the edge of polygon_pts."""
    x, y = float(point[0]), float(point[1])
    n = len(polygon_pts)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = float(polygon_pts[i][0]), float(polygon_pts[i][1])
        xj, yj = float(polygon_pts[j][0]), float(polygon_pts[j][1])
        # Ray-casting intersection avoids OpenCV array overhead in unit tests.
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-9) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


class ZoneMonitor:
    """Evaluates worker positions against configured polygonal danger zones."""

    def __init__(self, zones=None):
        self.zones = list(zones or [])

    @classmethod
    def from_config(cls, raw_zones):
        """Build a ZoneMonitor from a config.yaml danger_zones list."""
        zones = []
        for idx, item in enumerate(raw_zones or []):
            pts = item.get("points") or []
            if len(pts) < 3:
                continue
            zones.append(
                DangerZone(
                    name=str(item.get("name", f"zone_{idx + 1}")),
                    points=tuple((float(p[0]), float(p[1])) for p in pts),
                    mode=str(item.get("mode", "require_ppe")),
                    normalized=bool(item.get("normalized", True)),
                )
            )
        return cls(zones)

    @staticmethod
    def _worker_anchor(box):
        """Use lower-body foot anchor (85% height) to reduce head-lean false triggers."""
        x1, y1, x2, y2 = map(float, box)
        return ((x1 + x2) / 2.0, y1 + 0.85 * max(1.0, y2 - y1))

    def evaluate_worker(self, box, frame_shape):
        """Return (all_matched_zones, restricted_entry_zones) for one worker box."""
        if not self.zones:
            return [], []
        anchor = self._worker_anchor(box)
        matched = []
        restricted = []
        for zone in self.zones:
            pts = zone.resolve_points(frame_shape)
            if point_in_polygon(anchor, pts):
                matched.append(zone.name)
                if zone.mode == "restricted_entry":
                    restricted.append(zone.name)
        return matched, restricted

    def draw(self, frame):
        """Draw configured danger-zone polygons and names onto frame."""
        if not self.zones:
            return
        overlay = frame.copy()
        for zone in self.zones:
            pts = zone.resolve_points(frame.shape)
            color = (0, 140, 255) if zone.mode == "restricted_entry" else (255, 200, 0)
            cv2.fillPoly(overlay, [pts], color)
            cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)
            label = f"{zone.name} [{zone.mode}]"
            tx, ty = int(pts[0][0]), max(22, int(pts[0][1]) - 8)
            cv2.putText(frame, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        cv2.addWeighted(overlay, 0.14, frame, 0.86, 0, frame)

