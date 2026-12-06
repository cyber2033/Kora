"""Worker-to-PPE 1-to-1 association and hysteresis temporal violation engine."""
from collections import deque
from dataclasses import dataclass, field
import math
import numpy as np

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:  # pragma: no cover - fallback when scipy is absent
    linear_sum_assignment = None


def intersection_over_object(box, region):
    """Fraction of a PPE box covered by a person sub-region."""
    x1 = max(float(box[0]), float(region[0]))
    y1 = max(float(box[1]), float(region[1]))
    x2 = min(float(box[2]), float(region[2]))
    y2 = min(float(box[3]), float(region[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))
    return inter / area if area > 0 else 0.0


def normalize_name(name):
    """Normalize detection class labels for consistent matching."""
    return str(name).lower().replace("-", "_").replace(" ", "_").strip()


def compute_body_regions(box, adaptive=True):
    """Compute (head_xyxy, torso_xyxy) sub-regions from a worker box."""
    x1, y1, x2, y2 = map(float, box)
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)
    aspect = height / width

    # Crouching, leaning, or close-up upper-body views have lower aspect ratios.
    if adaptive and aspect < 1.8:
        head_bottom = 0.42
        torso_top, torso_bottom = 0.28, 0.88
    else:
        head_bottom = 0.35
        torso_top, torso_bottom = 0.25, 0.78

    head = (x1, y1, x2, y1 + head_bottom * height)
    torso = (x1 + 0.08 * width, y1 + torso_top * height, x2 - 0.08 * width, y1 + torso_bottom * height)
    return head, torso


def _match_score(ppe_box, region, min_coverage):
    """Score PPE-to-region match in (0, 1]; returns 0.0 when invalid."""
    cx = (float(ppe_box[0]) + float(ppe_box[2])) / 2.0
    cy = (float(ppe_box[1]) + float(ppe_box[3])) / 2.0
    if not (region[0] <= cx <= region[2] and region[1] <= cy <= region[3]):
        return 0.0
    coverage = intersection_over_object(ppe_box, region)
    if coverage < min_coverage:
        return 0.0

    rcx = (region[0] + region[2]) / 2.0
    rcy = (region[1] + region[3]) / 2.0
    half_diag = math.hypot(region[2] - region[0], region[3] - region[1]) / 2.0
    dist_ratio = math.hypot(cx - rcx, cy - rcy) / max(1.0, half_diag)
    center_prox = max(0.0, 1.0 - dist_ratio)
    return 0.7 * coverage + 0.3 * center_prox


def assign_one_to_one(regions, ppe_items, min_coverage=0.45):
    """Assign each PPE box to at most one worker region via optimal bipartite matching."""
    if not regions or not ppe_items:
        return {}

    scores = np.zeros((len(regions), len(ppe_items)), dtype=np.float64)
    for r_idx, region in enumerate(regions):
        for p_idx, item in enumerate(ppe_items):
            scores[r_idx, p_idx] = _match_score(item["box"], region, min_coverage)

    if linear_sum_assignment is not None:
        row_ind, col_ind = linear_sum_assignment(-scores)
        return {int(r): int(c) for r, c in zip(row_ind, col_ind) if scores[r, c] > 0.0}

    # Greedy descending fallback if scipy is not installed.
    candidates = [
        (scores[r, c], r, c)
        for r in range(len(regions))
        for c in range(len(ppe_items))
        if scores[r, c] > 0.0
    ]
    candidates.sort(reverse=True)
    assigned_r, assigned_c = set(), set()
    matches = {}
    for _, r, c in candidates:
        if r not in assigned_r and c not in assigned_c:
            matches[r] = c
            assigned_r.add(r)
            assigned_c.add(c)
    return matches


def _resolve_ppe_presence(idx, pos_matches, pos_items, neg_matches, neg_items):
    """Resolve overlapping positive and negative PPE matches by confidence score."""
    if idx not in pos_matches:
        return False
    if idx not in neg_matches:
        return True
    pos_conf = float(pos_items[pos_matches[idx]].get("confidence", 0.0))
    neg_conf = float(neg_items[neg_matches[idx]].get("confidence", 0.0))
    return pos_conf >= neg_conf


@dataclass
class _PPEHysteresisState:
    """Tracks per-worker missing history and hysteresis transitions for one PPE item."""

    history_size: int
    violation_votes: int
    clear_votes: int
    grace_frames: int
    missing_history: deque = field(init=False)
    active_violation: bool = False
    clear_streak: int = 0
    grace_used: int = 0

    def __post_init__(self):
        self.missing_history = deque(maxlen=self.history_size)

    def update(self, has_ppe):
        """Update with current frame detection and return (is_violation, status_label)."""
        is_missing = not has_ppe
        self.missing_history.append(is_missing)

        if not self.active_violation:
            missing_votes = sum(self.missing_history)
            if missing_votes >= self.violation_votes:
                self.active_violation = True
                self.clear_streak = 0
                self.grace_used = 0
                return True, "VIOLATION"
            if missing_votes > 0:
                return False, "WARNING"
            if len(self.missing_history) < self.violation_votes:
                return False, "OBSERVING"
            return False, "COMPLIANT"

        # Already in VIOLATION: require sustained presence (with grace) to clear.
        if not is_missing:
            self.clear_streak += 1
            self.grace_used = 0
        elif self.clear_streak > 0 and self.grace_used < self.grace_frames:
            self.grace_used += 1
        else:
            self.clear_streak = 0
            self.grace_used = 0

        if self.clear_streak >= self.clear_votes:
            self.active_violation = False
            self.clear_streak = 0
            self.grace_used = 0
            self.missing_history.clear()
            return False, "COMPLIANT"
        return True, "VIOLATION"


class ViolationEngine:
    """Associates helmet/vest boxes 1-to-1 with workers and smooths decisions."""

    def __init__(
        self,
        history_size=5,
        violation_votes=3,
        clear_votes=4,
        grace_frames=2,
        track_ttl_frames=60,
        min_ppe_coverage=0.45,
        adaptive_regions=True,
    ):
        self.history_size = history_size
        self.violation_votes = violation_votes
        self.clear_votes = max(1, clear_votes)
        self.grace_frames = max(0, grace_frames)
        self.track_ttl_frames = max(1, track_ttl_frames)
        self.min_ppe_coverage = min_ppe_coverage
        self.adaptive_regions = adaptive_regions
        self.tracks = {}
        self._step = 0

    def _get_track_state(self, key):
        entry = self.tracks.get(key)
        if entry is None:
            entry = {
                "helmet": _PPEHysteresisState(
                    self.history_size, self.violation_votes, self.clear_votes, self.grace_frames
                ),
                "vest": _PPEHysteresisState(
                    self.history_size, self.violation_votes, self.clear_votes, self.grace_frames
                ),
                "was_violating": False,
                "last_seen": self._step,
            }
            self.tracks[key] = entry
        else:
            entry["last_seen"] = self._step
        return entry

    def _evict_stale_tracks(self):
        stale = [
            key
            for key, entry in self.tracks.items()
            if (self._step - entry["last_seen"]) > self.track_ttl_frames
        ]
        for key in stale:
            del self.tracks[key]

    @staticmethod
    def _track_key(person, idx):
        track_id = person.get("track_id")
        if track_id is not None:
            return ("track", int(track_id))
        if "fallback_id" in person:
            return ("fallback", int(person["fallback_id"]))
        # Separate keys avoid merging multiple untracked people in one frame.
        return ("untracked", idx)

    def evaluate(
        self,
        people,
        helmets,
        vests,
        missing_helmets=None,
        missing_vests=None,
        frame_shape=None,
        update_history=True,
    ):
        """Return worker records with 1-to-1 PPE matches and optional hysteresis updates."""
        if update_history:
            self._step += 1
        regions = [compute_body_regions(p["box"], adaptive=self.adaptive_regions) for p in people]
        head_regions = [r[0] for r in regions]
        torso_regions = [r[1] for r in regions]
        frame_h = int(frame_shape[0]) if frame_shape is not None else None

        missing_helmets = missing_helmets or []
        missing_vests = missing_vests or []
        helmet_matches = assign_one_to_one(head_regions, helmets, self.min_ppe_coverage)
        vest_matches = assign_one_to_one(torso_regions, vests, self.min_ppe_coverage)
        missing_helmet_matches = assign_one_to_one(head_regions, missing_helmets, self.min_ppe_coverage)
        missing_vest_matches = assign_one_to_one(torso_regions, missing_vests, self.min_ppe_coverage)

        records = []
        for idx, person in enumerate(people):
            x1, y1, x2, y2 = map(float, person["box"])
            has_helmet = _resolve_ppe_presence(idx, helmet_matches, helmets, missing_helmet_matches, missing_helmets)
            has_vest = _resolve_ppe_presence(idx, vest_matches, vests, missing_vest_matches, missing_vests)

            # Close-up webcam / bottom-cropped upper-shoulder view: skip false No-Vest
            # when torso is cut off below frame and no explicit NO-Safety Vest is seen.
            aspect = (y2 - y1) / max(1.0, x2 - x1)
            torso_clipped = (
                frame_h is not None
                and y2 >= (frame_h - 6)
                and aspect < 0.95
                and idx not in missing_vest_matches
            )

            if update_history:
                key = self._track_key(person, idx)
                entry = self._get_track_state(key)
                helmet_viol, helmet_status = entry["helmet"].update(has_helmet)
                if torso_clipped:
                    vest_viol, vest_status = False, "COMPLIANT"
                    has_vest_eval = True
                else:
                    vest_viol, vest_status = entry["vest"].update(has_vest)
                    has_vest_eval = has_vest

                now_violating = helmet_viol or vest_viol
                entered_violation = now_violating and not entry["was_violating"]
                entry["was_violating"] = now_violating
            else:
                helmet_viol = not has_helmet
                helmet_status = "VIOLATION" if helmet_viol else "COMPLIANT"
                if torso_clipped:
                    vest_viol, vest_status = False, "COMPLIANT"
                    has_vest_eval = True
                else:
                    vest_viol = not has_vest
                    vest_status = "VIOLATION" if vest_viol else "COMPLIANT"
                    has_vest_eval = has_vest
                now_violating = helmet_viol or vest_viol
                entered_violation = now_violating

            if now_violating:
                overall_state = "VIOLATION"
            elif "WARNING" in {helmet_status, vest_status}:
                overall_state = "WARNING"
            elif "OBSERVING" in {helmet_status, vest_status}:
                overall_state = "OBSERVING"
            else:
                overall_state = "COMPLIANT"

            head_box, torso_box = regions[idx]
            h_box = tuple(map(int, helmets[helmet_matches[idx]]["box"])) if has_helmet else None
            v_box = tuple(map(int, vests[vest_matches[idx]]["box"])) if has_vest else None
            mh_box = tuple(map(int, missing_helmets[missing_helmet_matches[idx]]["box"])) if (idx in missing_helmet_matches and not has_helmet) else None
            mv_box = tuple(map(int, missing_vests[missing_vest_matches[idx]]["box"])) if (idx in missing_vest_matches and not has_vest) else None

            records.append({
                "track_id": person.get("track_id"),
                "box": (int(x1), int(y1), int(x2), int(y2)),
                "head_box": tuple(map(int, head_box)),
                "torso_box": tuple(map(int, torso_box)),
                "helmet_box": h_box,
                "vest_box": v_box,
                "missing_helmet_box": mh_box,
                "missing_vest_box": mv_box,
                "confidence": float(person.get("confidence", 1.0)),
                "has_helmet": has_helmet,
                "has_vest": has_vest_eval,
                "torso_clipped": torso_clipped,
                "helmet_violation": helmet_viol,
                "vest_violation": vest_viol,
                "helmet_state": helmet_status,
                "vest_state": vest_status,
                "state": overall_state,
                "violation": now_violating,
                "entered_violation": entered_violation,
            })

        if update_history:
            self._evict_stale_tracks()
        return records
