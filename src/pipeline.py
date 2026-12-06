"""Shared YOLO11 + ByteTrack + PPE rule-engine local inference pipeline."""
from collections import deque
import os
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from src.evidence import EvidenceManager
from src.logger import ViolationLogger
from src.violation import ViolationEngine, compute_body_regions, normalize_name
from src.zones import ZoneMonitor

try:
    import winsound
except ImportError:  # pragma: no cover - non-Windows platforms
    winsound = None


STATE_COLORS = {
    "VIOLATION": (0, 0, 255),
    "WARNING": (0, 165, 255),
    "OBSERVING": (255, 200, 0),
    "COMPLIANT": (0, 200, 0),
}


def _configure_cpu_threads():
    """Bound PyTorch/ORT CPU thread pools to prevent hybrid P/E-core thrashing."""
    if not os.getenv("ORT_INTRA_OP_NUM_THREADS"):
        os.environ["ORT_INTRA_OP_NUM_THREADS"] = "4"
    if not torch.cuda.is_available():
        target = min(6, os.cpu_count() or 6)
        try:
            if torch.get_num_threads() != target:
                torch.set_num_threads(target)
            torch.set_num_interop_threads(1)
        except RuntimeError:
            # Inter-op thread count cannot be changed once parallel work starts.
            pass


def _optimize_onnx_backend(yolo_model, weight_path, intra_threads=4):
    """Replace Ultralytics ONNX session with bounded non-spinning CPU ORT options if loaded."""
    if str(weight_path).lower().endswith(".onnx") is False:
        return
    try:
        import onnxruntime as ort

        pred = getattr(yolo_model, "predictor", None)
        ab = getattr(pred, "model", None)
        backend = getattr(ab, "backend", None)
        if backend is None or not hasattr(backend, "session"):
            return
        if "CPUExecutionProvider" not in backend.session.get_providers():
            return
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, int(intra_threads))
        so.inter_op_num_threads = 1
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        backend.session = ort.InferenceSession(
            str(weight_path), sess_options=so, providers=["CPUExecutionProvider"]
        )
    except Exception:
        pass


def _draw_minimal_pill(img, text, x, y, accent_color=None, font_scale=0.40, text_color=(245, 245, 248), alpha=0.72):
    """Render a compact, thin translucent text badge clamped cleanly inside frame bounds."""
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, 1)
    pad_x = 6 if accent_color is None else 8
    pad_y = 4
    box_w = tw + pad_x * 2
    box_h = th + pad_y * 2 + max(2, baseline // 2)

    x1 = max(2, min(int(x), max(2, w - box_w - 2)))
    y1 = max(2, min(int(y), max(2, h - box_h - 2)))
    x2 = min(w, x1 + box_w)
    y2 = min(h, y1 + box_h)

    roi = img[y1:y2, x1:x2]
    if roi.size > 0:
        overlay = roi.copy()
        overlay[:] = (18, 18, 22)
        cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, roi)
        if accent_color is not None:
            bar_w = min(2, max(1, x2 - x1))
            img[y1:y2, x1 : x1 + bar_w] = accent_color

    text_x = x1 + pad_x + (1 if accent_color is not None else 0)
    text_y = min(h - 2, y1 + pad_y + th)
    cv2.putText(img, text, (text_x, text_y), font, font_scale, text_color, 1, cv2.LINE_AA)
    return x1, y1, x2, y2


def _box_iou(box1, box2):
    """Compute Intersection-over-Union between two (x1, y1, x2, y2) boxes."""
    x1 = max(float(box1[0]), float(box2[0]))
    y1 = max(float(box1[1]), float(box2[1]))
    x2 = min(float(box1[2]), float(box2[2]))
    y2 = min(float(box1[3]), float(box2[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area1 = max(0.0, float(box1[2]) - float(box1[0])) * max(0.0, float(box1[3]) - float(box1[1]))
    area2 = max(0.0, float(box2[2]) - float(box2[0])) * max(0.0, float(box2[3]) - float(box2[1]))
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def verify_torso_jacket(frame, torso_box, mode="smart"):
    """Verify reflective safety bands, high-vis colors, or allowed dark jackets on a torso crop."""
    if mode == "strict":
        return False, None

    h_img, w_img = frame.shape[:2]
    tx1 = max(0, min(w_img - 1, int(torso_box[0])))
    ty1 = max(0, min(h_img - 1, int(torso_box[1])))
    tx2 = max(0, min(w_img, int(torso_box[2])))
    ty2 = max(0, min(h_img, int(torso_box[3])))
    cw, ch = tx2 - tx1, ty2 - ty1
    if cw < 16 or ch < 16:
        return False, None

    crop = frame[ty1:ty2, tx1:tx2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    med_v = float(np.median(v))
    mean_v = float(np.mean(v))

    # 1. Retro-reflective silver/white safety bands on black, navy, blue, red, or two-tone jackets
    if med_v < 165.0:
        strip_thresh = max(175.0, med_v + 60.0)
        refl_mask = (v >= strip_thresh) & (s <= 85)
        refl_frac = float(refl_mask.mean())
        if 0.05 <= refl_frac <= 0.38:
            row_cov = refl_mask.mean(axis=1)
            col_cov = refl_mask.mean(axis=0)
            has_h_bands = int(np.sum(row_cov >= 0.36)) >= max(4, int(ch * 0.08))
            has_v_bands = int(np.sum(col_cov >= 0.36)) >= max(4, int(cw * 0.08))
            if has_h_bands or has_v_bands:
                return True, "REFLECTIVE JACKET"

    # 2. High-vis fluorescent neon yellow-green or safety orange fabric
    neon_yellow = (h >= 21) & (h <= 39) & (s >= 120) & (v >= 130)
    neon_orange = (h <= 14) & (s >= 145) & (v >= 135)
    if float((neon_yellow | neon_orange).mean()) >= 0.30:
        return True, "HIGH-VIS VEST"

    # 3. Site policy allowing plain black/dark outerwear jackets
    if mode == "allow_dark" and med_v <= 90.0 and mean_v <= 105.0:
        return True, "ALLOWED JACKET"

    return False, None


class WorkerMemoryTracker:
    """Remembers worker positions, estimates motion velocity, and bridges missed frames."""

    def __init__(self, memory_frames=15):
        self.memory_frames = max(1, int(memory_frames))
        self.tracks = {}  # track_id -> dict
        self._next_fallback_id = 1000

    @staticmethod
    def _extrapolate_entry(entry, velocity_decay=0.85, mark_remembered=False):
        """Extrapolate track position and shift all child sub-boxes using damped velocity."""
        vx, vy = entry["velocity"]
        b = entry["box"]
        new_box = [b[0] + vx, b[1] + vy, b[2] + vx, b[3] + vy]
        entry["box"] = new_box
        entry["velocity"] = [vx * velocity_decay, vy * velocity_decay]

        rec = dict(entry["record"])
        rec["box"] = tuple(map(int, new_box))
        dx, dy = int(round(vx)), int(round(vy))
        for key in ("head_box", "torso_box", "helmet_box", "vest_box", "missing_helmet_box", "missing_vest_box"):
            if rec.get(key):
                kx1, ky1, kx2, ky2 = rec[key]
                rec[key] = (kx1 + dx, ky1 + dy, kx2 + dx, ky2 + dy)
        if mark_remembered:
            rec["remembered"] = True
        return rec

    def resolve_track_ids(self, people):
        """Reconcile tracker IDs with active memory tracks before violation hysteresis runs."""
        reserved = {
            p["track_id"]
            for p in people
            if p.get("track_id") is not None and p["track_id"] in self.tracks
        }
        for person in people:
            tid = person.get("track_id")
            if tid is not None and tid in self.tracks:
                continue
            cur_box = list(map(float, person["box"]))
            best_tid = None
            best_iou = 0.25
            for memory_tid, entry in self.tracks.items():
                if memory_tid in reserved:
                    continue
                iou = _box_iou(cur_box, entry["box"])
                if iou > best_iou:
                    best_iou = iou
                    best_tid = memory_tid
            if best_tid is not None:
                person["track_id"] = best_tid
                reserved.add(best_tid)

    def update_with_detections(self, records):
        """Update tracker with fresh detection records from YOLO."""
        matched_track_ids = set()
        updated_records = []

        # 1. Match detected records to existing memory tracks
        for record in records:
            tid = record.get("track_id")
            cur_box = list(map(float, record["box"]))
            cur_cx = (cur_box[0] + cur_box[2]) / 2.0
            cur_cy = (cur_box[1] + cur_box[3]) / 2.0

            best_tid = None
            if tid is not None and tid in self.tracks and tid not in matched_track_ids:
                best_tid = tid
            else:
                best_iou = 0.25
                for memory_tid, entry in self.tracks.items():
                    if memory_tid in matched_track_ids:
                        continue
                    iou = _box_iou(cur_box, entry["box"])
                    if iou > best_iou:
                        best_iou = iou
                        best_tid = memory_tid

            if best_tid is not None:
                entry = self.tracks[best_tid]
                prev_cx = (entry["box"][0] + entry["box"][2]) / 2.0
                prev_cy = (entry["box"][1] + entry["box"][3]) / 2.0
                vx = (cur_cx - prev_cx) * 0.7 + entry["velocity"][0] * 0.3
                vy = (cur_cy - prev_cy) * 0.7 + entry["velocity"][1] * 0.3

                assigned_id = best_tid
                record["track_id"] = assigned_id

                entry["box"] = cur_box
                entry["velocity"] = [vx, vy]
                entry["lost_count"] = 0
                entry["record"] = dict(record)
                matched_track_ids.add(best_tid)
            else:
                assigned_id = tid if tid is not None else self._next_fallback_id
                if tid is None:
                    self._next_fallback_id += 1
                record["track_id"] = assigned_id
                self.tracks[assigned_id] = {
                    "box": cur_box,
                    "velocity": [0.0, 0.0],
                    "lost_count": 0,
                    "record": dict(record),
                }
                matched_track_ids.add(assigned_id)
            updated_records.append(record)

        # 2. Bridge missed workers (e.g. turned back, momentary occlusion)
        stale_ids = []
        for memory_tid, entry in self.tracks.items():
            if memory_tid not in matched_track_ids:
                entry["lost_count"] += 1
                if entry["lost_count"] <= self.memory_frames:
                    updated_records.append(
                        self._extrapolate_entry(entry, velocity_decay=0.85, mark_remembered=True)
                    )
                else:
                    stale_ids.append(memory_tid)

        for sid in stale_ids:
            del self.tracks[sid]

        return updated_records

    def predict_intermediate_frame(self):
        """Fast motion prediction for intermediate frames (skips YOLO inference)."""
        records = []
        stale_ids = []
        for memory_tid, entry in self.tracks.items():
            if entry["lost_count"] > self.memory_frames:
                stale_ids.append(memory_tid)
                continue
            records.append(self._extrapolate_entry(entry, velocity_decay=0.90, mark_remembered=False))

        for sid in stale_ids:
            del self.tracks[sid]

        return records


class PPEPipeline:
    """Runs YOLO11 tracking, PPE 1-to-1 evaluation, zone checks, evidence, and logging."""

    def __init__(
        self,
        model_path="weights/best.pt",
        imgsz=640,
        conf=0.35,
        iou=0.50,
        tracker="bytetrack.yaml",
        history_size=5,
        violation_votes=3,
        clear_votes=4,
        grace_frames=2,
        track_ttl_frames=60,
        min_ppe_coverage=0.45,
        adaptive_regions=True,
        log_cooldown=15,
        log_path="outputs/violations.csv",
        db_path="outputs/events.db",
        source_name="local",
        save_snapshots=True,
        save_crops=True,
        screenshot_dir="outputs/screenshots",
        danger_zones=None,
        audio_alert=False,
        show_debug=False,
        detect_interval=2,
        track_memory_frames=15,
        jacket_mode="smart",
        human_verify=True,
    ):
        model_file = Path(model_path)
        if not model_file.exists():
            raise FileNotFoundError(
                f"Model weights not found: {model_path}. Train the model first with: python train.py"
            )
        _configure_cpu_threads()
        # Explicit task avoids Ultralytics warnings when loading ONNX/OpenVINO exports.
        self.model = YOLO(str(model_file), task="detect")
        gate_pt = model_file.parent / "human_gate.pt"
        gate_onnx = model_file.parent / "human_gate.onnx"
        gate_file = gate_pt if gate_pt.exists() else gate_onnx
        self.human_gate = (
            YOLO(str(gate_file), task="detect")
            if (human_verify and gate_file.exists())
            else None
        )
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.tracker = tracker
        self.detect_interval = max(1, int(detect_interval))
        self.track_memory_frames = max(1, int(track_memory_frames))
        self.jacket_mode = jacket_mode if jacket_mode in {"strict", "smart", "allow_dark"} else "smart"
        self.memory_tracker = WorkerMemoryTracker(memory_frames=self.track_memory_frames)
        self._verified_human_tracks = {}
        self._rejected_nonhuman_tracks = {}
        self.engine = ViolationEngine(
            history_size=history_size,
            violation_votes=violation_votes,
            clear_votes=clear_votes,
            grace_frames=grace_frames,
            track_ttl_frames=track_ttl_frames,
            min_ppe_coverage=min_ppe_coverage,
            adaptive_regions=adaptive_regions,
        )
        self.zone_monitor = ZoneMonitor.from_config(danger_zones)
        self.evidence = EvidenceManager(
            root_dir=screenshot_dir,
            save_snapshots=save_snapshots,
            save_crops=save_crops,
            cooldown_seconds=log_cooldown,
        )
        self.logger = ViolationLogger(
            path=log_path,
            cooldown_seconds=log_cooldown,
            db_path=db_path,
            source_name=source_name,
        )
        self.audio_alert = audio_alert
        self.show_debug = show_debug
        self._last_beep = 0.0
        self.frame_count = 0
        self.violation_count = 0
        self.last_latency_ms = 0.0
        self.avg_fps = 0.0
        self._frame_times = deque(maxlen=30)

        # Warm up predictors once during startup to avoid a multi-second freeze on frame 1.
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        self.model.predict(dummy, imgsz=self.imgsz, conf=self.conf, iou=self.iou, verbose=False)
        _optimize_onnx_backend(self.model, model_file, intra_threads=4)
        if self.human_gate is not None:
            self.human_gate.predict(dummy, imgsz=320, conf=0.18, verbose=False)
            _optimize_onnx_backend(self.human_gate, gate_file, intra_threads=2)

    @classmethod
    def from_config(
        cls,
        cfg,
        model_path=None,
        source_name="local",
        log_path=None,
        screenshot_dir=None,
        show_debug=False,
    ):
        """Construct a PPEPipeline directly from a loaded config.yaml dict."""
        resolved_model = model_path or cfg.get("model", "weights/best.pt")
        resolved_db = cfg.get("sqlite_path", "outputs/events.db") if cfg.get("enable_sqlite", True) else None
        return cls(
            model_path=resolved_model,
            imgsz=cfg.get("imgsz", 640),
            conf=cfg.get("confidence", 0.35),
            iou=cfg.get("iou", 0.50),
            tracker=cfg.get("tracker", "bytetrack.yaml"),
            detect_interval=cfg.get("detect_interval", 2),
            track_memory_frames=cfg.get("track_memory_frames", 15),
            jacket_mode=cfg.get("jacket_mode", "smart"),
            human_verify=cfg.get("human_verify", True),
            history_size=cfg.get("history_size", 5),
            violation_votes=cfg.get("violation_votes", 3),
            clear_votes=cfg.get("clear_votes", 4),
            grace_frames=cfg.get("grace_frames", 2),
            track_ttl_frames=cfg.get("track_ttl_frames", 60),
            min_ppe_coverage=cfg.get("min_ppe_coverage", 0.45),
            adaptive_regions=cfg.get("adaptive_regions", True),
            log_cooldown=cfg.get("log_cooldown_seconds", 15),
            log_path=log_path or "outputs/violations.csv",
            db_path=resolved_db,
            source_name=source_name,
            save_snapshots=cfg.get("save_violation_snapshots", True),
            save_crops=cfg.get("save_worker_crops", True),
            screenshot_dir=screenshot_dir or "outputs/screenshots",
            danger_zones=cfg.get("danger_zones", []),
            audio_alert=cfg.get("audio_alert", False),
            show_debug=show_debug,
        )

    @staticmethod
    def _extract_detections(result, conf_thresh=0.35, min_aspect=0.55):
        """Split YOLO boxes into people, helmets, and safety vests."""
        people, helmets, vests, missing_helmets, missing_vests = [], [], [], [], []
        if result.boxes is None:
            return people, helmets, vests, missing_helmets, missing_vests

        names = result.names
        xyxy = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        confidences = result.boxes.conf.cpu().numpy()
        ids = result.boxes.id
        ids = ids.cpu().numpy().astype(int) if ids is not None else [None] * len(xyxy)

        min_human_conf = max(0.22, float(conf_thresh) * 0.70)
        for box, class_id, confidence, track_id in zip(xyxy, classes, confidences, ids):
            name = normalize_name(names[int(class_id)])
            item = {"box": box.tolist(), "confidence": float(confidence), "track_id": track_id}
            if name in {"person", "worker"}:
                # Robust human verification: detects upright, bending, crouching, and back-facing workers
                # while rejecting wide non-human detections
                bx1, by1, bx2, by2 = box
                bw = max(1.0, float(bx2 - bx1))
                bh = max(1.0, float(by2 - by1))
                aspect = bh / bw
                if aspect >= min_aspect and float(confidence) >= min_human_conf and bh >= 24 and bw >= 16:
                    people.append(item)
            elif float(confidence) < float(conf_thresh):
                continue
            elif name in {"helmet", "hardhat", "hard_hat", "safety_helmet"}:
                helmets.append(item)
            elif name in {"safety_vest", "vest", "safetyvest", "reflective_vest"}:
                vests.append(item)
            elif name in {"no_helmet", "no_hardhat", "no_hard_hat"}:
                missing_helmets.append(item)
            elif name in {"no_safety_vest", "no_vest", "missing_safety_vest"}:
                missing_vests.append(item)
        return people, helmets, vests, missing_helmets, missing_vests

    @staticmethod
    def _draw_ppe_boxes(frame, items, label):
        """Draw minimalistic 1px detected PPE bounding boxes and compact labels."""
        for item in items:
            x1, y1, x2, y2 = map(int, item["box"])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (70, 200, 90), 1, cv2.LINE_AA)
            _draw_minimal_pill(frame, label, x1, max(4, y1 - 18), accent_color=(70, 200, 90), font_scale=0.34, alpha=0.68)

    def _trigger_audio_alert(self):
        """Emit a non-overlapping local Windows alert beep when enabled."""
        if not self.audio_alert or winsound is None:
            return
        now = time.monotonic()
        if (now - self._last_beep) >= 3.0:
            self._last_beep = now
            try:
                winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
            except RuntimeError:
                pass

    def _verify_humans(self, frame, people, is_static=False):
        """Confirm candidate worker boxes are real humans via COCO human_gate (rejects animals/objects)."""
        if self.human_gate is None:
            return people
        if not people and not is_static:
            return people

        if not is_static:
            needs_check = False
            for p in people:
                tid = p.get("track_id")
                if tid is None:
                    needs_check = True
                    break
                if tid in self._rejected_nonhuman_tracks:
                    if (self.frame_count - self._rejected_nonhuman_tracks[tid]) >= 16:
                        needs_check = True
                        break
                elif tid not in self._verified_human_tracks or (
                    self.frame_count - self._verified_human_tracks[tid]
                ) >= 24:
                    needs_check = True
                    break

            if not needs_check:
                return [p for p in people if p.get("track_id") in self._verified_human_tracks]

        gate_imgsz = 416 if is_static else 320
        gate_res = self.human_gate.predict(frame, imgsz=gate_imgsz, conf=0.18, verbose=False)[0]
        coco_people = []
        coco_animals = []
        if gate_res.boxes is not None and len(gate_res.boxes):
            g_boxes = gate_res.boxes.xyxy.cpu().numpy()
            g_cls = gate_res.boxes.cls.cpu().numpy().astype(int)
            g_conf = gate_res.boxes.conf.cpu().numpy()
            for cb, cc, ccf in zip(g_boxes, g_cls, g_conf):
                if cc == 0 and ccf >= 0.20:
                    coco_people.append((cb, float(ccf)))
                elif 14 <= cc <= 23 and ccf >= 0.22:
                    coco_animals.append((cb, float(ccf)))

        def _max_overlap_conf(target_box, candidates, min_iou):
            bx1, by1, bx2, by2 = target_box
            cx, cy = (bx1 + bx2) * 0.5, (by1 + by2) * 0.5
            area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
            best = 0.0
            for cb, ccf in candidates:
                ix1, iy1 = max(bx1, cb[0]), max(by1, cb[1])
                ix2, iy2 = min(bx2, cb[2]), min(by2, cb[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                area_c = max(1.0, (cb[2] - cb[0]) * (cb[3] - cb[1]))
                iou = inter / max(1.0, area_b + area_c - inter)
                ccx, ccy = (cb[0] + cb[2]) * 0.5, (cb[1] + cb[3]) * 0.5
                center_ok = (cb[0] <= cx <= cb[2] and cb[1] <= cy <= cb[3]) or (
                    bx1 <= ccx <= bx2 and by1 <= ccy <= by2
                )
                if iou >= min_iou or center_ok:
                    best = max(best, ccf)
            return best

        confirmed = []
        for p in people:
            b = p["box"]
            best_person_conf = _max_overlap_conf(b, coco_people, 0.15)
            best_animal_conf = _max_overlap_conf(b, coco_animals, 0.25)

            is_real_human = (
                best_person_conf >= 0.24
                and not (best_animal_conf >= 0.22 and best_animal_conf >= best_person_conf * 0.75)
            )
            tid = p.get("track_id")
            if is_real_human:
                confirmed.append(p)
                if tid is not None and not is_static:
                    self._verified_human_tracks[tid] = self.frame_count
                    self._rejected_nonhuman_tracks.pop(tid, None)
            elif tid is not None and not is_static:
                self._rejected_nonhuman_tracks[tid] = self.frame_count
                self._verified_human_tracks.pop(tid, None)

        # On static/internet photos, rescue high-confidence COCO humans missed by custom PPE weights
        if is_static:
            for idx, (cb, ccf) in enumerate(coco_people):
                if ccf < 0.40:
                    continue
                cw = float(cb[2] - cb[0])
                ch = float(cb[3] - cb[1])
                if cw < 16 or ch < 24:
                    continue
                if _max_overlap_conf(cb, coco_animals, 0.22) >= 0.22:
                    continue
                if any(_box_iou(cb, c["box"]) >= 0.25 for c in confirmed):
                    continue
                confirmed.append({
                    "box": cb.tolist(),
                    "confidence": float(ccf),
                    "track_id": len(confirmed) + idx + 1,
                })

        return confirmed

    def reset_tracking(self):
        """Clear temporal tracking, position memory, and FPS window when switching sources."""
        self.memory_tracker.tracks.clear()
        self.engine.tracks.clear()
        self._verified_human_tracks.clear()
        self._rejected_nonhuman_tracks.clear()
        self._frame_times.clear()
        self.frame_count = 0
        self.avg_fps = 0.0
        pred = getattr(self.model, "predictor", None)
        for tr in getattr(pred, "trackers", None) or []:
            if hasattr(tr, "reset"):
                tr.reset()

    def process_frame(self, frame, event_time=None, fps=None, is_static=False, log_events=None):
        """Track detections in one BGR frame, evaluate PPE & zones, and log evidence."""
        self.frame_count += 1
        t0 = time.perf_counter()

        is_detection_frame = is_static or ((self.frame_count - 1) % self.detect_interval == 0)

        if is_detection_frame:
            if is_static:
                # Use a slightly broader recall threshold on diverse web photos; human_gate filters non-humans.
                eff_conf = min(self.conf, 0.26) if self.conf <= 0.45 else self.conf
                result = self.model.predict(
                    frame, imgsz=self.imgsz, conf=eff_conf, iou=self.iou, verbose=False
                )[0]
                people, helmets, vests, missing_helmets, missing_vests = self._extract_detections(
                    result, conf_thresh=eff_conf, min_aspect=0.38
                )
            else:
                det_conf = max(0.22, min(self.conf, float(self.conf) * 0.70))
                result = self.model.track(
                    frame, persist=True, tracker=self.tracker, imgsz=self.imgsz,
                    conf=det_conf, iou=self.iou, verbose=False
                )[0]
                people, helmets, vests, missing_helmets, missing_vests = self._extract_detections(
                    result, conf_thresh=self.conf, min_aspect=0.55
                )
                self.memory_tracker.resolve_track_ids(people)
            people = self._verify_humans(frame, people, is_static=is_static)
            if is_static:
                for static_idx, person in enumerate(people, start=1):
                    person["track_id"] = static_idx

            # Hybrid reflective-stripe / multi-type jacket verification on worker torsos
            verified_jacket_labels = []
            if self.jacket_mode != "strict" and people:
                for p in people:
                    _, torso = compute_body_regions(p["box"], adaptive=self.engine.adaptive_regions)
                    # Skip visual check if a YOLO vest already overlaps this torso well
                    already_has_yolo_vest = any(
                        (torso[0] <= (vb["box"][0] + vb["box"][2]) * 0.5 <= torso[2])
                        and (torso[1] <= (vb["box"][1] + vb["box"][3]) * 0.5 <= torso[3])
                        for vb in vests
                    )
                    if not already_has_yolo_vest:
                        ok_jacket, j_label = verify_torso_jacket(frame, torso, mode=self.jacket_mode)
                        if ok_jacket:
                            vests.append({"box": list(torso), "confidence": 0.90, "track_id": None})
                            verified_jacket_labels.append((list(torso), j_label))
                            # Remove any false NO-Safety Vest detections inside verified safety jacket torso
                            missing_vests = [
                                mv for mv in missing_vests
                                if not (
                                    torso[0] <= (mv["box"][0] + mv["box"][2]) * 0.5 <= torso[2]
                                    and torso[1] <= (mv["box"][1] + mv["box"][3]) * 0.5 <= torso[3]
                                )
                            ]

            raw_records = self.engine.evaluate(
                people,
                helmets,
                vests,
                missing_helmets=missing_helmets,
                missing_vests=missing_vests,
                frame_shape=frame.shape,
                update_history=not is_static,
            )
            if verified_jacket_labels:
                for rec in raw_records:
                    vbox = rec.get("vest_box")
                    if vbox:
                        for tbox, jlabel in verified_jacket_labels:
                            if tuple(map(int, tbox)) == vbox:
                                rec["vest_label"] = jlabel
                                break

            if is_static:
                records = raw_records
            else:
                records = self.memory_tracker.update_with_detections(raw_records)
        else:
            # High-FPS intermediate frame: use remembered positions & motion vectors (zero YOLO latency)
            records = self.memory_tracker.predict_intermediate_frame()

        now = time.perf_counter()
        frame_latency = (now - t0) * 1000.0
        if self.last_latency_ms == 0.0:
            self.last_latency_ms = frame_latency
        else:
            self.last_latency_ms = self.last_latency_ms * 0.8 + frame_latency * 0.2

        if not is_static:
            self._frame_times.append(now)
            if len(self._frame_times) >= 2:
                span = self._frame_times[-1] - self._frame_times[0]
                self.avg_fps = (len(self._frame_times) - 1) / span if span > 0 else 0.0

        annotated = frame.copy()
        self.zone_monitor.draw(annotated)

        # If no human workers found, show subtle minimalist badge and skip drawing
        if len(records) == 0:
            _draw_minimal_pill(
                annotated,
                "No Workers Detected",
                10,
                36,
                accent_color=(125, 125, 135),
                font_scale=0.38,
                text_color=(190, 190, 198),
                alpha=0.62,
            )

        should_log = (not is_static) if log_events is None else bool(log_events)
        current_violations = 0
        any_new_alert = False
        for idx, record in enumerate(records, start=1):
            x1, y1, x2, y2 = record["box"]
            worker_id = record["track_id"]
            zones, restricted_zones = self.zone_monitor.evaluate_worker(record["box"], frame.shape)
            record["zones"] = zones
            record["restricted_violation"] = bool(restricted_zones)

            labels = []
            violations_to_log = []
            no_helmet = record.get("helmet_violation", False)
            no_vest = record.get("vest_violation", False)

            if no_helmet:
                labels.append("NO HELMET")
                violations_to_log.append("helmet_missing")
            if no_vest:
                labels.append("NO VEST")
                violations_to_log.append("vest_missing")
            if restricted_zones:
                labels.append(f"RESTRICTED({','.join(restricted_zones)})")
                violations_to_log.append("restricted_zone")

            is_bad = bool(violations_to_log)
            record["violation"] = is_bad
            if is_bad:
                record["state"] = "VIOLATION"
                current_violations += 1
            elif record.get("state") == "VIOLATION":
                record["state"] = "COMPLIANT"

            if self.show_debug:
                hx1, hy1, hx2, hy2 = record["head_box"]
                tx1, ty1, tx2, ty2 = record["torso_box"]
                cv2.rectangle(annotated, (hx1, hy1), (hx2, hy2), (255, 255, 0), 1)
                cv2.rectangle(annotated, (tx1, ty1), (tx2, ty2), (255, 180, 0), 1)

            # Determine minimalist worker label and thin hairline colors
            wid = str(worker_id) if worker_id is not None else str(idx)

            if is_bad:
                box_color = (72, 72, 235)  # Subtle crisp red (BGR)
                if no_helmet and no_vest:
                    title = f"W{wid} | No Helmet, No Vest"
                elif no_helmet:
                    title = f"W{wid} | No Helmet"
                elif no_vest:
                    title = f"W{wid} | No Vest"
                else:
                    status_detail = ", ".join(labels) if labels else "Violation"
                    title = f"W{wid} | {status_detail}"
            else:
                box_color = (70, 200, 90)  # Crisp soft green (BGR)
                title = f"W{wid} | OK"

            # Ultra-clean 1px hairline worker bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 1, cv2.LINE_AA)

            # Minimal translucent badge placed cleanly above box (avoiding top-left HUD bar)
            pill_y = y1 - 22 if y1 >= 56 or x1 >= 440 else max(34, y1 + 4)
            wx1, wy1, wx2, wy2 = _draw_minimal_pill(
                annotated, title, x1, pill_y, accent_color=box_color, font_scale=0.38, alpha=0.72
            )

            # Minimal 1px PPE sub-boxes on the worker with non-overlapping pills
            vest_lbl = str(record.get("vest_label", "Safety Vest")).title()
            ppe_overlays = [
                ("helmet_box", (65, 195, 85), "Helmet"),
                ("missing_helmet_box", (72, 72, 235), "No Helmet"),
                ("vest_box", (65, 195, 85), vest_lbl),
                ("missing_vest_box", (72, 72, 235), "No Vest"),
            ]
            occupied = [(wx1, wy1, wx2, wy2)]
            for box_key, p_color, p_label in ppe_overlays:
                p_box = record.get(box_key)
                if not p_box:
                    continue
                px1, py1, px2, py2 = p_box
                cv2.rectangle(annotated, (px1, py1), (px2, py2), p_color, 1, cv2.LINE_AA)
                if (px2 - px1) >= 26:
                    sub_y = py1 - 18 if py1 >= 52 or px1 >= 440 else py1 + 2
                    for ox1, oy1, ox2, oy2 in occupied:
                        if px1 < ox2 + 4 and (px1 + 110) > ox1 and sub_y < oy2 + 2 and (sub_y + 18) > oy1 - 2:
                            sub_y = oy2 + 3
                    rect = _draw_minimal_pill(
                        annotated, p_label, px1, sub_y, accent_color=p_color, font_scale=0.33, alpha=0.65
                    )
                    occupied.append(rect)

            if is_bad and should_log:
                zone_str = ",".join(zones)
                snap_path = self.evidence.capture(
                    annotated,
                    record["box"],
                    worker_id,
                    tag="_".join(violations_to_log),
                    event_time=event_time,
                )
                for v_name in violations_to_log:
                    if self.logger.log(
                        worker_id,
                        v_name,
                        event_time=event_time,
                        zone=zone_str,
                        snapshot_path=snap_path,
                        confidence=record["confidence"],
                    ):
                        any_new_alert = True

        if any_new_alert:
            self._trigger_audio_alert()

        self.violation_count += current_violations
        fps_val = fps if fps is not None else self.avg_fps
        fps_text = f" | {fps_val:.1f} FPS" if fps_val > 0 else ""
        hud = f"Workers {len(records)} | Violations {current_violations} | {self.last_latency_ms:.0f}ms{fps_text}"
        hud_accent = (72, 72, 235) if current_violations > 0 else (66, 185, 245)
        _draw_minimal_pill(annotated, hud, 8, 8, accent_color=hud_accent, font_scale=0.40, alpha=0.68)
        return annotated, records

    def close(self):
        """Release logger database resources."""
        self.logger.close()
