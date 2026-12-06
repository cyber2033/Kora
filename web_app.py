"""Custom-built standalone Web Dashboard for Real-Time PPE Safety Violation Detection."""
import atexit
import base64
from datetime import datetime
import io
import ipaddress
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
import cv2
import numpy as np
from PIL import Image, ImageOps
from flask import Flask, Response, jsonify, request, send_from_directory
import yaml

from src.pipeline import PPEPipeline

ROOT = Path(__file__).resolve().parent
IS_CLOUD = (
    os.environ.get("VERCEL") == "1"
    or os.environ.get("KORA_CLOUD_MODE") == "1"
    or ("--cloud" in sys.argv)
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = (4 * 1024 * 1024 + 512 * 1024) if IS_CLOUD else (250 * 1024 * 1024)

_MAX_IMAGE_SIDE = 1280
_MAX_URL_BYTES = 20 * 1024 * 1024


def _box_iou_xyxy(a, b):
    """Compute IoU between two (x1, y1, x2, y2) bounding boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1.0, area_a + area_b - inter)


def _build_violation_tag(record):
    """Build a concise human-readable violation label for one worker record."""
    missing = []
    if record.get("helmet_violation"):
        missing.append("No Helmet")
    if record.get("vest_violation"):
        missing.append("No Vest")
    if record.get("restricted_violation"):
        zones = record.get("zones") or []
        missing.append(f"Restricted ({','.join(zones)})" if zones else "Restricted Zone")
    return ", ".join(missing) if missing else "PPE Violation"


def _decode_image_bytes(image_bytes):
    """Decode local or internet image bytes (handles WebP, PNG alpha, EXIF rotation) to BGR."""
    if not image_bytes:
        return None
    frame = None
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                rgba = img.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (245, 245, 245))
                bg.paste(rgba, mask=rgba.split()[-1])
                rgb = bg
            elif img.mode != "RGB":
                rgb = img.convert("RGB")
            else:
                rgb = img
            frame = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
    except Exception:
        nparr = np.frombuffer(image_bytes, np.uint8)
        if nparr.size > 0:
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if frame is None or frame.size == 0:
        return None

    h, w = frame.shape[:2]
    max_side = max(h, w)
    if max_side > _MAX_IMAGE_SIDE:
        scale = _MAX_IMAGE_SIDE / float(max_side)
        frame = cv2.resize(
            frame,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    return frame


def _validate_remote_url(raw_url, lan_mode=False):
    """Validate an HTTP(S) URL and block unsafe/internal IP targets."""
    url = (raw_url or "").strip()
    parsed = urllib.parse.urlparse(url)
    # Unwrap Google Images redirect URLs (e.g. /imgres?imgurl=https://...)
    if parsed.netloc.lower().endswith("google.com") and parsed.path == "/imgres":
        qs = urllib.parse.parse_qs(parsed.query)
        if "imgurl" in qs and qs["imgurl"]:
            url = qs["imgurl"][0]
            parsed = urllib.parse.urlparse(url)

    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("URL must start with http://, https://, or data:image/")

    host = parsed.hostname
    if not host:
        raise ValueError("Invalid URL hostname.")
    try:
        for res in socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80)):
            ip = ipaddress.ip_address(res[4][0])
            if ip.is_link_local or ip.is_unspecified or ip.is_multicast or ip.is_reserved:
                raise ValueError("Blocked unsafe network address.")
            if lan_mode and (ip.is_private or ip.is_loopback):
                raise ValueError("Private network URLs are disabled in --lan mode.")
    except socket.gaierror as e:
        raise ValueError(f"Could not resolve hostname '{host}': {e}") from e
    return url, parsed


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Validate every HTTP redirect destination against SSRF rules before following."""

    def __init__(self, lan_mode=False):
        super().__init__()
        self._lan_mode = lan_mode

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved_url = urllib.parse.urljoin(req.full_url, newurl)
        validated_url, _ = _validate_remote_url(resolved_url, lan_mode=self._lan_mode)
        return super().redirect_request(req, fp, code, msg, headers, validated_url)


def _fetch_url_image(raw_url):
    """Fetch an internet image URL or decode a data:image base64 URI."""
    url = (raw_url or "").strip()
    if not url:
        raise ValueError("Please provide an image URL.")

    if url.startswith("data:image/"):
        if "," not in url:
            raise ValueError("Invalid data URI image.")
        header, payload = url.split(",", 1)
        ext = header.split(";")[0].split("/")[-1].split("+")[0] or "png"
        if ";base64" in header:
            data = base64.b64decode(payload)
        else:
            data = urllib.parse.unquote_to_bytes(payload)
        return data, f"pasted_image.{ext}"

    block_private = ("--lan" in sys.argv) or IS_CLOUD
    url, parsed = _validate_remote_url(url, lan_mode=block_private)

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
        },
    )
    opener = urllib.request.build_opener(_SafeRedirectHandler(lan_mode=block_private))
    try:
        with opener.open(req, timeout=12) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            data = resp.read(_MAX_URL_BYTES + 1)
    except ValueError:
        raise
    except urllib.error.HTTPError as e:
        raise ValueError(f"Website returned HTTP {e.code}. Try copying the image or dragging it directly.") from e
    except Exception as e:
        raise ValueError(f"Could not download image: {e}") from e

    if len(data) > _MAX_URL_BYTES:
        raise ValueError("Remote image is larger than 20 MB.")
    if "text/html" in ctype and not data.lstrip().startswith(b"<svg"):
        raise ValueError("Link points to a webpage, not an image file. Copy or drag the actual image.")

    name = Path(urllib.parse.unquote(parsed.path)).name or parsed.netloc
    if len(name) > 40:
        name = name[-40:]
    return data, name

# Global runtime state
class StreamManager:
    def __init__(self):
        self.lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._frame_cond = threading.Condition()
        self.pipeline = None
        self.cap = None
        self.mode = "video"  # "video" or "image"
        self.is_webcam = True
        self._source_dirty = False
        self._source_gen = 0
        self._loop_reset_pending = False
        self._upload_seq = 0
        self._active_upload_path = None
        self._stale_upload_paths = []
        self.show_debug = False
        self.running = True
        self.paused = False
        self.current_image_bytes = None
        self._uploaded_image_frame = None
        self._raw_frame = None
        self._raw_seq = 0
        self._output_bytes = None
        self._output_seq = 0
        self._video_fps = 30.0
        self.recent_events = []
        self._incidents = []
        self._incident_seq = 0
        self._snoozed_tracks = {}

        # Remove leftover temporary uploaded videos from prior local sessions
        if not IS_CLOUD:
            for leftover in ROOT.glob("uploaded_input*.mp4"):
                leftover.unlink(missing_ok=True)

        # Load base configuration
        with open(ROOT / "config.yaml", "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f) or {}

        cam_id = int(self.cfg.get("camera_id", 0))
        self.is_webcam = not IS_CLOUD
        self.source = "sample.mp4" if IS_CLOUD else str(cam_id)
        self.confidence = float(self.cfg.get("confidence", 0.35))
        self.jacket_mode = self.cfg.get("jacket_mode", "smart")
        self.latest_stats = {
            "workers": 0,
            "violations": 0,
            "fps": 0.0,
            "latency_ms": 0.0,
            "source": "sample.mp4" if IS_CLOUD else f"Live Camera ({cam_id})",
            "is_webcam": not IS_CLOUD,
            "mode": "video",
            "jacket_mode": self.jacket_mode,
            "confidence": round(self.confidence, 2),
            "show_debug": self.show_debug,
            "paused": False,
        }

        self._init_pipeline()

        if not IS_CLOUD:
            threading.Thread(target=self._capture_loop, daemon=True).start()
            threading.Thread(target=self._process_loop, daemon=True).start()
        atexit.register(self.shutdown)

    def shutdown(self):
        """Release camera, logger, and temporary upload resources cleanly on exit."""
        self.running = False
        with self._frame_cond:
            self._frame_cond.notify_all()
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        if self.pipeline is not None:
            try:
                self.pipeline.close()
            except Exception:
                pass
        for path in list(self._stale_upload_paths) + ([self._active_upload_path] if self._active_upload_path else []):
            try:
                Path(path).unlink(missing_ok=True)
            except Exception:
                pass

    def _init_pipeline(self):
        cfg_model = self.cfg.get("model", "weights/best.pt")
        if (ROOT / cfg_model).exists():
            model_file = cfg_model
        elif (ROOT / "weights/best.pt").exists():
            model_file = "weights/best.pt"
        else:
            model_file = "weights/best.onnx"

        runtime_cfg = dict(self.cfg)
        log_path = None
        screenshot_dir = None
        if IS_CLOUD:
            tmp_dir = Path(tempfile.gettempdir())
            log_path = str(tmp_dir / "kora_violations.csv")
            screenshot_dir = str(tmp_dir / "kora_screenshots")
            runtime_cfg["save_violation_snapshots"] = False
            runtime_cfg["save_worker_crops"] = False
            runtime_cfg["enable_sqlite"] = False

        self.pipeline = PPEPipeline.from_config(
            runtime_cfg,
            model_path=str(ROOT / model_file),
            source_name=self.latest_stats["source"],
            log_path=log_path,
            screenshot_dir=screenshot_dir,
            show_debug=self.show_debug,
        )
        self.pipeline.conf = self.confidence
        self.pipeline.jacket_mode = self.jacket_mode
        self.pipeline.audio_alert = False

    def infer_stateless_frame(
        self,
        frame_bgr,
        confidence=None,
        show_debug=None,
        jacket_mode=None,
        jpeg_quality=80,
    ):
        """Run isolated stateless inference for one cloud request without mutating shared session state."""
        req_conf = self.confidence if confidence is None else max(0.05, min(0.95, float(confidence)))
        req_debug = self.show_debug if show_debug is None else bool(show_debug)
        req_jacket = (
            jacket_mode
            if jacket_mode in {"strict", "smart", "allow_dark"}
            else self.jacket_mode
        )

        with self._infer_lock:
            prev_conf = self.pipeline.conf
            prev_debug = self.pipeline.show_debug
            prev_jacket = self.pipeline.jacket_mode
            try:
                self.pipeline.conf = req_conf
                self.pipeline.show_debug = req_debug
                self.pipeline.jacket_mode = req_jacket
                annotated, records = self.pipeline.process_frame(
                    frame_bgr, is_static=True, log_events=False
                )
                latency = float(self.pipeline.last_latency_ms)
            finally:
                self.pipeline.conf = prev_conf
                self.pipeline.show_debug = prev_debug
                self.pipeline.jacket_mode = prev_jacket

        ok, buffer = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
        if not ok:
            raise RuntimeError("Failed to encode annotated JPEG frame.")
        b64_img = base64.b64encode(buffer.tobytes()).decode("ascii")
        client_records = []
        for idx, r in enumerate(records, start=1):
            is_viol = bool(r.get("violation"))
            client_records.append({
                "track_id": r.get("track_id") if r.get("track_id") is not None else idx,
                "box": [int(v) for v in r["box"]],
                "violation": is_viol,
                "tag": _build_violation_tag(r) if is_viol else "",
            })

        return {
            "status": "ok",
            "image_data_url": f"data:image/jpeg;base64,{b64_img}",
            "workers": len(records),
            "violations": sum(1 for r in records if r.get("violation")),
            "latency_ms": round(latency, 1),
            "records": client_records,
        }

    def _cleanup_stale_uploads(self):
        with self.lock:
            stale = list(self._stale_upload_paths)
            self._stale_upload_paths.clear()
        for path in stale:
            try:
                Path(path).unlink(missing_ok=True)
            except OSError:
                pass

    def _open_source_on_capture_thread(self):
        """Open or switch cv2.VideoCapture strictly from the capture thread."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self._cleanup_stale_uploads()

        with self.lock:
            is_cam = self.is_webcam
            src = self.source
            mode = self.mode
            self._source_dirty = False

        if mode != "video":
            return

        if is_cam:
            cam_id = int(self.cfg.get("camera_id", 0))
            cam_w = int(self.cfg.get("camera_width", 640))
            cam_h = int(self.cfg.get("camera_height", 480))
            cam_fps = int(self.cfg.get("camera_fps", 30))

            # Prefer Windows Media Foundation (MSMF) first for true ~30 FPS webcam capture,
            # falling back to DirectShow / default backend if a driver opens without yielding frames.
            cap = None
            for backend in (cv2.CAP_MSMF, cv2.CAP_DSHOW, None):
                candidate = cv2.VideoCapture(cam_id) if backend is None else cv2.VideoCapture(cam_id, backend)
                if not candidate.isOpened():
                    candidate.release()
                    continue
                candidate.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                candidate.set(cv2.CAP_PROP_FRAME_WIDTH, cam_w)
                candidate.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_h)
                candidate.set(cv2.CAP_PROP_FPS, cam_fps)
                candidate.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                got_frame = False
                for _ in range(3):
                    ok_read, test_frame = candidate.read()
                    if ok_read and test_frame is not None and test_frame.size > 0:
                        got_frame = True
                        break
                if got_frame:
                    cap = candidate
                    break
                candidate.release()

            if cap is not None:
                self.cap = cap
                self._video_fps = float(cam_fps)
                return

            # Fallback to demo video if camera cannot be accessed
            with self._infer_lock:
                with self.lock:
                    self.is_webcam = False
                    self.source = "sample.mp4"
                    self.latest_stats["source"] = "sample.mp4"
                    self.latest_stats["is_webcam"] = False
                    self.latest_stats["mode"] = "video"
                    self._source_gen += 1
                    self._reset_incidents()
                    if self.pipeline:
                        self.pipeline.reset_tracking()
                        self.pipeline.logger.source_name = "sample.mp4"
            src = "sample.mp4"

        vid_path = ROOT / src
        if not vid_path.exists():
            vid_path = ROOT / "sample.mp4"
        cap = cv2.VideoCapture(str(vid_path))
        self.cap = cap
        self._video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    def _reset_incidents(self):
        self._incidents.clear()
        self.recent_events.clear()
        self._snoozed_tracks.clear()
        self._incident_seq = 0

    def clear_events(self):
        """Dismiss current violation log items and snooze currently active alerts briefly."""
        now_mono = time.monotonic()
        with self.lock:
            for inc in self._incidents:
                if inc["status"] == "active" and inc.get("track_id") is not None:
                    self._snoozed_tracks[inc["track_id"]] = now_mono + 45.0
            self._incidents.clear()
            self.recent_events.clear()

    def _sync_recent_events(self):
        active = sorted(
            [i for i in self._incidents if i["status"] == "active"],
            key=lambda i: i["last_seen_ts"],
            reverse=True,
        )
        resolved = sorted(
            [i for i in self._incidents if i["status"] != "active"],
            key=lambda i: i["last_seen_ts"],
            reverse=True,
        )
        ordered = (active + resolved)[:10]
        self._incidents = ordered
        self.recent_events = [
            {
                "id": i["id"],
                "worker": i["worker"],
                "violation": i["violation"],
                "status": i["status"],
                "first_seen": i["first_seen"],
                "time": i["time"],
                "duration_s": i["duration_s"],
            }
            for i in ordered
        ]

    def _find_matching_incident(self, tid, box, now_mono, matched_ids):
        if tid is not None:
            for inc in self._incidents:
                if inc["id"] in matched_ids:
                    continue
                if inc["track_id"] == tid and (
                    inc["status"] == "active" or (now_mono - inc["last_seen_ts"]) <= 2.5
                ):
                    return inc

        bx1, by1, bx2, by2 = box
        cx, cy = (bx1 + bx2) * 0.5, (by1 + by2) * 0.5
        diag = max(20.0, float(np.hypot(bx2 - bx1, by2 - by1)))
        for inc in self._incidents:
            if inc["id"] in matched_ids:
                continue
            if inc["status"] != "active" and (now_mono - inc["last_seen_ts"]) > 3.5:
                continue
            ibox = inc.get("box")
            if not ibox:
                continue
            if _box_iou_xyxy(box, ibox) >= 0.25:
                return inc
            icx, icy = (ibox[0] + ibox[2]) * 0.5, (ibox[1] + ibox[3]) * 0.5
            if np.hypot(cx - icx, cy - icy) <= 0.45 * diag:
                return inc
        return None

    def _update_live_incidents(self, records):
        """Maintain 1 consolidated incident card per violating worker instead of repeating rows."""
        now_mono = time.monotonic()
        now_str = datetime.now().strftime("%H:%M:%S")
        matched_ids = set()

        for idx, r in enumerate(records, start=1):
            tid = r.get("track_id")
            box = r["box"]
            if r.get("violation"):
                if tid is not None and self._snoozed_tracks.get(tid, 0.0) > now_mono:
                    continue
                tag = _build_violation_tag(r)
                inc = self._find_matching_incident(tid, box, now_mono, matched_ids)
                if inc is not None:
                    matched_ids.add(inc["id"])
                    inc["track_id"] = tid if tid is not None else inc["track_id"]
                    inc["violation"] = tag
                    inc["time"] = now_str
                    inc["last_seen_ts"] = now_mono
                    inc["box"] = box
                    inc["status"] = "active"
                    inc["duration_s"] = int(max(0, now_mono - inc["started_ts"]))
                else:
                    self._incident_seq += 1
                    w_num = tid if tid is not None else idx
                    new_inc = {
                        "id": self._incident_seq,
                        "track_id": tid,
                        "worker": f"Worker {w_num}",
                        "violation": tag,
                        "status": "active",
                        "first_seen": now_str,
                        "time": now_str,
                        "duration_s": 0,
                        "box": box,
                        "started_ts": now_mono,
                        "last_seen_ts": now_mono,
                    }
                    self._incidents.append(new_inc)
                    matched_ids.add(new_inc["id"])
            else:
                if tid is not None:
                    self._snoozed_tracks.pop(tid, None)
                for inc in self._incidents:
                    if inc["status"] == "active" and inc["id"] not in matched_ids:
                        if (tid is not None and inc["track_id"] == tid) or (
                            inc.get("box") and _box_iou_xyxy(box, inc["box"]) >= 0.28
                        ):
                            inc["status"] = "resolved"
                            inc["time"] = now_str
                            inc["duration_s"] = int(max(0, now_mono - inc["started_ts"]))
                            matched_ids.add(inc["id"])
                            break

        # Auto-resolve active incidents after a worker leaves frame for > 3.5s
        for inc in self._incidents:
            if inc["status"] == "active" and inc["id"] not in matched_ids:
                if (now_mono - inc["last_seen_ts"]) > 3.5:
                    inc["status"] = "resolved"
                    inc["time"] = now_str
                    inc["duration_s"] = int(max(0, inc["last_seen_ts"] - inc["started_ts"]))

        self._sync_recent_events()

    def switch_source(self, is_webcam=False, video_name="sample.mp4"):
        with self._infer_lock:
            with self.lock:
                cam_id = int(self.cfg.get("camera_id", 0))
                source_label = f"Live Camera ({cam_id})" if is_webcam else video_name
                self._source_gen += 1
                self._loop_reset_pending = False
                if self._active_upload_path is not None:
                    self._stale_upload_paths.append(self._active_upload_path)
                    self._active_upload_path = None
                self.mode = "video"
                self.paused = False
                self._uploaded_image_frame = None
                self.is_webcam = is_webcam
                self.source = str(cam_id) if is_webcam else video_name
                self.latest_stats["source"] = source_label
                self.latest_stats["is_webcam"] = is_webcam
                self.latest_stats["mode"] = "video"
                self.latest_stats["paused"] = False
                self._reset_incidents()
                if self.pipeline:
                    self.pipeline.reset_tracking()
                    self.pipeline.logger.source_name = source_label
                self._source_dirty = True

    def toggle_pause(self, paused=None):
        with self.lock:
            self.paused = (not self.paused) if paused is None else bool(paused)
            self.latest_stats["paused"] = self.paused
            return self.paused

    def _reprocess_static_image(self):
        """Re-run inference on the currently loaded static image without nesting locks."""
        with self.lock:
            if self.mode != "image" or self._uploaded_image_frame is None:
                return
            frame_copy = self._uploaded_image_frame.copy()
            pipeline = self.pipeline
            img_gen = self._source_gen

        with self._infer_lock:
            annotated, records = pipeline.process_frame(frame_copy, is_static=True, log_events=False)

        worker_count = len(records)
        active_violations = sum(1 for r in records if r.get("violation"))
        latency = pipeline.last_latency_ms
        ok, buffer = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])

        with self.lock:
            if self.mode != "image" or img_gen != self._source_gen:
                return
            self.latest_stats["workers"] = worker_count
            self.latest_stats["violations"] = active_violations
            self.latest_stats["latency_ms"] = round(latency, 1)
            self.latest_stats["fps"] = round(1000.0 / latency, 1) if latency > 0 else 0.0

            self._reset_incidents()
            now_str = datetime.now().strftime("%H:%M:%S")
            now_mono = time.monotonic()
            for idx, r in enumerate(records, start=1):
                if r.get("violation"):
                    self._incident_seq += 1
                    w_num = r.get("track_id") if r.get("track_id") is not None else idx
                    self._incidents.append({
                        "id": self._incident_seq,
                        "track_id": w_num,
                        "worker": f"Worker {w_num}",
                        "violation": _build_violation_tag(r),
                        "status": "active",
                        "first_seen": now_str,
                        "time": now_str,
                        "duration_s": 0,
                        "box": r["box"],
                        "started_ts": now_mono,
                        "last_seen_ts": now_mono,
                    })
            self._sync_recent_events()

        if ok:
            jpeg_bytes = buffer.tobytes()
            with self._frame_cond:
                self.current_image_bytes = jpeg_bytes
                self._output_bytes = jpeg_bytes
                self._output_seq += 1
                self._frame_cond.notify_all()

    def process_image(self, image_bytes, filename="uploaded_image.jpg"):
        """Run PPE detection on a single uploaded or internet image with zero disk footprint."""
        frame = _decode_image_bytes(image_bytes)
        if frame is None:
            return False, "Failed to decode image (unsupported format or corrupted file)"

        with self.lock:
            self._source_gen += 1
            self._loop_reset_pending = False
            if self._active_upload_path is not None:
                self._stale_upload_paths.append(self._active_upload_path)
                self._active_upload_path = None
            self.mode = "image"
            self.paused = False
            self._uploaded_image_frame = frame
            self._source_dirty = True
            self.latest_stats["source"] = filename
            self.latest_stats["is_webcam"] = False
            self.latest_stats["mode"] = "image"
            self.latest_stats["paused"] = False

        self._reprocess_static_image()
        return True, "Image processed successfully"

    def process_uploaded_video(self, video_bytes, filename="uploaded_video.mp4"):
        """Validate, save temporary uploaded video, and switch source stream."""
        with self.lock:
            self._upload_seq += 1
            upload_name = f"uploaded_input_{self._upload_seq}.mp4"
        target_path = ROOT / upload_name
        with open(target_path, "wb") as f:
            f.write(video_bytes)

        test_cap = cv2.VideoCapture(str(target_path))
        ok_open = test_cap.isOpened()
        ok_read = False
        if ok_open:
            ok_read, _ = test_cap.read()
        test_cap.release()
        if not ok_open or not ok_read:
            target_path.unlink(missing_ok=True)
            return False, "Unsupported or corrupted video file (could not decode frames)"

        with self._infer_lock:
            with self.lock:
                self._source_gen += 1
                self._loop_reset_pending = False
                if self._active_upload_path is not None:
                    self._stale_upload_paths.append(self._active_upload_path)
                self._active_upload_path = target_path
                self.mode = "video"
                self.paused = False
                self._uploaded_image_frame = None
                self.is_webcam = False
                self.source = upload_name
                self.latest_stats["source"] = filename
                self.latest_stats["is_webcam"] = False
                self.latest_stats["mode"] = "video"
                self.latest_stats["paused"] = False
                self._reset_incidents()
                if self.pipeline:
                    self.pipeline.reset_tracking()
                    self.pipeline.logger.source_name = filename
                self._source_dirty = True

        return True, "Video loaded successfully"

    def set_confidence(self, conf):
        val = max(0.05, min(0.95, float(conf)))
        with self.lock:
            self.confidence = val
            self.latest_stats["confidence"] = round(val, 2)
            if self.pipeline:
                self.pipeline.conf = val
        self._reprocess_static_image()

    def set_debug(self, show_debug):
        flag = bool(show_debug)
        with self.lock:
            self.show_debug = flag
            self.latest_stats["show_debug"] = flag
            if self.pipeline:
                self.pipeline.show_debug = flag
        self._reprocess_static_image()

    def set_jacket_mode(self, mode):
        valid_mode = mode if mode in {"strict", "smart", "allow_dark"} else "smart"
        with self.lock:
            self.jacket_mode = valid_mode
            self.latest_stats["jacket_mode"] = valid_mode
            if self.pipeline:
                self.pipeline.jacket_mode = valid_mode
        self._reprocess_static_image()
        return valid_mode

    def _capture_loop(self):
        """Continuously reads frames on a single thread, draining webcam buffer for zero lag."""
        self._open_source_on_capture_thread()
        read_failures = 0
        while self.running:
            with self.lock:
                dirty = self._source_dirty
                mode = self.mode
                is_cam = self.is_webcam
                is_paused = self.paused

            if dirty or (mode == "video" and (self.cap is None or not self.cap.isOpened())):
                self._open_source_on_capture_thread()
                read_failures = 0
                with self.lock:
                    mode = self.mode
                    is_cam = self.is_webcam

            if mode != "video" or self.cap is None or not self.cap.isOpened():
                time.sleep(0.05)
                continue

            if is_paused and not is_cam:
                time.sleep(0.05)
                continue

            t_start = time.perf_counter()
            ret, frame = self.cap.read()
            if not ret:
                read_failures += 1
                if not is_cam:
                    if read_failures >= 30:
                        self.cap.release()
                        self.cap = None
                        time.sleep(0.05)
                    else:
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        with self.lock:
                            self._loop_reset_pending = True
                        time.sleep(0.01)
                else:
                    time.sleep(0.02)
                continue
            read_failures = 0

            with self.lock:
                if self.mode == "video" and not self._source_dirty:
                    self._raw_frame = frame
                    self._raw_seq += 1

            # Pace recorded video playback at native FPS; never sleep on live webcam
            if not is_cam and self._video_fps > 0:
                target_dt = 1.0 / min(30.0, self._video_fps)
                elapsed = time.perf_counter() - t_start
                if elapsed < target_dt:
                    time.sleep(target_dt - elapsed)

    def _process_loop(self):
        """Runs pipeline inference on the freshest captured frame without blocking API routes."""
        last_seq = -1
        while self.running:
            frame = None
            frame_gen = -1
            loop_reset = False
            with self.lock:
                if self.paused:
                    frame = None
                elif self.mode == "video" and self._raw_frame is not None and self._raw_seq != last_seq:
                    frame = self._raw_frame.copy()
                    last_seq = self._raw_seq
                    frame_gen = self._source_gen
                    loop_reset = self._loop_reset_pending
                    self._loop_reset_pending = False
                    pipeline = self.pipeline

            if frame is None:
                time.sleep(0.003)
                continue

            with self._infer_lock:
                if loop_reset:
                    pipeline.reset_tracking()
                annotated, records = pipeline.process_frame(frame)

            worker_count = len(records)
            active_violations = sum(1 for r in records if r.get("violation"))
            latency = pipeline.last_latency_ms
            fps = pipeline.avg_fps if pipeline.avg_fps > 0 else ((1000.0 / latency) if latency > 0 else 0.0)

            with self.lock:
                if frame_gen != self._source_gen or self.mode != "video":
                    continue
                if loop_reset:
                    now_str = datetime.now().strftime("%H:%M:%S")
                    for inc in self._incidents:
                        if inc["status"] == "active":
                            inc["status"] = "resolved"
                            inc["time"] = now_str
                self.latest_stats["workers"] = worker_count
                self.latest_stats["violations"] = active_violations
                self.latest_stats["latency_ms"] = round(latency, 1)
                self.latest_stats["fps"] = round(fps, 1)
                self._update_live_incidents(records)

            ok, buffer = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if ok:
                jpeg_bytes = buffer.tobytes()
                with self._frame_cond:
                    self._output_bytes = jpeg_bytes
                    self._output_seq += 1
                    self._frame_cond.notify_all()

    def generate_frames(self):
        last_sent_seq = -1
        while self.running:
            with self._frame_cond:
                while self.running and self._output_seq == last_sent_seq:
                    self._frame_cond.wait(timeout=0.5)
                frame_bytes = self.current_image_bytes if self.mode == "image" else self._output_bytes
                last_sent_seq = self._output_seq

            if frame_bytes is not None:
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")


manager = StreamManager()

# ==================== HTML / CSS / JS TEMPLATE ====================
HTML_PAGE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Kora — Real-Time PPE Safety Compliance</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-page: #0b0b0c;
            --bg-card: #141415;
            --bg-card-subtle: #19191b;
            --border-card: #232325;
            --border-subtle: #1c1c1e;
            --accent-amber: #f5b942;
            --accent-amber-glow: rgba(245, 185, 66, 0.15);
            --accent-amber-subtle: rgba(245, 185, 66, 0.08);
            --danger-red: #ef4444;
            --danger-red-bg: rgba(239, 68, 68, 0.1);
            --danger-red-border: rgba(239, 68, 68, 0.3);
            --success-green: #22c55e;
            --success-green-bg: rgba(34, 197, 94, 0.1);
            --success-green-border: rgba(34, 197, 94, 0.3);
            --text-primary: #f4f4f6;
            --text-secondary: #8a8a93;
            --text-muted: #5e5e66;
            --radius-card: 14px;
            --radius-sm: 8px;
            --font-sans: 'Inter', system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
            --font-mono: 'JetBrains Mono', monospace;
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }

        html {
            scroll-behavior: smooth;
        }

        body {
            background-color: var(--bg-page);
            color: var(--text-primary);
            font-family: var(--font-sans);
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            overflow-x: hidden;
            line-height: 1.5;
            -webkit-font-smoothing: antialiased;
        }

        /* Top Navigation */
        header {
            background: rgba(11, 11, 12, 0.88);
            backdrop-filter: blur(14px);
            border-bottom: 1px solid var(--border-card);
            padding: 16px 36px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            position: sticky;
            top: 0;
            z-index: 100;
        }

        .nav-left {
            display: flex;
            align-items: center;
            gap: 12px;
        }

        .logo-symbol {
            width: 36px;
            height: 36px;
            border-radius: 10px;
            background: #19191b;
            border: 1px solid var(--border-card);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 18px;
        }

        .logo-text {
            font-size: 19px;
            font-weight: 800;
            letter-spacing: -0.4px;
            color: var(--text-primary);
        }

        .logo-text span {
            color: var(--accent-amber);
        }

        .nav-right {
            display: flex;
            align-items: center;
            gap: 24px;
        }

        .nav-tabs {
            display: flex;
            align-items: center;
            gap: 6px;
            background: #141415;
            padding: 4px;
            border-radius: 10px;
            border: 1px solid var(--border-card);
        }

        .nav-tab {
            background: transparent;
            color: var(--text-secondary);
            border: none;
            padding: 7px 16px;
            border-radius: 7px;
            font-size: 13px;
            font-weight: 600;
            cursor: pointer;
            text-decoration: none;
            transition: all 0.2s ease;
        }

        .nav-tab:hover {
            color: var(--text-primary);
        }

        .nav-tab.active {
            background: var(--accent-amber);
            color: #0b0b0c;
            box-shadow: 0 2px 10px rgba(245, 185, 66, 0.25);
        }

        .live-badge {
            display: flex;
            align-items: center;
            gap: 7px;
            background: var(--accent-amber-subtle);
            border: 1px solid rgba(245, 185, 66, 0.35);
            color: var(--accent-amber);
            padding: 6px 14px;
            border-radius: 20px;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.6px;
            text-transform: uppercase;
            transition: all 0.25s ease;
        }

        .live-badge.paused {
            background: rgba(140, 140, 145, 0.08);
            border-color: rgba(140, 140, 145, 0.25);
            color: var(--text-secondary);
        }

        .live-dot {
            width: 7px;
            height: 7px;
            background-color: var(--accent-amber);
            border-radius: 50%;
            box-shadow: 0 0 0 rgba(245, 185, 66, 0.7);
            animation: pulse-amber 1.8s infinite;
        }

        .live-badge.paused .live-dot {
            background-color: var(--text-muted);
            box-shadow: none;
            animation: none;
        }

        @keyframes pulse-amber {
            0% { box-shadow: 0 0 0 0 rgba(245, 185, 66, 0.7); }
            70% { box-shadow: 0 0 0 7px rgba(245, 185, 66, 0); }
            100% { box-shadow: 0 0 0 0 rgba(245, 185, 66, 0); }
        }

        .jacket-select {
            width: 100%;
            background: #1c1c1e;
            color: #f4f4f6;
            border: 1px solid var(--border-card);
            border-radius: 8px;
            padding: 8px 10px;
            font-size: 12.5px;
            font-family: var(--font-sans);
            cursor: pointer;
            outline: none;
            transition: border-color 0.2s ease;
        }

        .jacket-select:hover, .jacket-select:focus {
            border-color: rgba(245, 185, 66, 0.55);
        }

        .pause-btn {
            background: #19191b;
            border: 1px solid var(--border-card);
            color: var(--text-secondary);
            padding: 5px 12px;
            border-radius: 7px;
            font-size: 12px;
            font-weight: 600;
            cursor: pointer;
            display: inline-flex;
            align-items: center;
            gap: 5px;
            transition: all 0.2s ease;
        }

        .pause-btn:hover {
            color: var(--text-primary);
            border-color: rgba(245, 185, 66, 0.4);
        }

        .pause-btn.is-paused {
            background: var(--accent-amber-subtle);
            color: var(--accent-amber);
            border-color: rgba(245, 185, 66, 0.4);
        }

        .adv-toggle-btn {
            background: #19191b;
            border: 1px solid var(--border-card);
            color: var(--text-secondary);
            padding: 4px 10px;
            border-radius: 6px;
            font-size: 11px;
            font-weight: 600;
            cursor: pointer;
            display: inline-flex;
            align-items: center;
            gap: 5px;
            transition: all 0.2s ease;
        }

        .adv-toggle-btn:hover {
            color: var(--accent-amber);
            border-color: rgba(245, 185, 66, 0.35);
        }

        .clear-log-btn {
            background: #19191b;
            border: 1px solid var(--border-card);
            color: var(--text-secondary);
            padding: 3px 10px;
            border-radius: 6px;
            font-size: 11px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.2s ease;
        }

        .clear-log-btn:hover {
            color: var(--danger-red);
            border-color: var(--danger-red-border);
            background: rgba(239, 68, 68, 0.08);
        }

        .current-viol-row {
            font-size: 12px;
            font-weight: 600;
            color: var(--text-secondary);
            background: #111112;
            border: 1px solid var(--border-card);
            padding: 7px 12px;
            border-radius: 8px;
            display: flex;
            align-items: center;
            gap: 6px;
            transition: all 0.25s ease;
        }

        .current-viol-row.danger {
            color: var(--danger-red);
            background: var(--danger-red-bg);
            border-color: var(--danger-red-border);
        }

        /* Main Content Container */
        .page-content {
            flex: 1;
            max-width: 1680px;
            width: 100%;
            margin: 0 auto;
            padding: 28px 36px 60px 36px;
            display: flex;
            flex-direction: column;
            gap: 40px;
        }

        /* Top Header Intro */
        .view-intro {
            display: flex;
            flex-direction: column;
            gap: 4px;
        }

        .view-intro h2 {
            font-size: 26px;
            font-weight: 800;
            letter-spacing: -0.5px;
            color: var(--text-primary);
        }

        .view-intro h2 span {
            color: var(--accent-amber);
        }

        .view-intro p {
            font-size: 13px;
            color: var(--text-secondary);
        }

        /* Workspace Grid */
        .dashboard-grid {
            display: grid;
            grid-template-columns: minmax(0, 1fr) 400px;
            gap: 24px;
            align-items: start;
        }

        @media (max-width: 1180px) {
            .dashboard-grid {
                grid-template-columns: minmax(0, 1fr);
            }
        }

        /* Card Surface Base */
        .card-surface {
            background-color: var(--bg-card);
            border: 1px solid var(--border-card);
            border-radius: var(--radius-card);
            overflow: hidden;
        }

        /* Video Stream Left Card */
        .video-card {
            display: flex;
            flex-direction: column;
            min-width: 0;
        }

        .video-card-header {
            padding: 14px 20px;
            border-bottom: 1px solid var(--border-card);
            background: #111112;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 12px;
        }

        .source-switch-group {
            display: flex;
            flex-wrap: wrap;
            background: #0b0b0c;
            padding: 4px;
            border-radius: 9px;
            border: 1px solid var(--border-card);
            gap: 4px;
        }

        .source-btn {
            background: transparent;
            color: var(--text-secondary);
            border: none;
            padding: 6px 14px;
            border-radius: 7px;
            font-size: 12px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.2s ease;
            display: inline-flex;
            align-items: center;
            gap: 6px;
        }

        .source-btn:hover:not(.active) {
            color: var(--text-primary);
        }

        .source-btn.active {
            background: var(--accent-amber);
            color: #0b0b0c;
            font-weight: 700;
            box-shadow: 0 2px 8px rgba(245, 185, 66, 0.25);
        }

        .source-label {
            font-family: var(--font-mono);
            font-size: 12px;
            color: var(--text-muted);
            max-width: 240px;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        .video-viewport {
            background: #050506;
            min-height: 460px;
            display: flex;
            align-items: center;
            justify-content: center;
            position: relative;
            transition: all 0.2s ease;
        }

        @media (max-width: 768px) {
            header {
                padding: 12px 16px;
                flex-wrap: wrap;
                gap: 12px;
            }
            .nav-right {
                width: 100%;
                justify-content: space-between;
                gap: 10px;
            }
            .nav-tabs {
                overflow-x: auto;
            }
            .nav-tab {
                padding: 6px 10px;
                font-size: 12px;
                white-space: nowrap;
            }
            .page-content {
                padding: 18px 16px 40px 16px;
                gap: 24px;
            }
            .video-viewport {
                min-height: 240px;
            }
            .source-label {
                max-width: 180px;
            }
            footer {
                padding: 18px 16px;
                flex-direction: column;
                gap: 8px;
                text-align: center;
            }
        }

        .video-viewport.drag-over,
        .upload-dropzone.drag-over {
            outline: 2px dashed var(--accent-amber);
            outline-offset: -6px;
            background: rgba(245, 185, 66, 0.06);
        }

        .upload-panel {
            display: none;
            padding: 10px 16px;
            background: #101013;
            border-bottom: 1px solid var(--border-card);
            flex-direction: column;
            gap: 8px;
        }

        .upload-panel.open {
            display: flex;
        }

        .upload-dropzone {
            border: 1.5px dashed #34343d;
            border-radius: 9px;
            background: rgba(245, 185, 66, 0.025);
            padding: 10px 14px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            flex-wrap: wrap;
            transition: all 0.2s ease;
        }

        .upload-drop-info {
            display: flex;
            flex-direction: column;
            gap: 2px;
            min-width: 210px;
        }

        .upload-drop-title {
            font-size: 12.5px;
            font-weight: 700;
            color: var(--text-primary);
        }

        .upload-drop-sub {
            font-size: 11px;
            color: var(--text-secondary);
        }

        .upload-drop-actions {
            display: flex;
            align-items: center;
            gap: 8px;
            flex: 1;
            justify-content: flex-end;
            flex-wrap: wrap;
        }

        .upload-browse-btn {
            background: var(--accent-amber);
            color: #0b0b0c;
            border: none;
            padding: 7px 13px;
            border-radius: 7px;
            font-size: 12px;
            font-weight: 700;
            cursor: pointer;
            white-space: nowrap;
            transition: opacity 0.15s ease;
        }

        .upload-browse-btn:hover {
            opacity: 0.9;
        }

        .upload-close-btn {
            background: #1d1d21;
            color: var(--text-secondary);
            border: 1px solid var(--border-card);
            padding: 6px 10px;
            border-radius: 7px;
            font-size: 12px;
            cursor: pointer;
        }

        .upload-close-btn:hover {
            color: var(--text-primary);
        }

        .upload-url-input {
            flex: 1;
            min-width: 180px;
            max-width: 300px;
            background: #161619;
            border: 1px solid var(--border-card);
            border-radius: 7px;
            padding: 7px 11px;
            color: var(--text-primary);
            font-size: 11.5px;
            font-family: var(--font-mono);
            outline: none;
        }

        .upload-url-input:focus {
            border-color: var(--accent-amber);
        }

        .upload-url-btn {
            background: #232328;
            color: var(--text-primary);
            border: 1px solid #35353c;
            padding: 7px 12px;
            border-radius: 7px;
            font-size: 12px;
            font-weight: 600;
            cursor: pointer;
            white-space: nowrap;
        }

        .upload-url-btn:hover {
            border-color: var(--accent-amber);
            color: var(--accent-amber);
        }

        .upload-overlay-badge {
            position: absolute;
            top: 20px;
            right: 20px;
            background: rgba(11, 11, 12, 0.92);
            border: 1px solid var(--accent-amber);
            color: var(--accent-amber);
            font-size: 12px;
            font-weight: 700;
            padding: 8px 16px;
            border-radius: 8px;
            box-shadow: 0 4px 16px rgba(0,0,0,0.6);
            z-index: 20;
            display: flex;
            align-items: center;
            gap: 8px;
        }

        .video-stream-img {
            width: 100%;
            height: auto;
            max-height: 720px;
            object-fit: contain;
            display: block;
        }

        /* Right Column Sidebar */
        .sidebar-col {
            display: flex;
            flex-direction: column;
            gap: 18px;
            min-width: 0;
        }

        /* KPI Metric Cards (2x2 Grid) */
        .kpi-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 12px;
        }

        .kpi-card {
            background-color: var(--bg-card);
            border: 1px solid var(--border-card);
            border-radius: var(--radius-card);
            padding: 16px 18px;
            display: flex;
            flex-direction: column;
            gap: 6px;
            transition: border-color 0.2s ease;
        }

        .kpi-header {
            font-size: 11px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.6px;
            color: var(--text-muted);
        }

        .kpi-number {
            font-size: 32px;
            font-weight: 800;
            font-family: var(--font-mono);
            letter-spacing: -1px;
            color: var(--text-primary);
            line-height: 1.1;
        }

        .kpi-card.violations .kpi-number {
            color: var(--success-green);
            transition: color 0.3s ease;
        }

        .kpi-card.violations.danger {
            border-color: var(--danger-red-border);
            background: rgba(239, 68, 68, 0.03);
        }

        .kpi-card.violations.danger .kpi-number {
            color: var(--danger-red);
        }

        /* Detection Controls Card */
        .controls-card {
            background-color: var(--bg-card);
            border: 1px solid var(--border-card);
            border-radius: var(--radius-card);
            padding: 18px;
            display: flex;
            flex-direction: column;
            gap: 16px;
        }

        .card-title {
            font-size: 13px;
            font-weight: 700;
            letter-spacing: 0.5px;
            text-transform: uppercase;
            color: var(--text-secondary);
            display: flex;
            align-items: center;
            justify-content: space-between;
        }

        .slider-wrapper {
            display: flex;
            flex-direction: column;
            gap: 8px;
        }

        .slider-label-row {
            display: flex;
            justify-content: space-between;
            font-size: 12px;
            font-weight: 600;
            color: var(--text-secondary);
        }

        .slider-value-pill {
            font-family: var(--font-mono);
            font-size: 12px;
            color: var(--accent-amber);
            background: var(--accent-amber-subtle);
            padding: 1px 7px;
            border-radius: 5px;
            border: 1px solid rgba(245, 185, 66, 0.2);
        }

        input[type="range"] {
            -webkit-appearance: none;
            width: 100%;
            height: 6px;
            background: #232325;
            border-radius: 3px;
            outline: none;
        }

        input[type="range"]::-webkit-slider-thumb {
            -webkit-appearance: none;
            width: 16px;
            height: 16px;
            border-radius: 50%;
            background: var(--accent-amber);
            cursor: pointer;
            box-shadow: 0 0 10px rgba(245, 185, 66, 0.6);
            transition: transform 0.1s ease;
        }

        input[type="range"]::-webkit-slider-thumb:hover {
            transform: scale(1.15);
        }

        .toggle-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-size: 13px;
            font-weight: 500;
            color: var(--text-secondary);
        }

        .toggle-switch {
            position: relative;
            display: inline-block;
            width: 38px;
            height: 22px;
        }

        .toggle-switch input {
            opacity: 0;
            width: 0;
            height: 0;
        }

        .slider-round {
            position: absolute;
            cursor: pointer;
            top: 0; left: 0; right: 0; bottom: 0;
            background-color: #232325;
            border-radius: 22px;
            transition: 0.25s;
        }

        .slider-round:before {
            position: absolute;
            content: "";
            height: 16px;
            width: 16px;
            left: 3px;
            bottom: 3px;
            background-color: #f4f4f6;
            border-radius: 50%;
            transition: 0.25s;
        }

        input:checked + .slider-round {
            background-color: var(--accent-amber);
        }

        input:checked + .slider-round:before {
            transform: translateX(16px);
            background-color: #0b0b0c;
        }

        /* Violation Log Card */
        .log-card {
            background-color: var(--bg-card);
            border: 1px solid var(--border-card);
            border-radius: var(--radius-card);
            padding: 18px;
            display: flex;
            flex-direction: column;
            gap: 14px;
            min-height: 280px;
            max-height: 380px;
        }

        .log-feed-list {
            overflow-y: auto;
            display: flex;
            flex-direction: column;
            gap: 10px;
            padding-right: 4px;
        }

        .log-feed-list::-webkit-scrollbar {
            width: 4px;
        }

        .log-feed-list::-webkit-scrollbar-thumb {
            background: var(--border-card);
            border-radius: 4px;
        }

        .log-item {
            background: #111112;
            border: 1px solid var(--border-card);
            border-left: 3px solid var(--danger-red);
            border-radius: 8px;
            padding: 10px 12px;
            display: flex;
            flex-direction: column;
            gap: 5px;
            animation: fadeIn 0.2s ease;
        }

        .log-item.resolved {
            border-left-color: var(--success-green);
            opacity: 0.72;
        }

        .log-status-pill {
            font-family: var(--font-mono);
            font-size: 10px;
            font-weight: 700;
            padding: 2px 7px;
            border-radius: 10px;
            letter-spacing: 0.3px;
        }

        .log-status-pill.active {
            color: var(--danger-red);
            background: var(--danger-red-bg);
            border: 1px solid var(--danger-red-border);
        }

        .log-status-pill.resolved {
            color: var(--success-green);
            background: var(--success-green-bg);
            border: 1px solid var(--success-green-border);
        }

        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(-4px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .log-item-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 6px;
        }

        .log-worker-tag {
            font-size: 13px;
            font-weight: 700;
            color: var(--text-primary);
        }

        .log-missing-pills {
            display: flex;
            gap: 6px;
        }

        .pill-missing {
            font-size: 11px;
            font-weight: 600;
            color: var(--danger-red);
            background: var(--danger-red-bg);
            border: 1px solid var(--danger-red-border);
            padding: 1px 8px;
            border-radius: 12px;
        }

        .log-item-time {
            font-family: var(--font-mono);
            font-size: 11px;
            color: var(--text-muted);
        }

        .log-suggestion {
            font-size: 12px;
            color: var(--text-secondary);
            display: flex;
            align-items: center;
            gap: 5px;
        }

        .log-suggestion::before {
            content: "↳";
            color: var(--accent-amber);
            font-weight: bold;
        }

        .compliant-state-card {
            background: var(--success-green-bg);
            border: 1px solid var(--success-green-border);
            border-radius: 10px;
            padding: 24px 16px;
            text-align: center;
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 8px;
        }

        .compliant-state-icon {
            font-size: 26px;
        }

        .compliant-state-title {
            color: var(--success-green);
            font-size: 14px;
            font-weight: 700;
            letter-spacing: -0.2px;
        }

        .compliant-state-desc {
            font-size: 12px;
            color: var(--text-secondary);
            max-width: 260px;
        }

        /* How It Works Section */
        .section-container {
            margin-top: 10px;
            display: flex;
            flex-direction: column;
            gap: 20px;
            scroll-margin-top: 90px;
        }

        .section-header {
            display: flex;
            flex-direction: column;
            gap: 4px;
        }

        .section-header h3 {
            font-size: 22px;
            font-weight: 800;
            letter-spacing: -0.4px;
            color: var(--text-primary);
        }

        .section-header h3 span {
            color: var(--accent-amber);
        }

        .section-header p {
            font-size: 13px;
            color: var(--text-secondary);
        }

        .how-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 16px;
        }

        @media (max-width: 960px) {
            .how-grid {
                grid-template-columns: repeat(2, 1fr);
            }
        }

        @media (max-width: 600px) {
            .how-grid {
                grid-template-columns: 1fr;
            }
        }

        .step-card {
            background: var(--bg-card);
            border: 1px solid var(--border-card);
            border-radius: var(--radius-card);
            padding: 22px;
            display: flex;
            flex-direction: column;
            gap: 12px;
            position: relative;
        }

        .step-num {
            font-size: 11px;
            font-weight: 700;
            font-family: var(--font-mono);
            color: var(--accent-amber);
            background: var(--accent-amber-subtle);
            border: 1px solid rgba(245, 185, 66, 0.25);
            width: fit-content;
            padding: 3px 9px;
            border-radius: 6px;
        }

        .step-title {
            font-size: 16px;
            font-weight: 700;
            color: var(--text-primary);
        }

        .step-desc {
            font-size: 13px;
            color: var(--text-secondary);
            line-height: 1.5;
        }

        /* FAQ Accordion Section */
        .faq-accordion {
            display: flex;
            flex-direction: column;
            gap: 12px;
            max-width: 1000px;
        }

        .faq-item {
            background: var(--bg-card);
            border: 1px solid var(--border-card);
            border-radius: var(--radius-card);
            overflow: hidden;
            transition: border-color 0.2s ease;
        }

        .faq-item.open {
            border-color: rgba(245, 185, 66, 0.35);
        }

        .faq-trigger {
            width: 100%;
            background: transparent;
            border: none;
            padding: 18px 22px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            cursor: pointer;
            text-align: left;
            color: var(--text-primary);
            font-size: 15px;
            font-weight: 600;
            font-family: var(--font-sans);
        }

        .faq-trigger:hover {
            color: var(--accent-amber);
        }

        .faq-icon {
            font-size: 18px;
            color: var(--accent-amber);
            transition: transform 0.25s ease;
        }

        .faq-item.open .faq-icon {
            transform: rotate(45deg);
        }

        .faq-body {
            max-height: 0;
            overflow: hidden;
            transition: max-height 0.3s ease, padding 0.3s ease;
            padding: 0 22px;
            font-size: 13.5px;
            color: var(--text-secondary);
            line-height: 1.6;
        }

        .faq-item.open .faq-body {
            max-height: 320px;
            padding: 0 22px 18px 22px;
        }

        /* Footer */
        footer {
            border-top: 1px solid var(--border-card);
            padding: 24px 36px;
            margin-top: auto;
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 12px;
            color: var(--text-muted);
            background: #0b0b0c;
        }

        footer a {
            color: var(--text-secondary);
            text-decoration: none;
        }

        footer a:hover {
            color: var(--accent-amber);
        }
    </style>
</head>
<body>

    <!-- Top Navigation -->
    <header>
        <div class="nav-left">
            <div class="logo-symbol">🛡️</div>
            <div class="logo-text">Kora <span>AI</span></div>
        </div>

        <div class="nav-right">
            <nav class="nav-tabs">
                <a href="#dashboard" class="nav-tab active" id="tab-nav-dashboard" onclick="selectTab('dashboard')">Dashboard</a>
                <a href="#how-it-works" class="nav-tab" id="tab-nav-how" onclick="selectTab('how')">How it works</a>
                <a href="#faq" class="nav-tab" id="tab-nav-faq" onclick="selectTab('faq')">FAQ</a>
            </nav>

            <div class="live-badge" id="live-indicator-badge">
                <span class="live-dot" id="live-indicator-dot"></span>
                <span id="live-indicator-text">LIVE</span>
            </div>
        </div>
    </header>

    <!-- Main Container -->
    <div class="page-content">

        <!-- Top Intro -->
        <div class="view-intro" id="dashboard">
            <h2>Live <span>Workplace Safety</span> Surveillance</h2>
            <p>Real-time PPE compliance verification with local event logging and human review.</p>
        </div>

        <!-- 2-Column Dashboard Layout -->
        <div class="dashboard-grid">

            <!-- Left: Video Stream Card -->
            <div class="card-surface video-card">
                <div class="video-card-header">
                    <div class="source-switch-group">
                        <button class="source-btn active" id="btn-cam" onclick="setSource('webcam')">
                            📷 Live Camera
                        </button>
                        <button class="source-btn" id="btn-demo" onclick="setSource('video')">
                            🎬 Demo Video
                        </button>
                        <button class="source-btn" id="btn-upload" type="button" onclick="toggleUploadPanel()">
                            📁 Upload Media
                        </button>
                        <input type="file" id="media-upload" accept="image/*,video/*" style="display:none" onchange="handleFileUpload(event)">
                    </div>
                    <div style="display: flex; align-items: center; gap: 10px; flex-wrap: wrap;">
                        <button class="pause-btn" id="pause-btn" type="button" onclick="togglePause()">⏸ Pause</button>
                        <div class="source-label" id="source-indicator">Source: Live Camera (0)</div>
                    </div>
                </div>

                <div class="upload-panel open" id="upload-panel">
                    <div class="upload-dropzone" id="upload-dropzone" ondragover="handleDragOver(event, 'upload-dropzone')" ondragleave="handleDragLeave(event, 'upload-dropzone')" ondrop="handleDrop(event, 'upload-dropzone')">
                        <div class="upload-drop-info">
                            <span class="upload-drop-title">⬇ Drag &amp; Drop Image / Video / Web Photo</span>
                            <span class="upload-drop-sub">Works with PC files, Chrome images, Ctrl+V paste &amp; URLs</span>
                        </div>
                        <div class="upload-drop-actions">
                            <input type="text" id="image-url-input" class="upload-url-input" placeholder="Paste image URL (https://...)" onkeydown="if (event.key === 'Enter') submitImageUrl();">
                            <button type="button" class="upload-url-btn" onclick="submitImageUrl()">Detect URL</button>
                            <button type="button" class="upload-browse-btn" onclick="document.getElementById('media-upload').click()">📂 Browse File</button>
                            <button type="button" class="upload-close-btn" onclick="toggleUploadPanel(false)" title="Collapse Upload Dock">▴</button>
                        </div>
                    </div>
                </div>

                <div class="video-viewport" id="drop-area" ondragover="handleDragOver(event, 'drop-area')" ondragleave="handleDragLeave(event, 'drop-area')" ondrop="handleDrop(event, 'drop-area')">
                    <video id="cloud-video" muted playsinline loop style="display:none"></video>
                    <img id="video-stream-img" class="video-stream-img" alt="Real-time AI PPE Detection Stream" draggable="false" onerror="handleStreamError(this)">
                    <div id="upload-status" class="upload-overlay-badge" style="display:none;">Analyzing Media...</div>
                </div>
            </div>

            <!-- Right: KPI Cards, Controls, Violation Feed -->
            <div class="sidebar-col">

                <!-- 4 KPI Cards -->
                <div class="kpi-grid">
                    <div class="kpi-card">
                        <span class="kpi-header">👷 Active Workers</span>
                        <span class="kpi-number" id="kpi-workers">0</span>
                    </div>

                    <div class="kpi-card violations" id="kpi-viol-card">
                        <span class="kpi-header">🚨 Violations</span>
                        <span class="kpi-number" id="kpi-violations">0</span>
                    </div>

                    <div class="kpi-card">
                        <span class="kpi-header">⚡ Inference FPS</span>
                        <span class="kpi-number" id="kpi-fps">0.0</span>
                    </div>

                    <div class="kpi-card">
                        <span class="kpi-header">⏱️ Latency</span>
                        <span class="kpi-number" id="kpi-latency">0ms</span>
                    </div>
                </div>

                <!-- Detection Controls Card (Advanced Collapsed Panel) -->
                <div class="controls-card">
                    <div class="card-title" onclick="toggleAdvanced()" style="cursor: pointer; user-select: none;">
                        <span>Detection Controls</span>
                        <button class="adv-toggle-btn" id="adv-toggle-btn" type="button">
                            <span>Advanced</span>
                            <span id="adv-arrow">▾</span>
                        </button>
                    </div>

                    <div style="display: flex; flex-direction: column; gap: 6px; margin-top: 2px;">
                        <div class="slider-label-row" style="font-size: 12.5px; color: var(--text-secondary);">
                            <span>Jacket / Vest Policy</span>
                        </div>
                        <select id="jacket-mode-select" class="jacket-select" onchange="updateJacketMode(this.value)">
                            <option value="smart" selected>Smart (Reflective &amp; Multi-Color Jackets)</option>
                            <option value="allow_dark">Allow Plain Black / Dark Site Jackets</option>
                            <option value="strict">Strict Neon Safety Vest Only</option>
                        </select>
                    </div>

                    <div id="advanced-panel" style="display: none; flex-direction: column; gap: 14px; margin-top: 8px;">
                        <div class="slider-wrapper">
                            <div class="slider-label-row">
                                <span>Confidence Threshold</span>
                                <span class="slider-value-pill" id="conf-val">35%</span>
                            </div>
                            <input type="range" id="conf-slider" min="15" max="85" value="35" oninput="previewConfidence(this.value)" onchange="updateConfidence(this.value)">
                        </div>

                        <div class="toggle-row">
                            <span>Show Head & Torso Regions</span>
                            <label class="toggle-switch">
                                <input type="checkbox" id="debug-toggle" onchange="updateDebug(this.checked)">
                                <span class="slider-round"></span>
                            </label>
                        </div>
                    </div>
                </div>

                <!-- Live Violation Log -->
                <div class="log-card">
                    <div class="card-title">
                        <span>Live Violation Log</span>
                        <button class="clear-log-btn" type="button" onclick="clearViolationLog()">Clear</button>
                    </div>

                    <div class="current-viol-row" id="current-viol-status">0 Active Violations</div>

                    <div class="log-feed-list" id="event-feed">
                        <div class="compliant-state-card" id="compliant-banner">
                            <div class="compliant-state-icon">✓</div>
                            <div class="compliant-state-title">PPE Compliant</div>
                            <div class="compliant-state-desc">All detected workers are properly equipped with required safety gear.</div>
                        </div>
                    </div>
                </div>

            </div>

        </div>

        <!-- How It Works Section -->
        <section class="section-container" id="how-it-works">
            <div class="section-header">
                <h3>How It <span>Works</span></h3>
                <p>Four-stage pipeline engineered for high-precision inference and temporal stability.</p>
            </div>

            <div class="how-grid">
                <div class="step-card">
                    <span class="step-num">01 / DETECT</span>
                    <h4 class="step-title">Neural Detection</h4>
                    <p class="step-desc">YOLO11 deep learning detects workers and PPE; measured performance depends on the selected model and hardware.</p>
                </div>

                <div class="step-card">
                    <span class="step-num">02 / TRACK</span>
                    <h4 class="step-title">ByteTrack &amp; Position Memory</h4>
                    <p class="step-desc">Tracks worker IDs and extrapolates velocity across skipped or back-facing frames up to 15 frames without ID loss.</p>
                </div>

                <div class="step-card">
                    <span class="step-num">03 / MATCH</span>
                    <h4 class="step-title">Anatomic &amp; Jacket Verification</h4>
                    <p class="step-desc">Hungarian matching assigns helmets/vests 1-to-1 to head/torso regions and verifies reflective safety bands on dark jackets.</p>
                </div>

                <div class="step-card">
                    <span class="step-num">04 / ALERT</span>
                    <h4 class="step-title">Hysteresis Smoothing</h4>
                    <p class="step-desc">A 5-frame temporal state machine filters transient occlusions, triggering alerts only for persistent safety violations.</p>
                </div>
            </div>
        </section>

        <!-- FAQ Section -->
        <section class="section-container" id="faq">
            <div class="section-header">
                <h3>Frequently Asked <span>Questions</span></h3>
                <p>Common questions regarding architecture, false alarm mitigation, and privacy safeguards.</p>
            </div>

            <div class="faq-accordion">
                <div class="faq-item open">
                    <button class="faq-trigger" onclick="toggleFaq(this)">
                        <span>What does it detect?</span>
                        <span class="faq-icon">+</span>
                    </button>
                    <div class="faq-body">
                        The system detects industrial workers (including back-facing and bending poses), safety hard hats, and both standard neon safety vests and dark/multi-color reflective safety jackets. It anatomically verifies PPE is worn on the person rather than carried.
                    </div>
                </div>

                <div class="faq-item">
                    <button class="faq-trigger" onclick="toggleFaq(this)">
                        <span>How are false alarms reduced?</span>
                        <span class="faq-icon">+</span>
                    </button>
                    <div class="faq-body">
                        Instead of raising alerts on a single bad frame, Kora uses a 5-frame hysteresis state machine. A violation is only confirmed if 3 out of 5 consecutive frames show missing PPE, preventing flickering from head turns or passing equipment.
                    </div>
                </div>

                <div class="faq-item">
                    <button class="faq-trigger" onclick="toggleFaq(this)">
                        <span>What are the operational limits?</span>
                        <span class="faq-icon">+</span>
                    </button>
                    <div class="faq-body">
                        Extreme distances (workers under 40 pixels in height), heavy motion blur, or near-total physical occlusion of the torso will temporarily lower detection confidence. Optimum performance is achieved at 640p to 1080p camera placement.
                    </div>
                </div>

                <div class="faq-item">
                    <button class="faq-trigger" onclick="toggleFaq(this)">
                        <span>Is data stored on disk?</span>
                        <span class="faq-icon">+</span>
                    </button>
                    <div class="faq-body">
                        Uploaded media is processed locally. The application streams frames to the browser and may write optional violation logs or snapshots according to the active configuration.
                    </div>
                </div>
            </div>
        </section>

    </div>

    <!-- Minimal Footer -->
    <footer>
        <div>Kora — Minimalist PPE Safety Intelligence</div>
        <div>YOLO11 &bull; ByteTrack &bull; Hungarian Association</div>
    </footer>

    <!-- Client-side Logic -->
    <script>
        const IS_CLOUD = __IS_CLOUD__;

        function escapeHtml(text) {
            return String(text || '').replace(/[&<>"']/g, c => ({
                '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
            })[c]);
        }

        function handleStreamError(img) {
            if (!img || IS_CLOUD) return;
            setTimeout(() => {
                img.src = '/video_feed?t=' + Date.now();
            }, 1500);
        }

        function refreshVideoFeed() {
            if (IS_CLOUD) return;
            const img = document.getElementById('video-stream-img');
            if (img) {
                img.src = '/video_feed?t=' + Date.now();
            }
        }

        function selectTab(name) {
            document.querySelectorAll('.nav-tab').forEach(t => t.classList.remove('active'));
            const el = document.getElementById('tab-nav-' + name);
            if (el) el.classList.add('active');
        }

        function toggleFaq(button) {
            const item = button.parentElement;
            item.classList.toggle('open');
        }

        function getSuggestion(violationText) {
            const v = (violationText || '').toLowerCase();
            const hasHelmet = v.includes('helmet') || v.includes('hardhat');
            const hasVest = v.includes('vest');
            const hasRestricted = v.includes('restricted');

            const actions = [];
            if (hasHelmet && hasVest) {
                actions.push('wear hard hat and safety vest');
            } else if (hasHelmet) {
                actions.push('wear a hard hat');
            } else if (hasVest) {
                actions.push('put on a high-visibility safety vest');
            }
            if (hasRestricted) {
                actions.push('exit the restricted danger zone immediately');
            }
            if (actions.length > 0) {
                const text = actions.join(' and ');
                return text.charAt(0).toUpperCase() + text.slice(1);
            }
            return 'Ensure compliance with mandatory PPE regulations';
        }

        function getMissingPills(violationText) {
            const v = (violationText || '').toLowerCase();
            const pills = [];
            if (v.includes('helmet') || v.includes('hardhat')) {
                pills.push('<span class="pill-missing">No Helmet</span>');
            }
            if (v.includes('vest')) {
                pills.push('<span class="pill-missing">No Vest</span>');
            }
            if (v.includes('restricted')) {
                const match = String(violationText || '').match(/Restricted\s*\([^)]+\)/i);
                const label = match ? match[0] : 'Restricted Zone';
                pills.push(`<span class="pill-missing">${escapeHtml(label)}</span>`);
            }
            if (pills.length === 0) {
                pills.push(`<span class="pill-missing">${escapeHtml(violationText)}</span>`);
            }
            return pills.join(' ');
        }

        function toggleAdvanced() {
            const panel = document.getElementById('advanced-panel');
            const arrow = document.getElementById('adv-arrow');
            if (!panel) return;
            const isHidden = panel.style.display === 'none';
            panel.style.display = isHidden ? 'flex' : 'none';
            if (arrow) arrow.innerText = isHidden ? '▴' : '▾';
        }

        function updateLiveBadge(isRunning, mode) {
            const badge = document.getElementById('live-indicator-badge');
            const text = document.getElementById('live-indicator-text');
            if (!badge || !text) return;
            if (mode === 'image') {
                badge.classList.add('paused');
                text.innerText = 'IMAGE';
            } else if (isRunning) {
                badge.classList.remove('paused');
                text.innerText = 'LIVE';
            } else {
                badge.classList.add('paused');
                text.innerText = 'PAUSED';
            }
        }

        async function fetchStats() {
            try {
                const res = await fetch('/api/stats');
                if (!res.ok) {
                    updateLiveBadge(false, 'video');
                    return;
                }
                const data = await res.json();

                document.getElementById('kpi-workers').innerText = data.workers;

                const violEl = document.getElementById('kpi-violations');
                const violCard = document.getElementById('kpi-viol-card');
                violEl.innerText = data.violations;

                if (data.violations > 0) {
                    violCard.classList.add('danger');
                } else {
                    violCard.classList.remove('danger');
                }

                // Update "N Active Violation(s)" grammar & indicator
                const currentStatusEl = document.getElementById('current-viol-status');
                if (currentStatusEl) {
                    const count = Number(data.violations || 0);
                    currentStatusEl.innerText = count === 1 ? '1 Active Violation' : count + ' Active Violations';
                    if (count > 0) {
                        currentStatusEl.classList.add('danger');
                    } else {
                        currentStatusEl.classList.remove('danger');
                    }
                }

                document.getElementById('kpi-fps').innerText = Number(data.fps || 0).toFixed(1);
                document.getElementById('kpi-latency').innerText = Number(data.latency_ms || 0).toFixed(1) + 'ms';
                document.getElementById('source-indicator').innerText = 'Source: ' + (data.source || '');

                // Sync source selector buttons cleanly (handles webcam->demo fallback on boot)
                const btnCam = document.getElementById('btn-cam');
                const btnDemo = document.getElementById('btn-demo');
                const btnUpload = document.getElementById('btn-upload');
                if (data.mode === 'image' || (data.source && !data.is_webcam && data.source !== 'sample.mp4')) {
                    if (btnCam) btnCam.classList.remove('active');
                    if (btnDemo) btnDemo.classList.remove('active');
                    if (btnUpload) btnUpload.classList.add('active');
                } else {
                    if (btnCam) btnCam.classList.toggle('active', Boolean(data.is_webcam));
                    if (btnDemo) btnDemo.classList.toggle('active', !Boolean(data.is_webcam));
                    if (btnUpload) {
                        btnUpload.classList.remove('active');
                        btnUpload.innerHTML = '📁 Upload Media';
                    }
                }

                // Sync Jacket Mode, Confidence, and Debug controls if updated externally or on reload
                const jSelect = document.getElementById('jacket-mode-select');
                if (jSelect && data.jacket_mode && jSelect.value !== data.jacket_mode) {
                    jSelect.value = data.jacket_mode;
                }
                const confSlider = document.getElementById('conf-slider');
                const confVal = document.getElementById('conf-val');
                if (confSlider && confVal && typeof data.confidence === 'number' && document.activeElement !== confSlider) {
                    const pct = Math.round(data.confidence * 100);
                    if (Number(confSlider.value) !== pct) {
                        confSlider.value = pct;
                        confVal.innerText = pct + '%';
                    }
                }
                const dbgToggle = document.getElementById('debug-toggle');
                if (dbgToggle && typeof data.show_debug === 'boolean' && dbgToggle.checked !== data.show_debug) {
                    dbgToggle.checked = data.show_debug;
                }

                // Sync Pause button & LIVE badge
                const isPaused = Boolean(data.paused);
                const pauseBtn = document.getElementById('pause-btn');
                if (pauseBtn) {
                    pauseBtn.classList.toggle('is-paused', isPaused);
                    pauseBtn.innerText = isPaused ? '▶ Resume' : '⏸ Pause';
                    pauseBtn.disabled = data.mode === 'image';
                }
                updateLiveBadge(!isPaused, data.mode);
            } catch (err) {
                updateLiveBadge(false, 'video');
            }
        }

        let uiEvents = [];
        let cloudMode = 'video';
        let cloudPaused = false;
        let cloudLoopGen = 0;
        let cloudActiveLoopGen = 0;
        let cloudMediaStream = null;
        let cloudObjectUrl = null;
        let cloudStaticBlob = null;
        let cloudStaticName = '';
        let cloudStaticUrl = '';
        let cloudIncidents = [];
        let cloudIncidentSeq = 0;
        let cloudSnoozed = {};
        let cloudCanvas = null;

        function boxIou(a, b) {
            const ix1 = Math.max(a[0], b[0]);
            const iy1 = Math.max(a[1], b[1]);
            const ix2 = Math.min(a[2], b[2]);
            const iy2 = Math.min(a[3], b[3]);
            const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
            if (inter <= 0) return 0;
            const areaA = Math.max(1, (a[2] - a[0]) * (a[3] - a[1]));
            const areaB = Math.max(1, (b[2] - b[0]) * (b[3] - b[1]));
            return inter / Math.max(1, areaA + areaB - inter);
        }

        function cloudGetOptions() {
            const slider = document.getElementById('conf-slider');
            const dbg = document.getElementById('debug-toggle');
            const jSel = document.getElementById('jacket-mode-select');
            return {
                confidence: slider ? Number(slider.value) / 100.0 : 0.35,
                show_debug: dbg ? Boolean(dbg.checked) : false,
                jacket_mode: jSel ? jSel.value : 'smart',
            };
        }

        function cloudSyncIncidents(records, isStatic) {
            const nowMs = Date.now();
            const nowStr = new Date().toTimeString().slice(0, 8);
            if (isStatic) {
                cloudIncidents = [];
                cloudIncidentSeq = 0;
                for (let idx = 0; idx < (records || []).length; idx++) {
                    const r = records[idx];
                    if (!r.violation) continue;
                    cloudIncidentSeq += 1;
                    const wid = r.track_id != null ? r.track_id : (idx + 1);
                    cloudIncidents.push({
                        id: cloudIncidentSeq,
                        track_id: wid,
                        worker: 'Worker ' + wid,
                        violation: r.tag || 'PPE Violation',
                        status: 'active',
                        first_seen: nowStr,
                        time: nowStr,
                        duration_s: 0,
                        box: r.box,
                        started_ms: nowMs,
                        last_seen_ms: nowMs,
                    });
                }
            } else {
                const matched = new Set();
                for (let idx = 0; idx < (records || []).length; idx++) {
                    const r = records[idx];
                    const tid = r.track_id;
                    const box = r.box;
                    if (r.violation) {
                        if (tid != null && (cloudSnoozed[tid] || 0) > nowMs) continue;
                        let inc = cloudIncidents.find(i => !matched.has(i.id) && (
                            (tid != null && i.track_id === tid && (i.status === 'active' || (nowMs - i.last_seen_ms) <= 2500)) ||
                            (i.box && boxIou(box, i.box) >= 0.25)
                        ));
                        if (inc) {
                            matched.add(inc.id);
                            if (tid != null) inc.track_id = tid;
                            inc.violation = r.tag || 'PPE Violation';
                            inc.time = nowStr;
                            inc.last_seen_ms = nowMs;
                            inc.box = box;
                            inc.status = 'active';
                            inc.duration_s = Math.max(0, Math.floor((nowMs - inc.started_ms) / 1000));
                        } else {
                            cloudIncidentSeq += 1;
                            const wid = tid != null ? tid : (idx + 1);
                            const nextInc = {
                                id: cloudIncidentSeq,
                                track_id: tid,
                                worker: 'Worker ' + wid,
                                violation: r.tag || 'PPE Violation',
                                status: 'active',
                                first_seen: nowStr,
                                time: nowStr,
                                duration_s: 0,
                                box: box,
                                started_ms: nowMs,
                                last_seen_ms: nowMs,
                            };
                            cloudIncidents.push(nextInc);
                            matched.add(nextInc.id);
                        }
                    } else {
                        if (tid != null) delete cloudSnoozed[tid];
                        for (const inc of cloudIncidents) {
                            if (inc.status === 'active' && !matched.has(inc.id)) {
                                if ((tid != null && inc.track_id === tid) || (inc.box && boxIou(box, inc.box) >= 0.28)) {
                                    inc.status = 'resolved';
                                    inc.time = nowStr;
                                    inc.duration_s = Math.max(0, Math.floor((nowMs - inc.started_ms) / 1000));
                                    matched.add(inc.id);
                                    break;
                                }
                            }
                        }
                    }
                }
                for (const inc of cloudIncidents) {
                    if (inc.status === 'active' && !matched.has(inc.id) && (nowMs - inc.last_seen_ms) > 3500) {
                        inc.status = 'resolved';
                        inc.time = nowStr;
                        inc.duration_s = Math.max(0, Math.floor((inc.last_seen_ms - inc.started_ms) / 1000));
                    }
                }
            }
            const active = cloudIncidents.filter(i => i.status === 'active').sort((a, b) => b.last_seen_ms - a.last_seen_ms);
            const resolved = cloudIncidents.filter(i => i.status !== 'active').sort((a, b) => b.last_seen_ms - a.last_seen_ms);
            cloudIncidents = active.concat(resolved).slice(0, 10);
            uiEvents = cloudIncidents;
            renderEvents();
        }

        function cloudApplyInferenceResult(data, sourceName, fpsVal, isStatic) {
            const img = document.getElementById('video-stream-img');
            if (img && data.image_data_url) {
                img.src = data.image_data_url;
            }
            document.getElementById('kpi-workers').innerText = data.workers || 0;
            const violCount = Number(data.violations || 0);
            document.getElementById('kpi-violations').innerText = violCount;
            document.getElementById('kpi-viol-card').classList.toggle('danger', violCount > 0);
            const statusEl = document.getElementById('current-viol-status');
            if (statusEl) {
                statusEl.innerText = violCount === 1 ? '1 Active Violation' : violCount + ' Active Violations';
                statusEl.classList.toggle('danger', violCount > 0);
            }
            document.getElementById('kpi-fps').innerText = Number(fpsVal || 0).toFixed(1);
            document.getElementById('kpi-latency').innerText = Number(data.latency_ms || 0).toFixed(1) + 'ms';
            if (sourceName) {
                document.getElementById('source-indicator').innerText = 'Source: ' + sourceName;
            }
            cloudSyncIncidents(data.records || [], isStatic);
        }

        function cloudStopMedia() {
            cloudLoopGen += 1;
            cloudActiveLoopGen = 0;
            const v = document.getElementById('cloud-video');
            if (v) {
                v.pause();
                v.srcObject = null;
                v.removeAttribute('src');
                v.load();
            }
            if (cloudMediaStream) {
                cloudMediaStream.getTracks().forEach(t => t.stop());
                cloudMediaStream = null;
            }
            if (cloudObjectUrl) {
                URL.revokeObjectURL(cloudObjectUrl);
                cloudObjectUrl = null;
            }
        }

        function cloudSetActiveButtons(activeType, uploadLabel) {
            const btnCam = document.getElementById('btn-cam');
            const btnDemo = document.getElementById('btn-demo');
            const btnUpload = document.getElementById('btn-upload');
            if (btnCam) btnCam.classList.toggle('active', activeType === 'webcam');
            if (btnDemo) btnDemo.classList.toggle('active', activeType === 'video');
            if (btnUpload) {
                btnUpload.classList.toggle('active', activeType === 'upload');
                btnUpload.innerText = activeType === 'upload' && uploadLabel
                    ? ('📁 ' + (uploadLabel.length > 16 ? uploadLabel.substring(0, 14) + '...' : uploadLabel))
                    : '📁 Upload Media';
            }
            const pauseBtn = document.getElementById('pause-btn');
            if (pauseBtn) {
                pauseBtn.disabled = cloudMode === 'image';
                pauseBtn.classList.toggle('is-paused', cloudPaused);
                pauseBtn.innerText = cloudPaused ? '▶ Resume' : '⏸ Pause';
            }
            updateLiveBadge(!cloudPaused, cloudMode);
        }

        async function runCloudFrameLoop(expectedGen, sourceLabel) {
            if (cloudActiveLoopGen === expectedGen) return;
            cloudActiveLoopGen = expectedGen;
            const video = document.getElementById('cloud-video');
            if (!cloudCanvas) cloudCanvas = document.createElement('canvas');
            const ctx = cloudCanvas.getContext('2d');
            let lastFrameTs = performance.now();

            try {
                while (IS_CLOUD && expectedGen === cloudLoopGen && cloudMode === 'video' && !cloudPaused && !document.hidden) {
                    if (!video || video.readyState < 2 || !video.videoWidth || !video.videoHeight) {
                        await new Promise(r => setTimeout(r, 80));
                        continue;
                    }
                    const maxW = 640;
                    const scale = Math.min(1, maxW / video.videoWidth);
                    cloudCanvas.width = Math.max(1, Math.round(video.videoWidth * scale));
                    cloudCanvas.height = Math.max(1, Math.round(video.videoHeight * scale));
                    ctx.drawImage(video, 0, 0, cloudCanvas.width, cloudCanvas.height);

                    const blob = await new Promise(resolve => cloudCanvas.toBlob(resolve, 'image/jpeg', 0.72));
                    if (!blob || expectedGen !== cloudLoopGen) break;

                    const opts = cloudGetOptions();
                    const fd = new FormData();
                    fd.append('file', blob, 'frame.jpg');
                    fd.append('confidence', String(opts.confidence));
                    fd.append('show_debug', opts.show_debug ? '1' : '0');
                    fd.append('jacket_mode', opts.jacket_mode);

                    const res = await fetch('/api/detect_frame', { method: 'POST', body: fd });
                    if (expectedGen !== cloudLoopGen || cloudMode !== 'video') break;
                    if (res.ok) {
                        const data = await res.json();
                        if (data.status === 'ok' && expectedGen === cloudLoopGen) {
                            const nowTs = performance.now();
                            const fps = 1000.0 / Math.max(1, nowTs - lastFrameTs);
                            lastFrameTs = nowTs;
                            cloudApplyInferenceResult(data, sourceLabel, fps, false);
                        }
                    }
                    await new Promise(r => setTimeout(r, 40));
                }
            } catch (err) {
                // Transient network errors pause loop until next source action
            } finally {
                if (cloudActiveLoopGen === expectedGen) {
                    cloudActiveLoopGen = 0;
                }
            }
        }

        async function resizeImageIfNeeded(file) {
            if (file.size <= 3600000) return file;
            return await new Promise((resolve) => {
                const url = URL.createObjectURL(file);
                const img = new Image();
                img.onload = () => {
                    URL.revokeObjectURL(url);
                    const maxSide = 1280;
                    const scale = Math.min(1, maxSide / Math.max(img.width, img.height));
                    const c = document.createElement('canvas');
                    c.width = Math.max(1, Math.round(img.width * scale));
                    c.height = Math.max(1, Math.round(img.height * scale));
                    c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
                    c.toBlob((blob) => resolve(blob || file), 'image/jpeg', 0.88);
                };
                img.onerror = () => {
                    URL.revokeObjectURL(url);
                    resolve(file);
                };
                img.src = url;
            });
        }

        async function cloudDetectStaticBlob(blob, fileName) {
            const opts = cloudGetOptions();
            const fd = new FormData();
            fd.append('file', blob, fileName);
            fd.append('confidence', String(opts.confidence));
            fd.append('show_debug', opts.show_debug ? '1' : '0');
            fd.append('jacket_mode', opts.jacket_mode);
            const res = await fetch('/api/detect_image', { method: 'POST', body: fd });
            const result = await res.json();
            if (!res.ok || result.status !== 'ok') {
                throw new Error(result.message || 'Detection failed');
            }
            const fps = result.latency_ms > 0 ? (1000.0 / result.latency_ms) : 0.0;
            cloudApplyInferenceResult(result, result.source || fileName, fps, true);
        }

        async function cloudReprocessStatic() {
            if (!IS_CLOUD || cloudMode !== 'image') return;
            try {
                if (cloudStaticBlob) {
                    await cloudDetectStaticBlob(cloudStaticBlob, cloudStaticName || 'uploaded_image.jpg');
                } else if (cloudStaticUrl) {
                    await uploadImageUrl(cloudStaticUrl);
                }
            } catch (err) {}
        }

        async function clearViolationLog() {
            uiEvents = [];
            if (IS_CLOUD) {
                const nowMs = Date.now();
                for (const inc of cloudIncidents) {
                    if (inc.status === 'active' && inc.track_id != null) {
                        cloudSnoozed[inc.track_id] = nowMs + 45000;
                    }
                }
                cloudIncidents = [];
                renderEvents();
                return;
            }
            renderEvents();
            try {
                await fetch('/api/clear_events', { method: 'POST' });
            } catch (err) {}
        }

        async function togglePause() {
            if (IS_CLOUD) {
                if (cloudMode === 'image') return;
                cloudPaused = !cloudPaused;
                const video = document.getElementById('cloud-video');
                if (video) {
                    if (cloudPaused) video.pause();
                    else video.play().catch(() => {});
                }
                const pauseBtn = document.getElementById('pause-btn');
                if (pauseBtn) {
                    pauseBtn.classList.toggle('is-paused', cloudPaused);
                    pauseBtn.innerText = cloudPaused ? '▶ Resume' : '⏸ Pause';
                }
                updateLiveBadge(!cloudPaused, cloudMode);
                if (!cloudPaused) {
                    runCloudFrameLoop(cloudLoopGen, document.getElementById('source-indicator').innerText.replace(/^Source:\s*/, ''));
                }
                return;
            }
            const res = await fetch('/api/toggle_pause', { method: 'POST' });
            if (res.ok) {
                await fetchStats();
            }
        }

        function toggleUploadPanel(forceState) {
            const panel = document.getElementById('upload-panel');
            if (!panel) return;
            const nextState = typeof forceState === 'boolean' ? forceState : !panel.classList.contains('open');
            panel.classList.toggle('open', nextState);
        }

        async function setSource(type) {
            const isWebcam = type === 'webcam';
            uiEvents = [];
            if (IS_CLOUD) {
                cloudStopMedia();
                cloudIncidents = [];
                cloudSnoozed = {};
                cloudStaticBlob = null;
                cloudStaticUrl = '';
                cloudMode = 'video';
                cloudPaused = false;
                renderEvents();

                const video = document.getElementById('cloud-video');
                if (isWebcam) {
                    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
                        alert('Browser webcam requires HTTPS or localhost.');
                        return setSource('video');
                    }
                    try {
                        cloudMediaStream = await navigator.mediaDevices.getUserMedia({
                            video: { facingMode: 'environment', width: { ideal: 640 }, height: { ideal: 480 } },
                            audio: false
                        });
                        video.srcObject = cloudMediaStream;
                        await video.play();
                        cloudSetActiveButtons('webcam');
                        document.getElementById('source-indicator').innerText = 'Source: Browser Camera';
                        runCloudFrameLoop(cloudLoopGen, 'Browser Camera');
                    } catch (err) {
                        alert('Could not access browser camera: ' + err.message + '. Switching to Demo Video.');
                        return setSource('video');
                    }
                } else {
                    video.src = '/sample.mp4';
                    video.loop = true;
                    await video.play().catch(() => {});
                    cloudSetActiveButtons('video');
                    document.getElementById('source-indicator').innerText = 'Source: sample.mp4';
                    runCloudFrameLoop(cloudLoopGen, 'sample.mp4');
                }
                return;
            }

            renderEvents();
            document.getElementById('btn-cam').classList.toggle('active', isWebcam);
            document.getElementById('btn-demo').classList.toggle('active', !isWebcam);
            const btnUpload = document.getElementById('btn-upload');
            if (btnUpload) {
                btnUpload.classList.remove('active');
                btnUpload.innerText = '📁 Upload Media';
            }

            await fetch('/api/set_source', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ is_webcam: isWebcam, video: 'sample.mp4' })
            });
            refreshVideoFeed();
            fetchStats();
            fetchEvents();
        }

        async function applyUploadSuccess(result, fallbackName) {
            const displayName = result.source || fallbackName || 'Uploaded Media';
            uiEvents = [];
            document.getElementById('btn-cam').classList.remove('active');
            document.getElementById('btn-demo').classList.remove('active');
            const btnUpload = document.getElementById('btn-upload');
            if (btnUpload) {
                btnUpload.classList.add('active');
                btnUpload.innerText = '📁 ' + (displayName.length > 16 ? displayName.substring(0, 14) + '...' : displayName);
            }
            document.getElementById('source-indicator').innerText = 'Source: ' + displayName;
            renderEvents();
            refreshVideoFeed();
            await fetchStats();
            await fetchEvents();
        }

        async function handleFileUpload(event) {
            const file = event.target.files[0];
            event.target.value = '';
            if (!file) return;
            await uploadFile(file);
        }

        async function uploadFile(file) {
            const fileName = file.name && file.name.trim() ? file.name : 'pasted_image.png';
            const statusEl = document.getElementById('upload-status');

            if (IS_CLOUD) {
                const ext = fileName.includes('.') ? fileName.split('.').pop().toLowerCase() : '';
                const isVideo = (file.type && file.type.startsWith('video/')) || ['mp4', 'avi', 'mov', 'mkv', 'webm', 'm4v'].includes(ext);
                if (isVideo) {
                    cloudStopMedia();
                    cloudIncidents = [];
                    cloudSnoozed = {};
                    cloudStaticBlob = null;
                    cloudStaticUrl = '';
                    cloudMode = 'video';
                    cloudPaused = false;
                    cloudObjectUrl = URL.createObjectURL(file);
                    const video = document.getElementById('cloud-video');
                    video.src = cloudObjectUrl;
                    video.loop = true;
                    try {
                        await video.play();
                    } catch (err) {
                        cloudStopMedia();
                        alert('Browser cannot play this video codec. Please use MP4 (H.264) or WebM.');
                        return;
                    }
                    cloudSetActiveButtons('upload', fileName);
                    document.getElementById('source-indicator').innerText = 'Source: ' + fileName;
                    runCloudFrameLoop(cloudLoopGen, fileName);
                    return;
                }

                if (statusEl) {
                    statusEl.innerText = 'Analyzing ' + fileName + '...';
                    statusEl.style.display = 'flex';
                }
                try {
                    cloudStopMedia();
                    cloudMode = 'image';
                    cloudPaused = false;
                    const prepared = await resizeImageIfNeeded(file);
                    cloudStaticBlob = prepared;
                    cloudStaticName = fileName;
                    cloudStaticUrl = '';
                    cloudSetActiveButtons('upload', fileName);
                    await cloudDetectStaticBlob(prepared, fileName);
                } catch (err) {
                    alert('Upload Error: ' + err.message);
                } finally {
                    if (statusEl) setTimeout(() => { statusEl.style.display = 'none'; }, 1200);
                }
                return;
            }

            const formData = new FormData();
            formData.append('file', file, fileName);

            if (statusEl) {
                statusEl.innerText = 'Analyzing ' + fileName + '...';
                statusEl.style.display = 'flex';
            }

            try {
                const res = await fetch('/api/upload', {
                    method: 'POST',
                    body: formData
                });
                const result = await res.json();
                if (result.status === 'ok') {
                    await applyUploadSuccess(result, fileName);
                } else {
                    alert('Upload Error: ' + (result.message || 'Detection failed'));
                }
            } catch (err) {
                alert('Upload Error: ' + err.message);
            } finally {
                if (statusEl) {
                    setTimeout(() => { statusEl.style.display = 'none'; }, 1200);
                }
            }
        }

        async function submitImageUrl() {
            const input = document.getElementById('image-url-input');
            if (!input) return;
            const url = input.value.trim();
            if (!url) return;
            await uploadImageUrl(url);
        }

        async function uploadImageUrl(url) {
            const statusEl = document.getElementById('upload-status');
            if (statusEl) {
                statusEl.innerText = 'Fetching & analyzing internet image...';
                statusEl.style.display = 'flex';
            }

            try {
                if (IS_CLOUD) {
                    cloudStopMedia();
                    cloudMode = 'image';
                    cloudPaused = false;
                    cloudStaticBlob = null;
                    cloudStaticUrl = url;
                    const opts = cloudGetOptions();
                    const res = await fetch('/api/detect_url', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ url: url, ...opts })
                    });
                    const result = await res.json();
                    if (res.ok && result.status === 'ok') {
                        const input = document.getElementById('image-url-input');
                        if (input) input.value = '';
                        const srcName = result.source || 'internet_image';
                        cloudSetActiveButtons('upload', srcName);
                        const fps = result.latency_ms > 0 ? (1000.0 / result.latency_ms) : 0.0;
                        cloudApplyInferenceResult(result, srcName, fps, true);
                    } else {
                        alert('URL Detection Error: ' + (result.message || 'Could not detect image'));
                    }
                    return;
                }

                const res = await fetch('/api/upload_url', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ url: url })
                });
                const result = await res.json();
                if (result.status === 'ok') {
                    const input = document.getElementById('image-url-input');
                    if (input) input.value = '';
                    await applyUploadSuccess(result, 'internet_image');
                } else {
                    alert('URL Detection Error: ' + (result.message || 'Could not detect image'));
                }
            } catch (err) {
                alert('URL Detection Error: ' + err.message);
            } finally {
                if (statusEl) {
                    setTimeout(() => { statusEl.style.display = 'none'; }, 1200);
                }
            }
        }

        function extractUrlFromDataTransfer(dt) {
            if (!dt) return '';
            const uriList = dt.getData('text/uri-list') || '';
            for (const line of uriList.split(/\r?\n/)) {
                const trimmed = line.trim();
                if (trimmed && !trimmed.startsWith('#')) {
                    return trimmed;
                }
            }
            const html = dt.getData('text/html') || '';
            if (html) {
                const doc = new DOMParser().parseFromString(html, 'text/html');
                const img = doc.querySelector('img');
                if (img) {
                    const src = (img.getAttribute('src') || img.getAttribute('data-src') || '').trim();
                    if (src) return src;
                }
                const link = doc.querySelector('a');
                if (link && link.getAttribute('href')) {
                    return link.getAttribute('href').trim();
                }
            }
            const text = (dt.getData('text/plain') || '').trim();
            if (/^(https?:\/\/|data:image\/)/i.test(text)) {
                return text;
            }
            return '';
        }

        async function handleDataTransfer(dt) {
            if (!dt) return;
            if (dt.files && dt.files.length > 0) {
                await uploadFile(dt.files[0]);
                return;
            }
            if (dt.items) {
                for (const item of dt.items) {
                    if (item.kind === 'file') {
                        const blob = item.getAsFile();
                        if (blob) {
                            await uploadFile(blob);
                            return;
                        }
                    }
                }
            }
            const url = extractUrlFromDataTransfer(dt);
            if (url) {
                await uploadImageUrl(url);
            }
        }

        function handleDragOver(e, targetId) {
            e.preventDefault();
            const el = document.getElementById(targetId || 'drop-area');
            if (el) el.classList.add('drag-over');
        }

        function handleDragLeave(e, targetId) {
            e.preventDefault();
            if (e.relatedTarget && e.currentTarget && e.currentTarget.contains(e.relatedTarget)) {
                return;
            }
            const el = document.getElementById(targetId || 'drop-area');
            if (el) el.classList.remove('drag-over');
        }

        function handleDrop(e, targetId) {
            e.preventDefault();
            const el = document.getElementById(targetId || 'drop-area');
            if (el) el.classList.remove('drag-over');
            handleDataTransfer(e.dataTransfer);
        }

        document.addEventListener('paste', async (e) => {
            const dt = e.clipboardData;
            if (!dt) return;
            const hasImageItem = Array.from(dt.items || []).some((it) => it.kind === 'file' && it.type.startsWith('image/'));
            if (hasImageItem) {
                e.preventDefault();
                await handleDataTransfer(dt);
                return;
            }
            if (document.activeElement && document.activeElement.id === 'image-url-input') {
                return;
            }
            const text = (dt.getData('text/plain') || '').trim();
            if (/^(https?:\/\/|data:image\/)/i.test(text)) {
                e.preventDefault();
                await uploadImageUrl(text);
            }
        });

        let confDebounceTimer = null;

        function previewConfidence(val) {
            document.getElementById('conf-val').innerText = val + '%';
            clearTimeout(confDebounceTimer);
            confDebounceTimer = setTimeout(() => updateConfidence(val), 180);
        }

        async function updateConfidence(val) {
            clearTimeout(confDebounceTimer);
            document.getElementById('conf-val').innerText = val + '%';
            if (IS_CLOUD) {
                await cloudReprocessStatic();
                return;
            }
            await fetch('/api/set_conf', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ confidence: val / 100.0 })
            });
            await fetchStats();
            await fetchEvents();
        }

        async function updateDebug(val) {
            if (IS_CLOUD) {
                await cloudReprocessStatic();
                return;
            }
            await fetch('/api/set_debug', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ show_debug: val })
            });
            await fetchStats();
        }

        async function updateJacketMode(val) {
            if (IS_CLOUD) {
                await cloudReprocessStatic();
                return;
            }
            await fetch('/api/set_jacket_mode', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ jacket_mode: val })
            });
            await fetchStats();
            await fetchEvents();
        }

        if (IS_CLOUD) {
            document.addEventListener('visibilitychange', () => {
                if (!document.hidden && cloudMode === 'video' && !cloudPaused) {
                    const label = document.getElementById('source-indicator').innerText.replace(/^Source:\s*/, '');
                    runCloudFrameLoop(cloudLoopGen, label);
                }
            });
            setSource('video');
        } else {
            refreshVideoFeed();
            // Poll stats every 500ms and events every 1.5s
            setInterval(fetchStats, 500);
            setInterval(fetchEvents, 1500);
            fetchStats();
            fetchEvents();
        }
    </script>
</body>
</html>
"""

# ==================== FLASK ROUTES ====================
def _parse_infer_options(payload=None):
    data = payload or {}
    conf = data.get("confidence")
    dbg = data.get("show_debug")
    jacket = data.get("jacket_mode")
    if isinstance(dbg, str):
        dbg = dbg.strip().lower() in {"1", "true", "yes", "on"}
    elif dbg is not None:
        dbg = bool(dbg)
    conf_val = None
    if conf not in (None, ""):
        try:
            parsed_conf = float(conf)
            if np.isfinite(parsed_conf):
                conf_val = parsed_conf
        except (TypeError, ValueError):
            conf_val = None
    jacket_val = str(jacket) if jacket else None
    return conf_val, dbg, jacket_val


@app.errorhandler(413)
def handle_large_upload(_err):
    limit_label = "4.5 MB" if IS_CLOUD else "250 MB"
    return jsonify({"status": "error", "message": f"Uploaded payload exceeds {limit_label} limit."}), 413


@app.route("/healthz")
def healthz():
    return jsonify({"status": "ok", "mode": "cloud" if IS_CLOUD else "local"})


@app.route("/sample.mp4")
def serve_sample_video():
    return send_from_directory(str(ROOT), "sample.mp4", conditional=True)


@app.route("/")
def index():
    html = HTML_PAGE.replace("__IS_CLOUD__", "true" if IS_CLOUD else "false")
    return Response(html, mimetype="text/html")


@app.route("/api/detect_frame", methods=["POST"])
def api_detect_frame():
    img_bytes = None
    opts_src = {}
    if "file" in request.files:
        img_bytes = request.files["file"].read()
        opts_src = request.form
    else:
        data = request.get_json(silent=True) or {}
        opts_src = data
        b64_payload = str(data.get("image_b64", "")).strip()
        if b64_payload:
            if "," in b64_payload:
                b64_payload = b64_payload.split(",", 1)[1]
            try:
                img_bytes = base64.b64decode(b64_payload)
            except Exception:
                return jsonify({"status": "error", "message": "Invalid base64 frame data"}), 400

    frame = _decode_image_bytes(img_bytes) if img_bytes else None
    if frame is None:
        return jsonify({"status": "error", "message": "Failed to decode frame"}), 400

    conf_val, dbg_val, jacket_val = _parse_infer_options(opts_src)
    result = manager.infer_stateless_frame(
        frame, confidence=conf_val, show_debug=dbg_val, jacket_mode=jacket_val, jpeg_quality=78
    )
    return jsonify(result)


@app.route("/api/detect_image", methods=["POST"])
def api_detect_image():
    if "file" not in request.files:
        return jsonify({"status": "error", "message": "No image file uploaded"}), 400
    file = request.files["file"]
    filename = (file.filename or "uploaded_image.jpg")[:64]
    frame = _decode_image_bytes(file.read())
    if frame is None:
        return jsonify({"status": "error", "message": "Failed to decode image (unsupported format or corrupted file)"}), 400

    conf_val, dbg_val, jacket_val = _parse_infer_options(request.form)
    result = manager.infer_stateless_frame(
        frame, confidence=conf_val, show_debug=dbg_val, jacket_mode=jacket_val, jpeg_quality=88
    )
    result["type"] = "image"
    result["source"] = filename
    return jsonify(result)


@app.route("/api/detect_url", methods=["POST"])
def api_detect_url():
    data = request.get_json(silent=True) or {}
    raw_url = str(data.get("url", "")).strip()
    try:
        img_bytes, filename = _fetch_url_image(raw_url)
    except ValueError as e:
        return jsonify({"status": "error", "message": str(e)}), 400

    frame = _decode_image_bytes(img_bytes)
    if frame is None:
        return jsonify({"status": "error", "message": "Failed to decode downloaded image"}), 400

    conf_val, dbg_val, jacket_val = _parse_infer_options(data)
    result = manager.infer_stateless_frame(
        frame, confidence=conf_val, show_debug=dbg_val, jacket_mode=jacket_val, jpeg_quality=88
    )
    result["type"] = "image"
    result["source"] = filename
    return jsonify(result)

@app.route("/video_feed")
def video_feed():
    return Response(manager.generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/api/stats")
def api_stats():
    with manager.lock:
        return jsonify(dict(manager.latest_stats))

@app.route("/api/events")
def api_events():
    with manager.lock:
        return jsonify(list(manager.recent_events))


@app.route("/api/clear_events", methods=["POST"])
def api_clear_events():
    manager.clear_events()
    return jsonify({"status": "ok"})

@app.route("/api/set_source", methods=["POST"])
def api_set_source():
    data = request.get_json() or {}
    manager.switch_source(is_webcam=bool(data.get("is_webcam", False)), video_name=data.get("video", "sample.mp4"))
    return jsonify({"status": "ok"})

@app.route("/api/upload", methods=["POST"])
def api_upload():
    if "file" not in request.files:
        return jsonify({"status": "error", "message": "No file uploaded"}), 400
    file = request.files["file"]
    if not file:
        return jsonify({"status": "error", "message": "Empty upload"}), 400

    filename = file.filename or "uploaded_image.png"
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    mimetype = (file.mimetype or "").lower()
    image_exts = {"jpg", "jpeg", "png", "bmp", "webp", "jfif", "gif", "tif", "tiff"}
    video_exts = {"mp4", "avi", "mov", "mkv", "webm", "m4v"}

    file_bytes = file.read()
    if ext in video_exts or mimetype.startswith("video/"):
        ok, msg = manager.process_uploaded_video(file_bytes, filename=filename)
        if not ok:
            return jsonify({"status": "error", "message": msg}), 400
        return jsonify({"status": "ok", "type": "video", "source": filename})
    elif ext in image_exts or mimetype.startswith("image/") or _decode_image_bytes(file_bytes) is not None:
        ok, msg = manager.process_image(file_bytes, filename=filename)
        if not ok:
            return jsonify({"status": "error", "message": msg}), 400
        return jsonify({"status": "ok", "type": "image", "source": filename})
    else:
        return jsonify({"status": "error", "message": f"Unsupported format (.{ext}). Please upload an image or video."}), 400


@app.route("/api/upload_url", methods=["POST"])
def api_upload_url():
    data = request.get_json(silent=True) or {}
    raw_url = str(data.get("url", "")).strip()
    try:
        img_bytes, filename = _fetch_url_image(raw_url)
    except ValueError as e:
        return jsonify({"status": "error", "message": str(e)}), 400

    ok, msg = manager.process_image(img_bytes, filename=filename)
    if not ok:
        return jsonify({"status": "error", "message": msg}), 400
    return jsonify({"status": "ok", "type": "image", "source": filename})

@app.route("/api/set_conf", methods=["POST"])
def api_set_conf():
    data = request.get_json() or {}
    manager.set_confidence(float(data.get("confidence", 0.35)))
    return jsonify({"status": "ok"})

@app.route("/api/set_debug", methods=["POST"])
def api_set_debug():
    data = request.get_json() or {}
    manager.set_debug(bool(data.get("show_debug", False)))
    return jsonify({"status": "ok"})

@app.route("/api/set_jacket_mode", methods=["POST"])
def api_set_jacket_mode():
    data = request.get_json() or {}
    mode = manager.set_jacket_mode(str(data.get("jacket_mode", "smart")))
    return jsonify({"status": "ok", "jacket_mode": mode})

@app.route("/api/toggle_pause", methods=["POST"])
def api_toggle_pause():
    data = request.get_json(silent=True) or {}
    paused_arg = data.get("paused") if "paused" in data else None
    paused_state = manager.toggle_pause(paused_arg)
    return jsonify({"status": "ok", "paused": paused_state})


def open_browser(port=5000):
    time.sleep(1.2)
    webbrowser.open(f"http://127.0.0.1:{port}")


if __name__ == "__main__":
    lan_mode = "--lan" in sys.argv or IS_CLOUD
    bind_host = "0.0.0.0" if lan_mode else "127.0.0.1"
    env_port = os.environ.get("PORT", "")
    server_port = int(env_port) if env_port.isdigit() else 5000
    if "--port" in sys.argv:
        idx = sys.argv.index("--port")
        if idx + 1 < len(sys.argv) and sys.argv[idx + 1].isdigit():
            server_port = int(sys.argv[idx + 1])
    if "--no-browser" not in sys.argv and not IS_CLOUD:
        threading.Thread(target=open_browser, args=(server_port,), daemon=True).start()
    print("========================================================")
    print("  Kora — Real-Time PPE Safety Dashboard Active")
    print(f"  Local URL:   http://127.0.0.1:{server_port}")
    if lan_mode:
        print("  Network URL: Accessible across LAN (--lan enabled)")
    else:
        print("  Privacy:     Bound strictly to localhost (use --lan to share)")
    print("========================================================")
    app.run(host=bind_host, port=server_port, threaded=True, debug=False)
