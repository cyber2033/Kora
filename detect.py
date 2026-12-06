"""Run local PPE detection on a webcam, RTSP stream, video file, or folder."""
import argparse
from datetime import datetime
from pathlib import Path
import threading
import time
import cv2
import yaml
from src.pipeline import PPEPipeline

ROOT = Path(__file__).resolve().parent
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_source(value):
    """Convert numeric CLI source strings into OpenCV camera indices."""
    return int(value) if str(value).isdigit() else value


def resolve_source(value):
    """Parse camera index and resolve relative file/folder paths against project ROOT."""
    parsed = parse_source(value)
    if isinstance(parsed, str) and not is_live_source(parsed):
        path = Path(parsed)
        if not path.is_absolute() and not path.exists():
            candidate = ROOT / path
            if candidate.exists():
                return str(candidate)
    return parsed


def is_live_source(source):
    """Return True for local camera indices and live network stream URLs."""
    return isinstance(source, int) or str(source).lower().startswith(("rtsp://", "rtmp://", "http://", "https://"))


class LatestFrameGrabber:
    """Continuously reads live frames in a background thread to eliminate buffer lag."""

    def __init__(self, source, reconnect_delay=1.5):
        self.source = source
        self.reconnect_delay = reconnect_delay
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open live input source: {source}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        if self.fps <= 1 or self.fps > 120:
            self.fps = 20.0
        self._lock = threading.Lock()
        self._frame = None
        self._stopped = False
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self):
        while not self._stopped:
            ok, frame = self.cap.read()
            if ok:
                with self._lock:
                    self._frame = frame
                continue
            self.cap.release()
            time.sleep(self.reconnect_delay)
            if not self._stopped:
                self.cap = cv2.VideoCapture(self.source)

    def read(self, timeout=2.0):
        """Return (True, latest_frame) or (False, None) on timeout."""
        deadline = time.monotonic() + timeout
        while not self._stopped and time.monotonic() < deadline:
            with self._lock:
                if self._frame is not None:
                    frame = self._frame
                    self._frame = None
                    return True, frame
            time.sleep(0.005)
        return False, None

    def release(self):
        """Stop background capture and release OpenCV handle."""
        self._stopped = True
        self._thread.join(timeout=2.0)
        if self.cap is not None:
            self.cap.release()


def _save_manual_snapshot(screenshot_dir, frame, frame_idx):
    screenshot_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    shot_path = screenshot_dir / f"manual_{stamp}_f{frame_idx}.jpg"
    cv2.imwrite(str(shot_path), frame)
    print(f"Saved snapshot: {shot_path}")


def _process_image_file(image_path, pipeline, output_dir):
    frame = cv2.imread(str(image_path))
    if frame is None:
        print(f"[WARN] Could not read image: {image_path}")
        return
    annotated, _ = pipeline.process_frame(frame, event_time=0.0, is_static=True, log_events=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / f"{image_path.stem}_annotated.jpg"
    cv2.imwrite(str(out_file), annotated)
    print(f"Annotated image saved: {out_file}")


def _run_stream(source, pipeline, output_path, screenshot_dir, no_display):
    live = is_live_source(source)
    grabber = LatestFrameGrabber(source) if live else None
    cap = None if live else cv2.VideoCapture(source)
    if cap is not None and not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    fps = grabber.fps if grabber else cap.get(cv2.CAP_PROP_FPS)
    if fps <= 1 or fps > 120:
        fps = 20.0

    writer = None
    window_name = "PPE Safety Violation Detection - Local HUD"
    paused = False
    last_annotated = None
    fps_ema = 0.0

    print("Controls: Q=Quit | S=Snapshot | Space=Pause/Resume | N=Step | Z=Zones | M=Mute")
    try:
        while True:
            step_once = False
            if not no_display and paused:
                key = cv2.waitKey(30) & 0xFF
                if key == ord("q"):
                    break
                if key == ord(" "):
                    paused = False
                elif key == ord("n"):
                    step_once = True
                elif key == ord("s") and last_annotated is not None:
                    _save_manual_snapshot(screenshot_dir, last_annotated, pipeline.frame_count)
                elif key == ord("z"):
                    pipeline.show_debug = not pipeline.show_debug
                elif key == ord("m"):
                    pipeline.audio_alert = not pipeline.audio_alert
                if not step_once:
                    continue

            t_start = time.perf_counter()
            ok, frame = grabber.read() if grabber else cap.read()
            if not ok or frame is None:
                if live:
                    if not no_display and (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break
                    continue
                break

            event_time = None if live else (pipeline.frame_count / fps)
            annotated, _ = pipeline.process_frame(
                frame, event_time=event_time, fps=fps_ema or None
            )
            dt = max(1e-4, time.perf_counter() - t_start)
            inst_fps = 1.0 / dt
            fps_ema = inst_fps if fps_ema == 0.0 else (0.9 * fps_ema + 0.1 * inst_fps)
            last_annotated = annotated

            if output_path is not None:
                if writer is None:
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    h, w = annotated.shape[:2]
                    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                writer.write(annotated)

            if not no_display:
                cv2.imshow(window_name, annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord(" "):
                    paused = True
                elif key == ord("s"):
                    _save_manual_snapshot(screenshot_dir, annotated, pipeline.frame_count)
                elif key == ord("z"):
                    pipeline.show_debug = not pipeline.show_debug
                elif key == ord("m"):
                    pipeline.audio_alert = not pipeline.audio_alert
    finally:
        if grabber is not None:
            grabber.release()
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


def main():
    """Run local PPE detection from CLI arguments and config.yaml."""
    parser = argparse.ArgumentParser(description="YOLO11 Local PPE Safety Violation Detection")
    parser.add_argument("--source", default="0", help="Webcam index (0), RTSP URL, video, or folder")
    parser.add_argument("--model", default=None, help="Path to trained .pt or .onnx weights")
    parser.add_argument("--output", default=None, help="Output annotated video path")
    parser.add_argument("--conf", type=float, default=None, help="Override confidence threshold")
    parser.add_argument("--no-display", action="store_true", help="Disable OpenCV preview window")
    parser.add_argument("--show-zones", action="store_true", help="Overlay head/torso debug boxes")
    parser.add_argument("--audio", action="store_true", help="Enable local Windows audio alert beep")
    args = parser.parse_args()

    with open(ROOT / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.conf is not None:
        cfg["confidence"] = args.conf
    if args.audio:
        cfg["audio_alert"] = True

    model_path = Path(args.model) if args.model else ROOT / cfg["model"]
    output_path = Path(args.output) if args.output else None
    log_path = ROOT / "outputs" / "violations.csv"
    screenshot_dir = ROOT / "outputs" / "screenshots"
    if cfg.get("enable_sqlite", True):
        cfg["sqlite_path"] = str(ROOT / cfg.get("sqlite_path", "outputs/events.db"))

    pipeline = PPEPipeline.from_config(
        cfg,
        model_path=str(model_path),
        source_name=str(args.source),
        log_path=str(log_path),
        screenshot_dir=str(screenshot_dir),
        show_debug=args.show_zones,
    )

    source = resolve_source(args.source)
    try:
        if isinstance(source, str) and Path(source).is_dir():
            folder = Path(source)
            files = sorted(p for p in folder.iterdir() if p.is_file())
            for file_path in files:
                ext = file_path.suffix.lower()
                if ext in IMAGE_EXTS:
                    _process_image_file(file_path, pipeline, ROOT / "outputs" / "screenshots" / "batch")
                elif ext in VIDEO_EXTS:
                    batch_out = ROOT / "outputs" / "videos" / f"{file_path.stem}_annotated.mp4"
                    _run_stream(str(file_path), pipeline, batch_out, screenshot_dir, args.no_display)
        else:
            _run_stream(source, pipeline, output_path, screenshot_dir, args.no_display)
    finally:
        pipeline.close()

    print(f"Processed frames: {pipeline.frame_count}")
    print(f"Annotated output: {output_path}")
    print(f"Violation log: {log_path}")


if __name__ == "__main__":
    main()
