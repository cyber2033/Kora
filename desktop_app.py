"""Professional, clean light-themed desktop application for PPE Safety Violation Detection."""
from datetime import datetime
from pathlib import Path
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import cv2
from PIL import Image, ImageTk
import yaml
from detect import LatestFrameGrabber, is_live_source, resolve_source
from src.pipeline import PPEPipeline

ROOT = Path(__file__).resolve().parent


class PPEDesktopApp:
    """Modern, minimalist white-themed desktop monitor for live camera and video PPE tracking."""

    def __init__(self, root):
        self.root = root
        self.root.title("PPE Safety Violation Monitor — Real-Time Detection")
        self.root.geometry("1320x820")
        self.root.minsize(1080, 680)
        self.root.configure(bg="#f8fafc")

        with open(ROOT / "config.yaml", "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        self._stop_event = threading.Event()
        self._worker_thread = None
        self._frame_queue = queue.Queue(maxsize=1)
        self._ui_queue = queue.Queue()
        self._photo_image = None
        self._thumb_image = None
        self._latest_frame = None
        self._active_pipeline = None
        self._last_log_refresh = 0.0
        self._closing = False
        self._is_running = False

        self._build_styles()
        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._poll_updates()
        self._refresh_events()

    def _build_styles(self):
        style = ttk.Style()
        style.theme_use("clam")

        # Base palette: Crisp white card on Slate-50 background
        style.configure(".", background="#f8fafc", foreground="#0f172a", font=("Segoe UI", 10))
        style.configure("Root.TFrame", background="#f8fafc")
        style.configure("Card.TFrame", background="#ffffff", relief="flat")
        style.configure("Header.TFrame", background="#ffffff")

        # Labels
        style.configure("Title.TLabel", background="#ffffff", foreground="#0f172a", font=("Segoe UI", 14, "bold"))
        style.configure("Subtitle.TLabel", background="#ffffff", foreground="#64748b", font=("Segoe UI", 9))
        style.configure("CardHeader.TLabel", background="#ffffff", foreground="#0f172a", font=("Segoe UI", 11, "bold"))
        style.configure("FieldLabel.TLabel", background="#ffffff", foreground="#334155", font=("Segoe UI", 9, "bold"))
        style.configure("Card.TLabel", background="#ffffff", foreground="#475569", font=("Segoe UI", 9))
        style.configure("LiveBadge.TLabel", background="#ecfdf5", foreground="#059669", font=("Segoe UI", 9, "bold"), padding=(8, 4))
        style.configure("IdleBadge.TLabel", background="#f1f5f9", foreground="#64748b", font=("Segoe UI", 9, "bold"), padding=(8, 4))

        # Radio & Check buttons
        style.configure("Card.TRadiobutton", background="#ffffff", foreground="#0f172a", font=("Segoe UI", 9))
        style.configure("Card.TCheckbutton", background="#ffffff", foreground="#0f172a", font=("Segoe UI", 9))

        # Buttons
        style.configure("Primary.TButton", background="#2563eb", foreground="#ffffff", font=("Segoe UI", 10, "bold"), padding=(12, 8))
        style.map("Primary.TButton", background=[("active", "#1d4ed8"), ("disabled", "#94a3b8")])

        style.configure("Danger.TButton", background="#dc2626", foreground="#ffffff", font=("Segoe UI", 10, "bold"), padding=(12, 8))
        style.map("Danger.TButton", background=[("active", "#b91c1c")])

        style.configure("Secondary.TButton", background="#f1f5f9", foreground="#334155", font=("Segoe UI", 9), padding=(8, 4))
        style.map("Secondary.TButton", background=[("active", "#e2e8f0")])

        # Treeview (Event Table)
        style.configure(
            "Treeview",
            background="#ffffff",
            foreground="#0f172a",
            fieldbackground="#ffffff",
            rowheight=26,
            font=("Segoe UI", 9),
            bordercolor="#e2e8f0",
            lightcolor="#e2e8f0",
            darkcolor="#e2e8f0",
        )
        style.configure("Treeview.Heading", background="#f1f5f9", foreground="#334155", font=("Segoe UI", 9, "bold"), padding=(6, 4))
        style.map("Treeview", background=[("selected", "#dbeafe")], foreground=[("selected", "#1e40af")])

    def _build_ui(self):
        # Top Header Bar
        header = ttk.Frame(self.root, style="Header.TFrame", padding=(20, 12))
        header.pack(fill=tk.X, side=tk.TOP)

        title_box = ttk.Frame(header, style="Header.TFrame")
        title_box.pack(side=tk.LEFT)
        ttk.Label(title_box, text="🛡️ PPE Safety Violation Monitor", style="Title.TLabel").pack(anchor="w")
        ttk.Label(title_box, text="Real-Time Computer Vision & Worker Compliance System", style="Subtitle.TLabel").pack(anchor="w")

        self.status_badge = ttk.Label(header, text="● SYSTEM READY", style="IdleBadge.TLabel")
        self.status_badge.pack(side=tk.RIGHT, padx=6)

        # Main Body (3-Column Layout: Controls | Video Center | Violations Log)
        body = ttk.Frame(self.root, style="Root.TFrame", padding=14)
        body.pack(fill=tk.BOTH, expand=True)
        body.columnconfigure(0, weight=0, minsize=310)  # Left Controls
        body.columnconfigure(1, weight=3)              # Center Video
        body.columnconfigure(2, weight=0, minsize=360)  # Right Log

        # ==================== LEFT CONTROL PANEL ====================
        ctrl_card = ttk.Frame(body, style="Card.TFrame", padding=14)
        ctrl_card.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        ttk.Label(ctrl_card, text="⚙️ Input & Detection Controls", style="CardHeader.TLabel").pack(anchor="w", pady=(0, 12))

        # 1. Source Mode Selection
        ttk.Label(ctrl_card, text="INPUT SOURCE", style="FieldLabel.TLabel").pack(anchor="w", pady=(2, 4))
        self.source_mode = tk.StringVar(value="camera")

        source_box = ttk.Frame(ctrl_card, style="Card.TFrame")
        source_box.pack(fill=tk.X, pady=(0, 8))

        ttk.Radiobutton(
            source_box,
            text="📷 Live Camera",
            variable=self.source_mode,
            value="camera",
            command=self._on_source_mode_changed,
            style="Card.TRadiobutton",
        ).pack(anchor="w", pady=2)

        self.cam_combo_frame = ttk.Frame(ctrl_card, style="Card.TFrame")
        self.cam_combo_frame.pack(fill=tk.X, pady=(0, 6), padx=(16, 0))
        self.camera_var = tk.StringVar(value="Camera 0 (Default Webcam)")
        self.camera_combo = ttk.Combobox(
            self.cam_combo_frame,
            textvariable=self.camera_var,
            state="readonly",
            values=["Camera 0 (Default Webcam)", "Camera 1 (External USB)", "Camera 2"],
        )
        self.camera_combo.pack(fill=tk.X)

        ttk.Radiobutton(
            ctrl_card,
            text="📁 Video File",
            variable=self.source_mode,
            value="video",
            command=self._on_source_mode_changed,
            style="Card.TRadiobutton",
        ).pack(anchor="w", pady=(4, 2))

        self.video_box_frame = ttk.Frame(ctrl_card, style="Card.TFrame")
        self.video_box_frame.pack(fill=tk.X, pady=(0, 10), padx=(16, 0))
        default_video = "sample.mp4" if (ROOT / "sample.mp4").exists() else ""
        self.video_path_var = tk.StringVar(value=default_video)
        video_entry = ttk.Entry(self.video_box_frame, textvariable=self.video_path_var)
        video_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Button(self.video_box_frame, text="Browse...", command=self._browse_video, style="Secondary.TButton").pack(side=tk.RIGHT)

        ttk.Separator(ctrl_card, orient="horizontal").pack(fill=tk.X, pady=8)

        # 2. AI Model Selection
        ttk.Label(ctrl_card, text="AI MODEL RUNTIME", style="FieldLabel.TLabel").pack(anchor="w", pady=(2, 4))
        default_model = "weights/best.onnx" if (ROOT / "weights/best.onnx").exists() else "weights/best.pt"
        self.model_var = tk.StringVar(value=str(ROOT / default_model))

        model_row = ttk.Frame(ctrl_card, style="Card.TFrame")
        model_row.pack(fill=tk.X, pady=(0, 8))
        self.model_combo = ttk.Combobox(
            model_row,
            textvariable=self.model_var,
            values=[
                str(ROOT / "weights/best.onnx") if (ROOT / "weights/best.onnx").exists() else "",
                str(ROOT / "weights/best.pt") if (ROOT / "weights/best.pt").exists() else "",
            ],
        )
        self.model_combo.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Button(model_row, text="Browse...", command=self._browse_model, style="Secondary.TButton").pack(side=tk.RIGHT)

        # 3. Confidence Slider
        self.conf_var = tk.DoubleVar(value=float(self.cfg.get("confidence", 0.35)))
        self.conf_label = ttk.Label(ctrl_card, text=f"CONFIDENCE THRESHOLD: {int(self.conf_var.get() * 100)}%", style="FieldLabel.TLabel")
        self.conf_label.pack(anchor="w", pady=(6, 2))
        ttk.Scale(
            ctrl_card, from_=0.15, to=0.85, variable=self.conf_var, command=self._on_conf_change
        ).pack(fill=tk.X, pady=(0, 10))

        # 4. Checkbox Options
        self.debug_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(ctrl_card, text="Show Head & Torso Sub-regions", variable=self.debug_var, command=self._sync_flags, style="Card.TCheckbutton").pack(anchor="w", pady=2)

        self.audio_var = tk.BooleanVar(value=bool(self.cfg.get("audio_alert", False)))
        ttk.Checkbutton(ctrl_card, text="Audio Beep on New Violation", variable=self.audio_var, command=self._sync_flags, style="Card.TCheckbutton").pack(anchor="w", pady=2)

        self.save_video_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(ctrl_card, text="Save Annotated MP4 Output", variable=self.save_video_var, style="Card.TCheckbutton").pack(anchor="w", pady=2)

        ttk.Separator(ctrl_card, orient="horizontal").pack(fill=tk.X, pady=12)

        # 5. Big Action Buttons
        self.action_btn = ttk.Button(ctrl_card, text="▶  START MONITORING", command=self.toggle_monitoring, style="Primary.TButton")
        self.action_btn.pack(fill=tk.X, pady=4)

        ttk.Button(ctrl_card, text="📸  Capture Manual Snapshot", command=self._manual_snapshot, style="Secondary.TButton").pack(fill=tk.X, pady=4)

        # ==================== CENTER VIDEO FEED ====================
        center_frame = ttk.Frame(body, style="Root.TFrame")
        center_frame.grid(row=0, column=1, sticky="nsew", padx=4)
        center_frame.rowconfigure(0, weight=1)
        center_frame.columnconfigure(0, weight=1)

        # Cinema display container (Slate-900 background for high video contrast)
        video_card = tk.Frame(center_frame, bg="#0f172a", bd=1, relief=tk.SOLID)
        video_card.grid(row=0, column=0, sticky="nsew")
        video_card.rowconfigure(0, weight=1)
        video_card.columnconfigure(0, weight=1)

        self.video_label = tk.Label(
            video_card,
            bg="#0f172a",
            fg="#94a3b8",
            text="📷 CAMERA / VIDEO IDLE\n\nChoose Live Camera or Video File, then click 'START MONITORING'",
            font=("Segoe UI", 12),
        )
        self.video_label.grid(row=0, column=0, sticky="nsew")

        # Bottom Metrics Ribbon
        metrics_ribbon = ttk.Frame(center_frame, style="Card.TFrame", padding=(12, 8))
        metrics_ribbon.grid(row=1, column=0, sticky="ew", pady=(8, 0))

        self.metric_workers = ttk.Label(metrics_ribbon, text="👷 Workers: 0", style="CardHeader.TLabel")
        self.metric_workers.pack(side=tk.LEFT, padx=(0, 20))

        self.metric_violations = ttk.Label(metrics_ribbon, text="🚨 Violations: 0", style="CardHeader.TLabel")
        self.metric_violations.pack(side=tk.LEFT, padx=(0, 20))

        self.metric_speed = ttk.Label(metrics_ribbon, text="⚡ Speed: -- FPS (-- ms)", style="Card.TLabel")
        self.metric_speed.pack(side=tk.RIGHT)

        # ==================== RIGHT VIOLATION LOG & PREVIEW ====================
        right_card = ttk.Frame(body, style="Card.TFrame", padding=14)
        right_card.grid(row=0, column=2, sticky="nsew", padx=(10, 0))
        right_card.rowconfigure(1, weight=1)
        right_card.columnconfigure(0, weight=1)

        log_head = ttk.Frame(right_card, style="Card.TFrame")
        log_head.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        ttk.Label(log_head, text="📋 Recent Violations", style="CardHeader.TLabel").pack(side=tk.LEFT)
        ttk.Button(log_head, text="Refresh", command=self._refresh_events, style="Secondary.TButton").pack(side=tk.RIGHT)

        # Violation Table
        table_frame = ttk.Frame(right_card, style="Card.TFrame")
        table_frame.grid(row=1, column=0, sticky="nsew")
        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)

        cols = ("time", "worker", "violation")
        self.tree = ttk.Treeview(table_frame, columns=cols, show="headings", height=8)
        self.tree.heading("time", text="Time")
        self.tree.heading("worker", text="Worker")
        self.tree.heading("violation", text="Violation")
        self.tree.column("time", width=80, anchor="center")
        self.tree.column("worker", width=70, anchor="center")
        self.tree.column("violation", width=160, anchor="w")

        tree_scroll = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=tree_scroll.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        tree_scroll.grid(row=0, column=1, sticky="ns")

        self.tree.bind("<<TreeviewSelect>>", self._on_select_event)

        # Evidence Snapshot Card
        ttk.Separator(right_card, orient="horizontal").grid(row=2, column=0, sticky="ew", pady=10)
        ttk.Label(right_card, text="📸 Evidence Snapshot Preview", style="CardHeader.TLabel").grid(row=3, column=0, sticky="w", pady=(0, 6))

        snap_box = tk.Frame(right_card, bg="#f8fafc", bd=1, relief=tk.SOLID, height=180)
        snap_box.grid(row=4, column=0, sticky="nsew")
        snap_box.pack_propagate(False)

        self.thumb_label = tk.Label(
            snap_box, bg="#f8fafc", fg="#94a3b8", text="Select a violation row above\nto inspect evidence snapshot", font=("Segoe UI", 9)
        )
        self.thumb_label.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        self._on_source_mode_changed()

    def _on_source_mode_changed(self):
        """Toggle active visual inputs based on Camera vs Video radio selection."""
        if self.source_mode.get() == "camera":
            self.camera_combo.configure(state="readonly")
        else:
            self.camera_combo.configure(state="disabled")

    def _get_active_source(self):
        """Resolve current source input value."""
        if self.source_mode.get() == "camera":
            val = self.camera_var.get()
            if "1" in val:
                return 1
            if "2" in val:
                return 2
            return 0
        val = self.video_path_var.get().strip()
        if not val:
            return str(ROOT / "sample.mp4") if (ROOT / "sample.mp4").exists() else 0
        return val

    def _browse_video(self):
        path = filedialog.askopenfilename(
            title="Select Video File",
            filetypes=[("Video files", "*.mp4;*.avi;*.mov;*.mkv;*.wmv"), ("All files", "*.*")],
        )
        if path:
            self.video_path_var.set(path)
            self.source_mode.set("video")
            self._on_source_mode_changed()

    def _browse_model(self):
        path = filedialog.askopenfilename(
            title="Select Model Checkpoint",
            filetypes=[("YOLO models", "*.pt;*.onnx"), ("All files", "*.*")],
        )
        if path:
            self.model_var.set(path)

    def _on_conf_change(self, val):
        pct = int(float(val) * 100)
        self.conf_label.configure(text=f"CONFIDENCE THRESHOLD: {pct}%")
        self._sync_flags()

    def _sync_flags(self):
        pipe = self._active_pipeline
        if pipe is not None:
            pipe.conf = float(self.conf_var.get())
            pipe.show_debug = bool(self.debug_var.get())
            pipe.audio_alert = bool(self.audio_var.get())

    def toggle_monitoring(self):
        """Start or stop detection stream."""
        if self._is_running:
            self.stop()
        else:
            self.start()

    def start(self):
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return

        model_file = Path(self.model_var.get().strip())
        if not model_file.exists():
            messagebox.showerror("Model Not Found", f"Model file not found:\n{model_file}\n\nPlease verify weights/best.pt or weights/best.onnx.")
            return

        source = self._get_active_source()
        resolved = resolve_source(source)
        if isinstance(resolved, str) and not is_live_source(resolved) and not Path(resolved).exists():
            messagebox.showerror("Video Not Found", f"Video file not found:\n{source}\n\nPlease select a valid video or choose Live Camera.")
            return

        self._stop_event.clear()
        self._is_running = True
        self.action_btn.configure(text="⏹  STOP MONITORING", style="Danger.TButton")
        self.status_badge.configure(text="● LIVE MONITORING", style="LiveBadge.TLabel")

        self._worker_thread = threading.Thread(target=self._run_inference_loop, args=(source, str(model_file)), daemon=True)
        self._worker_thread.start()

    def stop(self):
        self._stop_event.set()
        self._is_running = False
        self.action_btn.configure(text="▶  START MONITORING", style="Primary.TButton")
        self.status_badge.configure(text="● SYSTEM READY", style="IdleBadge.TLabel")
        self.video_label.configure(image="", text="Monitoring stopped.\nClick 'START MONITORING' to resume.")
        self._photo_image = None

    def _run_inference_loop(self, source, model_path):
        out_video_path = ROOT / "outputs" / "videos" / "live_annotated.mp4" if self.save_video_var.get() else None
        log_csv_path = ROOT / "outputs" / "violations.csv"
        screenshot_dir = ROOT / "outputs" / "screenshots"

        live = False
        grabber = None
        cap = None
        writer = None
        pipeline = None
        try:
            pipeline = PPEPipeline.from_config(
                self.cfg,
                model_path=model_path,
                source_name=str(source),
                log_path=str(log_csv_path),
                screenshot_dir=str(screenshot_dir),
                show_debug=self.debug_var.get(),
            )
            pipeline.conf = float(self.conf_var.get())
            pipeline.audio_alert = bool(self.audio_var.get())
            self._active_pipeline = pipeline

            parsed = resolve_source(source)
            live = is_live_source(parsed)

            if live:
                try:
                    grabber = LatestFrameGrabber(parsed)
                except Exception as exc:
                    self._ui_queue.put(("error", f"Could not connect to live camera {source}.\n\nError: {exc}\n\nTip: Check if another app is using your webcam, or select 'Video File'." ))
                    return
                fps = grabber.fps
            else:
                cap = cv2.VideoCapture(parsed)
                if not cap.isOpened():
                    self._ui_queue.put(("error", f"Could not open video source:\n{source}"))
                    return
                fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

            if out_video_path:
                out_video_path.parent.mkdir(parents=True, exist_ok=True)

            while not self._stop_event.is_set():
                if live:
                    ok, frame = grabber.read(timeout=1.0)
                    if not ok or frame is None:
                        continue
                    event_time = None
                else:
                    ok, frame = cap.read()
                    if not ok:
                        # Video completed - loop or finish cleanly
                        break
                    event_time = float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0

                annotated, records = pipeline.process_frame(frame, event_time=event_time, fps=fps)

                if out_video_path and writer is None:
                    h, w = annotated.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(out_video_path), fourcc, fps, (w, h))
                if writer is not None:
                    writer.write(annotated)

                try:
                    self._frame_queue.put_nowait((annotated.copy(), records, pipeline.last_latency_ms))
                except queue.Full:
                    pass

        except Exception as exc:
            self._ui_queue.put(("error", f"Runtime Error during monitoring:\n{exc}"))
        finally:
            if grabber is not None:
                try:
                    grabber.release()
                except Exception:
                    pass
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            if writer is not None:
                writer.release()
            self._active_pipeline = None
            if pipeline is not None:
                pipeline.close()
            self._ui_queue.put(("stopped", None))

    def _poll_updates(self):
        """Process video frames and event notifications on Tkinter's main thread."""
        try:
            while True:
                msg, payload = self._ui_queue.get_nowait()
                if msg == "error":
                    messagebox.showerror("Monitoring Error", payload)
                    self.stop()
                elif msg == "stopped":
                    self.stop()
                    self._refresh_events()
        except queue.Empty:
            pass

        try:
            frame, records, latency_ms = self._frame_queue.get_nowait()
            self._render_frame(frame, records, latency_ms)
        except queue.Empty:
            pass

        # Periodically refresh violation table every 3 seconds while running
        now = time.monotonic()
        if (now - self._last_log_refresh) >= 3.0:
            self._last_log_refresh = now
            self._refresh_events()

        if not self._closing:
            self.root.after(25, self._poll_updates)

    def _render_frame(self, frame_bgr, records, latency_ms):
        """Render annotated BGR frame to video canvas with aspect ratio preservation."""
        self._latest_frame = frame_bgr
        h, w = frame_bgr.shape[:2]
        canvas_w = max(480, self.video_label.winfo_width())
        canvas_h = max(320, self.video_label.winfo_height())

        scale = min(canvas_w / w, canvas_h / h)
        new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))

        resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        self._photo_image = ImageTk.PhotoImage(img)
        self.video_label.configure(image=self._photo_image, text="")

        # Update Metrics Ribbon
        worker_count = len(records)
        violation_count = sum(1 for r in records if r.get("violation"))
        fps = (1000.0 / latency_ms) if latency_ms > 0 else 0.0

        self.metric_workers.configure(text=f"👷 Workers: {worker_count}")
        viol_color = "#dc2626" if violation_count > 0 else "#059669"
        self.metric_violations.configure(
            text=f"🚨 Violations: {violation_count}", foreground=viol_color
        )
        self.metric_speed.configure(text=f"⚡ Speed: {fps:.1f} FPS ({latency_ms:.0f} ms)")

    def _manual_snapshot(self):
        """Save a timestamped screenshot on demand."""
        if self._latest_frame is None:
            messagebox.showinfo("No Frame", "No active video frame to capture.")
            return
        snap_dir = ROOT / "outputs" / "screenshots" / datetime.now().strftime("%Y-%m-%d")
        snap_dir.mkdir(parents=True, exist_ok=True)
        filename = f"manual_{datetime.now().strftime('%H%M%S_%f')[:10]}.jpg"
        out_path = snap_dir / filename
        cv2.imwrite(str(out_path), self._latest_frame)
        messagebox.showinfo("Snapshot Saved", f"Saved screenshot to:\n{out_path}")
        self._refresh_events()

    def _refresh_events(self):
        """Load recent violations from CSV into the tree table."""
        csv_path = ROOT / "outputs" / "violations.csv"
        if not csv_path.exists():
            return

        import csv
        rows = []
        try:
            with open(csv_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    rows.append(r)
        except Exception:
            return

        # Keep latest 40 rows in reverse order
        recent = list(reversed(rows[-40:]))
        self._event_rows = recent

        current_items = self.tree.get_children()
        # Fast update check: if same length and same top row tuple, skip rebuild
        if len(current_items) == len(recent) and recent:
            first_val = self.tree.item(current_items[0], "values")
            ts0 = recent[0].get("timestamp", "")
            t_str = ts0.split("T")[-1][:8] if "T" in ts0 else ts0[-8:]
            expected = (t_str, f"W{recent[0].get('worker_id', '?')}", recent[0].get("violation", "").replace("_", " ").title())
            if first_val and tuple(first_val) == expected:
                return

        for it in current_items:
            self.tree.delete(it)

        for r in recent:
            ts = r.get("timestamp", "")
            t_str = ts.split("T")[-1][:8] if "T" in ts else ts[-8:]
            self.tree.insert("", tk.END, values=(t_str, f"W{r.get('worker_id', '?')}", r.get("violation", "").replace("_", " ").title()))

    def _on_select_event(self, _event):
        """Show cropped/full snapshot thumbnail when user clicks a row in the violation table."""
        selected = self.tree.selection()
        if not selected:
            return
        idx = self.tree.index(selected[0])
        if idx >= len(self._event_rows):
            return

        snap_path = self._event_rows[idx].get("snapshot_path", "")
        if not snap_path or not Path(snap_path).exists():
            self.thumb_label.configure(image="", text="No snapshot file on disk\nfor this violation.")
            return

        try:
            img = Image.open(snap_path)
            img.thumbnail((320, 180))
            self._thumb_image = ImageTk.PhotoImage(img)
            self.thumb_label.configure(image=self._thumb_image, text="")
        except Exception as exc:
            self.thumb_label.configure(image="", text=f"Could not load image:\n{exc}")

    def _on_close(self):
        self._closing = True
        self._stop_event.set()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.5)
        self.root.destroy()


def main():
    root = tk.Tk()
    PPEDesktopApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
