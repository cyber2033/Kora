# Kora — Real-Time PPE Safety Compliance Engine

**Kora** is a local-first, low-latency computer vision system for workplace Personal Protective Equipment (PPE) compliance monitoring. Designed to run smoothly on standard laptop CPUs without GPU or cloud APIs, Kora verifies helmet and safety vest / reflective jacket compliance across live cameras, videos, uploaded files, and dragged internet images.

---

## Key Features

- **Dual-Stage Human Gatekeeper (`weights/best.pt` + `weights/human_gate.pt`):** Filters candidate detections through a COCO person verifier to reject non-human triggers (animals, machinery panels, text slides).
- **1-to-1 Hungarian Matching & 5-Frame Hysteresis:** Assigns each helmet and vest strictly one-to-one per worker head/torso region (`linear_sum_assignment`) and requires `3/5` missing votes before raising a violation (`clear_votes=4`, `grace_frames=2`).
- **Close-Up Webcam & Smart Jacket Policies:** Avoids false `No Vest` alerts when lower torsos are cropped out below desk webcams (`torso_clipped`), and supports `Smart` (reflective stripes / high-vis), `Allow Dark`, and `Strict` vest policies.
- **CPU Performance Tuning:** Uses Windows Media Foundation (`CAP_MSMF` MJPG `640x480 @ 30 FPS`) capture, bounded PyTorch thread pools (`OMP/MKL=6`, `interop=1`), startup warmup, and `WorkerMemoryTracker` motion bridging (`detect_interval=2`, `track_memory_frames=15`).
- **Minimalist Live Web Dashboard (`web_app.py`):**
  - Thin `1px` anti-aliased bounding boxes and compact translucent badges (`W1 | OK`, `W1 | No Helmet`)
  - Always-visible **Drag & Drop + URL + Clipboard (`Ctrl+V`)** media testing dock (`Pillow` + EXIF orientation handling for `.jpg`, `.png`, `.webp`, `.avif`, `.jfif`)
  - Consolidated per-worker **Live Violation Log** (1 `ACTIVE` card per worker merging ByteTrack ID flicker via spatial IoU, auto-resolving on compliance, with server-side `/api/clear_events` snooze)
  - Localhost-first binding (`127.0.0.1:5000` by default; pass `--lan` for LAN sharing) and SSRF metadata protection

---

## Verified Benchmarks & Dataset Summary

- **Trained Checkpoint (`weights/best.pt`, YOLOv8n Kaggle 100 Epochs, `imgsz=640`, `SGD`, `batch=16`):**
  - **Precision:** `89.99%` · **Recall:** `73.11%` · **mAP@0.50:** `80.88%` · **mAP@0.50:0.95:** `50.71%`
  - Model classes: `Hardhat`, `Mask`, `NO-Hardhat`, `NO-Mask`, `NO-Safety Vest`, `Person`, `Safety Cone`, `Safety Vest`, `machinery`, `vehicle` (pipeline matches active `Person`, `Hardhat`, and `Safety Vest` classes by name; `data.yaml` defines 5 canonical classes for local `train.py` fine-tuning with `yolo11n.pt`).
- **Dataset Audit:** `2,605` training images and `114` validation images (`0` corrupt images, `0` missing labels, `0` train-val duplicates).
- **CPU Runtime Throughput (`Intel Core Ultra 5 125H`, `16 GB RAM`, `imgsz=640`):**
  - Single-frame inference: `37.1 ms` (`26.95 FPS` raw on `best.pt`)
  - Live webcam stream (`MSMF 640x480`, `detect_interval=2`): `26.4–31.0 FPS` (`19.4–23.1 ms` avg latency)
  - Recorded video with Human Gatekeeper: `~50 FPS` (`~19.4–20.3 ms/frame` avg)

---

## Quick Start (Windows)

Double-click `run.bat` or run from Command Prompt:

```bat
cd ppe-safety-detection
run.bat
```

`run.bat` automatically creates/uses `.venv`, checks required packages (`Flask`, `OpenCV`, `Ultralytics`, `PyYAML`, `Pillow`, `ONNX Runtime`, `SciPy`, `lap`), checks port availability (supports `--port`), and opens `http://127.0.0.1:5000`.

### Optional CLI Flags & Standalone Tools
- `python web_app.py --no-browser` — start dashboard without auto-opening a browser tab
- `python web_app.py --port 5055` — run on a custom port
- `python web_app.py --lan` — expose dashboard across local network (`0.0.0.0`)
- `python detect.py --source 0` — run OpenCV CLI detector (`Q` quit, `S` snapshot, `Z` debug regions, `M` audio toggle)
- `python desktop_app.py` — launch the standalone Tkinter desktop GUI
- `python train.py` — fine-tune a custom checkpoint using `config.yaml` and `data.yaml`
- `python web_app.py --cloud` — test stateless cloud mode (browser webcam & client-side video loop) locally

### Deploy to Vercel

The project includes [`Dockerfile.vercel`](Dockerfile.vercel), `.dockerignore`, and `.vercelignore` configured for Vercel Container Images on Fluid Compute (`CPU-only PyTorch`, `gunicorn`, `/tmp`-only logging, browser `getUserMedia` webcam, client-side video frame extraction, and per-tab stateless inference):

```bash
cd ppe-safety-detection
vercel --prod
```

*(If deploying via Git integration from the parent repository, set Vercel's **Root Directory** to `ppe-safety-detection`.)*

---

## Project Structure

```text
ppe-safety-detection/
├── config.yaml           # Model, camera, hysteresis, jacket policy & logging settings
├── data.yaml             # YOLO dataset class mapping
├── requirements.txt      # Python dependencies
├── run.bat               # One-click Windows launcher & .venv bootstrapper
├── web_app.py            # Standalone Flask dashboard, stream manager & incident tracker
├── desktop_app.py        # Native Tkinter monitoring GUI
├── detect.py             # CLI / RTSP / video batch detector
├── train.py              # Training script (YOLO11n / YOLOv8)
├── src/
│   ├── pipeline.py       # Dual-stage inference, HumanGatekeeper, tracker & 1px overlays
│   ├── violation.py      # Body region estimation, Hungarian matcher & hysteresis FSM
│   ├── zones.py          # Optional polygon danger-zone monitor
│   ├── evidence.py       # Snapshot & worker-crop capture with cooldown
│   └── logger.py         # Cooldown-filtered CSV & SQLite event logger
├── scripts/              # Dataset audit, calibration, zone editor & benchmark utilities
└── weights/
    ├── best.pt           # Custom trained PPE detection model
    └── human_gate.pt     # COCO person verifier (Human Gatekeeper)
```

---

## Operational Notes

- Standard monocular 2D RGB webcams cannot reliably distinguish a real 3D human from a 2D photograph or mobile screen without dedicated depth (`RGB-D`) or thermal liveness hardware.
- Keep `save_violation_snapshots`, `save_worker_crops`, and `enable_sqlite` in `config.yaml` configured according to your disk retention and privacy requirements.
