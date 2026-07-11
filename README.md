<div align="center">

<img src="assets/banner.svg" alt="Percepta — Real-Time Multi-Object Perception Engine" width="100%"/>

<br/>

[![CI](https://github.com/atharva-awade/percepta/actions/workflows/ci.yml/badge.svg)](https://github.com/atharva-awade/percepta/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-7C3AED?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22D3EE?style=flat-square)](LICENSE)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO-8B5CF6?style=flat-square)](https://github.com/ultralytics/ultralytics)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-06B6D4?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-async-22D3EE?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)

</div>

> **Percepta** turns a video stream into structured perception — it **detects**, **tracks**, **counts**, and **analyzes** moving objects in real time, and streams the annotated result to a live web dashboard.

The detection model is pluggable (a pretrained **YOLO** backend or a dependency-free **mock** backend), but the interesting part — a NumPy multi-object **tracker** and a suite of spatial **analytics** — is written from scratch and fully unit-tested. Because the mock backend needs no ML weights, the whole pipeline runs end-to-end on any machine with nothing but NumPy.

---

## ✨ Features

- **Pluggable detectors** — a `Detector` protocol with two backends: `UltralyticsBackend` (lazy-loaded pretrained YOLO) and `MockDetector` (deterministic synthetic detections, zero ML dependencies).
- **From-scratch multi-object tracker** — IoU association (greedy *or* optimal Hungarian) + a track lifecycle (tentative → confirmed → deleted) + a constant-velocity motion model, all in pure NumPy.
- **Spatial analytics** — polygon **zone counting**, directional **line-crossing** counters, per-track **dwell-time**, and a decaying **heatmap** accumulator.
- **Live dashboard** — a FastAPI WebSocket streams annotated JPEG frames + JSON events to a single-file, themed HTML/JS canvas UI (no build step, no frontend framework).
- **Runs anywhere** — heavy dependencies (torch, OpenCV, FastAPI) are imported *lazily*, so the analytics core imports and runs with only NumPy installed.
- **Tested & honest** — the engineering core ships with a real pytest suite that exercises IoU, association, lifecycle, and every analytics primitive.

## 🏗️ Architecture

```mermaid
flowchart LR
    subgraph Source
      A[Webcam / Video file / Synthetic]
    end
    subgraph Detect["Detector (percepta.detect)"]
      B{{Detector protocol}}
      B --> B1[UltralyticsBackend<br/>pretrained YOLO]
      B --> B2[MockDetector<br/>pure NumPy]
    end
    subgraph Track["Tracker (percepta.track)"]
      C[Predict → IoU associate → Update lifecycle]
    end
    subgraph Analytics["Analytics (percepta.analytics)"]
      D1[Zone counting]
      D2[Line crossing]
      D3[Dwell time]
      D4[Heatmap]
    end
    subgraph Out["Delivery"]
      E1[FastAPI /ws + Dashboard]
      E2[CLI stats / OpenCV window]
    end

    A -->|frame| B
    B -->|"boxes [x1,y1,x2,y2,score,class]"| C
    C -->|tracks with stable IDs| D1 & D2 & D3 & D4
    D1 & D2 & D3 & D4 --> E1
    D1 & D2 & D3 & D4 --> E2
```

Each row a detector returns is `[x1, y1, x2, y2, score, class_id]`. The tracker assigns stable IDs across frames; analytics consume those IDs to produce counts, crossings and dwell times.

## 🚀 Quickstart

```bash
# 1. Clone and install
git clone https://github.com/atharva-awade/percepta.git
cd percepta
python -m pip install -r requirements.txt

# 2. Run the headless demo — no camera, no YOLO, no OpenCV window needed
python -m percepta --source synthetic --backend mock --max-frames 120

# 3. Launch the live dashboard, then open http://localhost:8000
python -m percepta serve
```

Point it at real input once you have the optional deps:

```bash
# Webcam with a pretrained YOLO model (installs torch on first run)
pip install ultralytics
python -m percepta --source webcam --backend yolo --show

# A video file
python -m percepta --source path/to/video.mp4 --backend yolo --show
```

The dashboard (`python -m percepta serve`) opens a WebSocket to `/ws`, draws tracked boxes on a canvas, and shows live tiles for active tracks, FPS, zone occupancy and line crossings — themed to the Percepta palette.

> **Note:** With `--backend mock` the detector emits deterministic synthetic objects, so the tracker, analytics and dashboard all run without any ML dependencies. Use it to explore the system, then swap in `--backend yolo` for real footage.

## 🧠 How the tracker works

The tracker follows the classic **tracking-by-detection** loop, one frame at a time (`percepta/track.py`):

1. **Predict.** Every existing track advances its centre with a constant-velocity model (`cx += vx`, `cy += vy`). Velocity is an exponential moving average of recent centre displacements — simple, stable, and easy to reason about (no Kalman covariance bookkeeping).
2. **Associate.** An `iou_matrix` gives the pairwise IoU between predicted track boxes and the frame's detections. Matching is done either **greedily** (repeatedly take the best remaining pair above `iou_threshold`) or with an **optimal Hungarian** assignment that maximises total IoU. The Hungarian path uses SciPy when available and falls back to a compact pure-NumPy Kuhn–Munkres implementation.
3. **Update lifecycle.**
   - *Matched* tracks are corrected toward their detection and refresh their velocity.
   - *Unmatched detections* spawn new **tentative** tracks. A tentative track is promoted to **confirmed** after `n_init` consecutive hits (this suppresses one-frame false positives).
   - *Unmatched tracks* are aged: a tentative track is deleted immediately, and a confirmed track survives up to `max_age` missed frames before it is **deleted** (this bridges short occlusions).

Only **confirmed** tracks are reported to the analytics stage, so IDs are stable and noise-resistant.

## 🧪 Tests

The core logic is covered by a NumPy-only pytest suite — no ML wheels required.

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

The suite (59 tests) covers IoU geometry, greedy **and** Hungarian association (including a case where Hungarian beats greedy), the full track lifecycle, an end-to-end run against the mock detector, and every analytics primitive (zone / line / dwell / heatmap).

> *Illustrative performance:* the pure-NumPy core (detect → track → all four analytics, excluding model inference and JPEG encoding) processes ~3.4k frames/s — about **0.29 ms/frame** — for an 8-object scene on a single CPU thread (measured on Python 3.14). Real-world throughput is dominated by the detector you plug in.

## 🗂️ Project structure

```
percepta/
├── percepta/
│   ├── __init__.py        # public API surface
│   ├── __main__.py        # CLI: python -m percepta [run|serve] ...
│   ├── detect.py          # Detector protocol, MockDetector, UltralyticsBackend
│   ├── track.py           # IoU, greedy/Hungarian association, Track, Tracker
│   ├── analytics.py       # zones, line-crossing, dwell-time, heatmap
│   ├── pipeline.py        # detect→track→analyse engine, frame sources, drawing
│   └── server.py          # FastAPI app: /ws WebSocket + HTML dashboard
├── tests/
│   ├── test_tracker.py
│   ├── test_analytics.py
│   └── test_detect_pipeline.py
├── assets/
│   └── banner.svg
├── .github/workflows/ci.yml
├── Dockerfile
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
└── LICENSE
```

## 🛣️ Roadmap

- [ ] Full Kalman-filter motion model (covariance-aware gating) as an opt-in tracker.
- [ ] Appearance / re-ID embeddings for association through longer occlusions.
- [ ] RTSP and multi-stream ingestion.
- [ ] ONNX / TensorRT export path for the detector backend.
- [ ] Prometheus metrics endpoint for the analytics counters.
- [ ] Heatmap overlay rendering in the dashboard.

## 📜 License

Released under the [MIT License](LICENSE) — © 2026 Atharva Rajendra Awade.
