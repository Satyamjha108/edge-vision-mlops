# Edge Vision MLOps — Real-Time INT8 Vision & Concept-Drift Platform

[![🚀 Launch Live Web App](https://img.shields.io/badge/🚀_Launch_Live_Web_App-GitHub_Pages-10B981?style=for-the-badge)](https://satyamjha108.github.io/edge-vision-mlops/)
[![📱 Download Android APK](https://img.shields.io/badge/📱_Download_Android_APK-GitHub_Actions-06B6D4?style=for-the-badge)](https://github.com/Satyamjha108/edge-vision-mlops/actions/workflows/deploy-pages-and-apk.yml)

> **📱 Download Android APK:** Built automatically on every push via Capacitor Android (`frontend/android/`) in [GitHub Actions Artifacts](https://github.com/Satyamjha108/edge-vision-mlops/actions/workflows/deploy-pages-and-apk.yml) (`edge-vision-mlops-android-debug-apk`).

**Edge Vision MLOps** unifies low-latency INT8 quantized edge computer vision inference, FP32 vs INT8 memory/latency profiling, real-time **PSI + ADWIN** concept-drift detection (`StreamGuard`), Prometheus `/metrics` telemetry, and automated retraining triggers.

## Architecture

```mermaid
flowchart LR
  CAM["WebSocket Frame Stream (/ws/stream)"] --> INF["INT8 / FP32 Edge Vision Model"]
  INF --> TEL["Bounding Boxes + FPS Telemetry"]
  INF --> DRIFT["StreamGuard Watchdog (PSI + ADWIN)"]
  DRIFT -->|Drift >= Threshold| RET["Automated LoRA Calibration & INT8 Export"]
  INF --> PROM["Prometheus /metrics"]
```

## Quick Start
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ruff check app scripts tests && pytest -v
python scripts/generate_benchmarks.py
uvicorn app.main:app --reload
```

Or with Docker:
```bash
docker compose up --build
```
