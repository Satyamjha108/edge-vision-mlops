# Edge Vision MLOps — Real-Time INT8 Vision & Concept-Drift Platform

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
