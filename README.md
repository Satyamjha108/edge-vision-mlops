<div align="center">

# Edge Vision MLOps

**Real-time INT8 quantized computer vision inference and concept-drift monitoring platform.**

FP32 vs INT8 latency/memory profiling, WebSocket frame streaming, **PSI + ADWIN** drift detection (`StreamGuard`), Prometheus `/metrics` telemetry, and automated retraining triggers.

<p>
  <a href="https://satyamkumar.me/edge-vision-mlops/"><img src="https://img.shields.io/badge/Website-satyamkumar.me%2Fedge--vision--mlops-c29547?style=for-the-badge&labelColor=11110e" alt="Website" /></a>
  <a href="https://github.com/Satyamjha108/edge-vision-mlops/releases/latest"><img src="https://img.shields.io/github/v/release/Satyamjha108/edge-vision-mlops?style=for-the-badge&color=7f8f7d&labelColor=11110e&label=Release" alt="Latest Release" /></a>
  <a href="https://github.com/Satyamjha108/edge-vision-mlops/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/Satyamjha108/edge-vision-mlops/ci.yml?style=for-the-badge&color=7f8f7d&labelColor=11110e&label=CI" alt="CI Status" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-eae6dc?style=for-the-badge&labelColor=11110e" alt="MIT License" /></a>
</p>

<p>
  <img src="https://img.shields.io/badge/Inference-ONNX%20INT8%20%2F%20FP32-181713?style=flat-square" alt="ONNX INT8 and FP32" />
  <img src="https://img.shields.io/badge/Drift-PSI%20%2B%20ADWIN-181713?style=flat-square" alt="PSI and ADWIN Drift" />
  <img src="https://img.shields.io/badge/Metrics-Prometheus-181713?style=flat-square" alt="Prometheus" />
  <img src="https://img.shields.io/badge/Android-Capacitor%20APK-181713?style=flat-square" alt="Capacitor Android APK" />
</p>

</div>

---

## Downloads & Live Demo

- **Web App:** [satyamkumar.me/edge-vision-mlops](https://satyamkumar.me/edge-vision-mlops/)
- **Android APK:** Download the latest pinned build from [GitHub Releases](https://github.com/Satyamjha108/edge-vision-mlops/releases/latest) (release tags attach the built debug APK permanently instead of expiring Actions artifacts).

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

### Docker Compose
```bash
docker compose up --build
```

### Local Development
```bash
# Backend
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ruff check app scripts tests && pytest -v
python scripts/generate_benchmarks.py
uvicorn app.main:app --reload

# Frontend (separate terminal)
cd frontend
npm install && npm run build && npm run dev
```

## Testing, Benchmarks & Governance
- Backend tests live in `backend/tests/`; see [BENCHMARKS.md](./BENCHMARKS.md) for profiling scripts and methodology.
- See [PRODUCTION_READINESS.md](./PRODUCTION_READINESS.md), [CHANGELOG.md](./CHANGELOG.md), [CONTRIBUTING.md](./CONTRIBUTING.md), [SECURITY.md](./SECURITY.md), and [LICENSE](./LICENSE).
