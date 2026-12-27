# Production Readiness

## Stack Summary

- **Backend API**: FastAPI + Uvicorn + Pydantic + WebSockets (`backend/app/main.py`)
- **Inference & Drift**: `EdgeDefectModel` (FP32/INT8), `StreamGuardWatchdog` (PSI/ADWIN concept drift), automated retraining trigger (`backend/app/retrain.py`)
- **Frontend**: Node/Vite dashboard (`frontend/`)
- **Tests & CI**: `pytest` + `ruff` (backend) and `npm run build` (frontend) via `.github/workflows/ci.yml`

## Implemented

- Zero-dependency production middleware (`backend/app/production_middleware.py`) wired via `install_production_middleware(app, metrics_path="/api/metrics")`:
  - Security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`)
  - `X-Request-ID` propagation and generation
  - Structured JSON request logging (`timestamp`, `level`, `method`, `path`, `status`, `duration_ms`, `request_id`)
  - Rolling latency percentiles (`p50_ms`, `p95_ms`, `p99_ms`, `request_count`, `error_count`) exposed at `GET /api/metrics` (preserving existing Prometheus plain-text metrics at `GET /metrics`)
  - Per-IP sliding-window rate limiting (`RATE_LIMIT_MAX`, default `120`/min) returning HTTP `429` + `Retry-After`
  - Response compression via `GZipMiddleware(minimum_size=1024)`
  - Safe global exception handler returning `{error, request_id}`
- Production-readiness test suite in `backend/tests/test_production_readiness.py`.

## Planned for Scale

- External model registry and artifact store for retrained checkpoints with rollback support.
- Distributed rate limiting (Redis) and OpenTelemetry tracing across HTTP and WebSocket streams.
- Asynchronous retraining job queue decoupled from the low-latency inference process.
