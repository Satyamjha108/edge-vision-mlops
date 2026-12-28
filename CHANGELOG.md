# Changelog

All notable changes to **Edge Vision MLOps** are documented in this file.

## [1.0.0] - 2026-12-28
### Added
- FastAPI WebSocket streaming inference backend with FP32 vs INT8 profiling and Prometheus `/metrics`.
- `StreamGuard` PSI + ADWIN concept-drift detection watchdog and benchmark generator script.
- Web telemetry dashboard deployed to GitHub Pages plus Capacitor Android wrapper.
- Backend test suite and production-readiness checks.
- Fixed Quick Start documentation (`cd backend` before `pip install -e ".[dev]"`).
- Release-tagged GitHub Actions workflow to attach APK builds permanently to GitHub Releases.
- Architectural monograph README refresh, MIT `LICENSE`, `SECURITY.md`, and `CONTRIBUTING.md`.
