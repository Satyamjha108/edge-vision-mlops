"""Production-readiness tests for security headers, request IDs, metrics, and rate limiting."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(autouse=True)
def _reset_limiter() -> None:
    app.state.rate_limiter.reset()


def test_security_headers_and_request_id() -> None:
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.headers["X-Content-Type-Options"] == "nosniff"
    assert resp.headers["X-Frame-Options"] == "DENY"
    assert resp.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"
    assert resp.headers["Permissions-Policy"] == "camera=(), microphone=(), geolocation=()"
    assert resp.headers.get("X-Request-ID")

    custom = client.get("/health", headers={"X-Request-ID": "trace-abc-123"})
    assert custom.status_code == 200
    assert custom.headers["X-Request-ID"] == "trace-abc-123"


def test_metrics_endpoint_reports_percentiles() -> None:
    client = TestClient(app)
    client.get("/health")
    resp = client.get("/api/metrics")
    assert resp.status_code == 200
    body = resp.json()
    assert "p50_ms" in body
    assert "p95_ms" in body
    assert "p99_ms" in body
    assert body["request_count"] >= 1
    assert "error_count" in body

    prom = client.get("/metrics")
    assert prom.status_code == 200
    assert "edge_vision_frames_total" in prom.text


def test_rate_limiter_returns_429_with_retry_after(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RATE_LIMIT_MAX", "2")
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.get("/health").status_code == 200
    limited = client.get("/health")
    assert limited.status_code == 429
    assert int(limited.headers["Retry-After"]) >= 1
    assert limited.json()["error"] == "Rate limit exceeded"
    assert limited.json()["request_id"]
