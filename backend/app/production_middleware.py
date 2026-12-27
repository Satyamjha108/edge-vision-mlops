"""Zero-dependency production middleware for FastAPI services.

Provides security headers, request ID propagation, structured JSON request
logging, rolling latency percentile tracking, per-IP sliding-window rate
limiting, response compression, and safe global exception handling.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.gzip import GZipMiddleware

logger = logging.getLogger("production_middleware")

SECURITY_HEADERS: dict[str, str] = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}

DEFAULT_RATE_LIMIT_MAX = 120
DEFAULT_RATE_LIMIT_WINDOW_SECONDS = 60.0
DEFAULT_LATENCY_WINDOW_SIZE = 1000


def _get_rate_limit_max(default: int = DEFAULT_RATE_LIMIT_MAX) -> int:
    raw = os.getenv("RATE_LIMIT_MAX", "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return round(sorted_values[0], 3)
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = int(rank)
    high = min(low + 1, len(sorted_values) - 1)
    weight = rank - low
    return round(sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight, 3)


class LatencyTracker:
    """Thread-safe rolling latency window with request and error counters."""

    def __init__(self, window_size: int = DEFAULT_LATENCY_WINDOW_SIZE) -> None:
        self._lock = threading.Lock()
        self._samples: deque[float] = deque(maxlen=window_size)
        self._request_count = 0
        self._error_count = 0

    def record(self, duration_ms: float, status_code: int) -> None:
        with self._lock:
            self._samples.append(max(duration_ms, 0.0))
            self._request_count += 1
            if status_code >= 400:
                self._error_count += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            ordered = sorted(self._samples)
            request_count = self._request_count
            error_count = self._error_count
            window_size = self._samples.maxlen
        return {
            "request_count": request_count,
            "error_count": error_count,
            "window_size": window_size,
            "p50_ms": _percentile(ordered, 50.0),
            "p95_ms": _percentile(ordered, 95.0),
            "p99_ms": _percentile(ordered, 99.0),
        }


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter keyed by client IP."""

    def __init__(
        self,
        window_seconds: float = DEFAULT_RATE_LIMIT_WINDOW_SECONDS,
        default_limit: int = DEFAULT_RATE_LIMIT_MAX,
    ) -> None:
        self._lock = threading.Lock()
        self._window_seconds = window_seconds
        self._default_limit = default_limit
        self._hits: dict[str, deque[float]] = {}

    def allow(self, client_ip: str) -> tuple[bool, int]:
        limit = _get_rate_limit_max(self._default_limit)
        now = time.monotonic()
        cutoff = now - self._window_seconds
        with self._lock:
            bucket = self._hits.setdefault(client_ip, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= limit:
                retry_after = max(1, int(self._window_seconds - (now - bucket[0])) + 1)
                return False, retry_after
            bucket.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


def _log_request(
    *,
    level: str,
    method: str,
    path: str,
    status: int,
    duration_ms: float,
    request_id: str,
) -> None:
    payload = {
        "timestamp": datetime.now(UTC).isoformat(),
        "level": level,
        "method": method,
        "path": path,
        "status": status,
        "duration_ms": round(duration_ms, 3),
        "request_id": request_id,
    }
    log_method = logger.error if status >= 500 else logger.info
    log_method(json.dumps(payload, separators=(",", ":")))


def _apply_security_headers(response: Response, request_id: str) -> None:
    for header, value in SECURITY_HEADERS.items():
        response.headers.setdefault(header, value)
    response.headers["X-Request-ID"] = request_id


def install_production_middleware(
    app: FastAPI,
    *,
    metrics_path: str = "/metrics",
    rate_limit_default: int = DEFAULT_RATE_LIMIT_MAX,
    rate_limit_window_seconds: float = DEFAULT_RATE_LIMIT_WINDOW_SECONDS,
    latency_window_size: int = DEFAULT_LATENCY_WINDOW_SIZE,
) -> None:
    """Install production hardening middleware, exception handler, and metrics route."""
    tracker = LatencyTracker(window_size=latency_window_size)
    limiter = SlidingWindowRateLimiter(
        window_seconds=rate_limit_window_seconds,
        default_limit=rate_limit_default,
    )
    app.state.latency_tracker = tracker
    app.state.rate_limiter = limiter

    has_gzip = any(m.cls is GZipMiddleware for m in app.user_middleware)
    if not has_gzip:
        app.add_middleware(GZipMiddleware, minimum_size=1024)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        request_id = str(getattr(request.state, "request_id", None) or uuid.uuid4().hex)
        logger.exception("Unhandled exception [request_id=%s]: %s", request_id, type(exc).__name__)
        response = JSONResponse(
            status_code=500,
            content={"error": "Internal server error", "request_id": request_id},
        )
        _apply_security_headers(response, request_id)
        return response

    @app.middleware("http")
    async def production_http_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        incoming_id = request.headers.get("X-Request-ID", "").strip()
        request_id = incoming_id[:128] if incoming_id else uuid.uuid4().hex
        request.state.request_id = request_id

        client_ip = request.client.host if request.client else "unknown"
        start = time.perf_counter()

        allowed, retry_after = limiter.allow(client_ip)
        if not allowed:
            duration_ms = (time.perf_counter() - start) * 1000.0
            response: Response = JSONResponse(
                status_code=429,
                content={"error": "Rate limit exceeded", "request_id": request_id},
                headers={"Retry-After": str(retry_after)},
            )
            _apply_security_headers(response, request_id)
            tracker.record(duration_ms, 429)
            _log_request(
                level="WARNING",
                method=request.method,
                path=request.url.path,
                status=429,
                duration_ms=duration_ms,
                request_id=request_id,
            )
            return response

        try:
            response = await call_next(request)
        except Exception as exc:
            duration_ms = (time.perf_counter() - start) * 1000.0
            logger.exception(
                "Unhandled middleware error [request_id=%s]: %s",
                request_id,
                type(exc).__name__,
            )
            response = JSONResponse(
                status_code=500,
                content={"error": "Internal server error", "request_id": request_id},
            )
            _apply_security_headers(response, request_id)
            tracker.record(duration_ms, 500)
            _log_request(
                level="ERROR",
                method=request.method,
                path=request.url.path,
                status=500,
                duration_ms=duration_ms,
                request_id=request_id,
            )
            return response

        duration_ms = (time.perf_counter() - start) * 1000.0
        _apply_security_headers(response, request_id)
        tracker.record(duration_ms, response.status_code)
        _log_request(
            level="ERROR" if response.status_code >= 500 else "INFO",
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            duration_ms=duration_ms,
            request_id=request_id,
        )
        return response

    @app.get(metrics_path, tags=["observability"])
    def runtime_metrics() -> dict[str, Any]:
        return tracker.snapshot()
