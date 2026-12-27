# Security Policy

## Reporting a Vulnerability

Please report security vulnerabilities in **Edge Vision MLOps** privately through GitHub Security Advisories rather than opening a public issue. Include reproduction steps, affected endpoints (HTTP or WebSocket), and impact details.

## Implemented Controls

- **HTTP Security Headers**: `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, and `Permissions-Policy: camera=(), microphone=(), geolocation=()`.
- **Request Tracing**: `X-Request-ID` propagation and generation across HTTP responses and structured JSON logs.
- **Rate Limiting**: Per-IP sliding-window throttling configurable via `RATE_LIMIT_MAX` (default `120` requests/minute) returning HTTP `429` with `Retry-After`.
- **Safe Error Handling**: Unhandled HTTP exceptions return sanitized JSON (`{"error", "request_id"}`) without leaking stack traces.
- **Input Validation**: Strict Pydantic models enforce fixed feature length (`256`), allowed precision (`fp32`/`int8`), and minimum drift-simulation window size (`15`).

## Out of Scope / Recommended for Production

- Add authentication and origin checks on `/ws/stream` and HTTP inference endpoints behind a TLS-terminating reverse proxy.
- Enforce per-frame payload size limits and WebSocket rate throttling.
- Run dependency auditing (`pip-audit`, `npm audit`) in deployment pipelines.
