from __future__ import annotations

from dataclasses import asdict

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from app.drift import StreamGuardWatchdog
from app.production_middleware import install_production_middleware
from app.retrain import trigger_automated_retraining
from app.vision import EdgeDefectModel, benchmark_fp32_vs_int8

app = FastAPI(title="Edge Vision MLOps Platform", version="1.0.0")
install_production_middleware(app, metrics_path="/api/metrics")

model = EdgeDefectModel()
watchdog = StreamGuardWatchdog()

_STATE = {
    "frames_total": 0,
    "retrains_total": 0,
    "last_latency_ms": 0.0,
    "last_psi": 0.0,
    "flagged_frames": 0,
}


class InferRequest(BaseModel):
    features: list[float] = Field(..., min_length=256, max_length=256)
    precision: str = Field(default="int8", pattern="^(fp32|int8)$")


class DriftSimulateRequest(BaseModel):
    confidences: list[float] = Field(..., min_length=15)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "service": "edge-vision-mlops"}


@app.get("/metrics", response_class=PlainTextResponse)
async def metrics() -> str:
    return (
        f"edge_vision_frames_total {_STATE['frames_total']}\n"
        f"edge_vision_latency_ms {_STATE['last_latency_ms']}\n"
        f"edge_vision_psi {_STATE['last_psi']}\n"
        f"edge_vision_retrains_total {_STATE['retrains_total']}\n"
    )


@app.post("/api/v1/infer")
async def infer(payload: InferRequest) -> dict:
    res = model.infer_features(np.array(payload.features, dtype=np.float32), precision=payload.precision)
    drift = watchdog.observe(res.confidence)
    _STATE["frames_total"] += 1
    _STATE["last_latency_ms"] = res.latency_ms
    _STATE["last_psi"] = drift.psi

    retrain_report = None
    if drift.drift_detected:
        _STATE["flagged_frames"] += 1
        _STATE["retrains_total"] += 1
        retrain_report = asdict(trigger_automated_retraining(model, _STATE["flagged_frames"], drift.psi))

    return {
        "precision": res.precision,
        "confidence": res.confidence,
        "latency_ms": res.latency_ms,
        "boxes": [asdict(b) for b in res.boxes],
        "drift": asdict(drift),
        "retrain": retrain_report,
    }


@app.post("/api/v1/drift/simulate")
async def simulate_drift(payload: DriftSimulateRequest) -> dict:
    last_status = None
    triggered = None
    for conf in payload.confidences:
        last_status = watchdog.observe(conf)
        _STATE["frames_total"] += 1
        _STATE["last_psi"] = last_status.psi
        if last_status.drift_detected and triggered is None:
            _STATE["flagged_frames"] += 1
            _STATE["retrains_total"] += 1
            triggered = asdict(trigger_automated_retraining(model, _STATE["flagged_frames"], last_status.psi))
    return {"drift": asdict(last_status) if last_status else None, "retrain": triggered}


@app.get("/api/v1/benchmark")
async def run_benchmark() -> dict:
    return benchmark_fp32_vs_int8()


@app.websocket("/ws/stream")
async def websocket_stream(ws: WebSocket) -> None:
    await ws.accept()
    try:
        while True:
            data = await ws.receive_json()
            features = data.get("features") or [0.1] * 256
            precision = data.get("precision", "int8")
            res = model.infer_features(np.array(features, dtype=np.float32), precision=precision)
            drift = watchdog.observe(res.confidence)
            _STATE["frames_total"] += 1
            _STATE["last_latency_ms"] = res.latency_ms
            _STATE["last_psi"] = drift.psi
            fps = round(1000.0 / max(res.latency_ms, 0.001), 1)
            await ws.send_json(
                {
                    "boxes": [asdict(b) for b in res.boxes],
                    "confidence": res.confidence,
                    "latency_ms": res.latency_ms,
                    "fps": fps,
                    "drift": asdict(drift),
                }
            )
    except WebSocketDisconnect:
        return
