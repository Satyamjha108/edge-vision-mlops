from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.drift import StreamGuardWatchdog
from app.main import app
from app.retrain import trigger_automated_retraining
from app.vision import EdgeDefectModel, benchmark_fp32_vs_int8
from scripts.generate_benchmarks import generate_benchmarks_markdown


def test_fp32_vs_int8_profiler_and_benchmarks_md(tmp_path: Path):
    stats = benchmark_fp32_vs_int8(num_frames=100, feature_dim=256)
    assert stats["memory_reduction_pct"] == 75.0
    assert stats["top1_agreement_pct"] >= 90.0

    out = tmp_path / "BENCHMARKS.md"
    md = generate_benchmarks_markdown(out)
    assert out.exists()
    assert "| INT8 |" in md
    assert "75.0%" in md


def test_simulated_drift_triggers_adwin_psi_and_retraining():
    model = EdgeDefectModel()
    watchdog = StreamGuardWatchdog()

    # Feed in-distribution high-confidence frames first
    for v in watchdog.baseline[:18]:
        status = watchdog.observe(v)
    assert status.drift_detected is False

    # Inject shifted low-confidence frames to trigger ADWIN + PSI
    triggered = None
    for _ in range(25):
        status = watchdog.observe(0.32)
        if status.drift_detected and triggered is None:
            triggered = trigger_automated_retraining(model, flagged_frames=25, psi_value=status.psi)

    assert status.drift_detected is True
    assert triggered is not None
    assert "PASS" in triggered.markdown_report


def test_api_infer_metrics_and_websocket_stream():
    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200

    infer = client.post("/api/v1/infer", json={"features": [0.2] * 256, "precision": "int8"})
    assert infer.status_code == 200
    assert infer.json()["precision"] == "int8"

    with client.websocket_connect("/ws/stream") as ws:
        ws.send_json({"features": [0.15] * 256, "precision": "int8"})
        msg = ws.receive_json()
        assert "fps" in msg
        assert "drift" in msg

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert "edge_vision_frames_total" in metrics.text
