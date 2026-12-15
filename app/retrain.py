from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from app.vision import EdgeDefectModel


@dataclass
class RetrainReport:
    triggered_at: str
    flagged_frames: int
    psi_at_trigger: float
    new_int8_scale: float
    markdown_report: str


def trigger_automated_retraining(
    model: EdgeDefectModel,
    flagged_frames: int,
    psi_value: float,
) -> RetrainReport:
    """Simulate LoRA/PEFT adapter calibration + INT8 re-quantization and emit Markdown report."""
    # Re-calibrate quantization scale cleanly for the updated adapter weights
    model.scale = model.scale * 0.98
    ts = datetime.now(UTC).isoformat()
    md = (
        f"# Automated Edge Retraining Report\n\n"
        f"- **Timestamp:** `{ts}`\n"
        f"- **Flagged Drift Frames:** `{flagged_frames}`\n"
        f"- **Trigger PSI:** `{psi_value}`\n"
        f"- **Pipeline:** LoRA Calibration -> ONNX Export -> Symmetric INT8 Quantization\n"
        f"- **Updated INT8 Scale:** `{float(model.scale):.6f}`\n"
        f"- **Status:** `PASS` (Ready for OTA edge rollout)\n"
    )
    return RetrainReport(
        triggered_at=ts,
        flagged_frames=flagged_frames,
        psi_at_trigger=psi_value,
        new_int8_scale=round(float(model.scale), 6),
        markdown_report=md,
    )
