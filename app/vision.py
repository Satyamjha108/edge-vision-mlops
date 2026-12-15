from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np


@dataclass
class DetectionBox:
    label: str
    confidence: float
    x: int
    y: int
    w: int
    h: int


@dataclass
class FrameInferenceResult:
    boxes: list[DetectionBox]
    confidence: float
    latency_ms: float
    precision: str


class EdgeDefectModel:
    """Lightweight FP32 & symmetric INT8 quantized linear/patch vision classifier."""

    def __init__(self, feature_dim: int = 256, num_classes: int = 3, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.weights_fp32 = rng.normal(0.0, 0.25, size=(feature_dim, num_classes)).astype(np.float32)
        self.bias_fp32 = np.zeros(num_classes, dtype=np.float32)

        max_abs = float(np.max(np.abs(self.weights_fp32))) or 1.0
        self.scale = np.float32(max_abs / 127.0)
        self.weights_int8 = np.clip(np.round(self.weights_fp32 / self.scale), -127, 127).astype(np.int8)
        self.labels = ["normal", "scratch", "dent"]

    def _softmax(self, logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits)
        exp = np.exp(shifted)
        return exp / np.sum(exp)

    def infer_features(self, features: np.ndarray, *, precision: str = "int8") -> FrameInferenceResult:
        t0 = time.perf_counter()
        x = np.asarray(features, dtype=np.float32).reshape(-1)
        if precision == "fp32":
            logits = x @ self.weights_fp32 + self.bias_fp32
        else:
            w_dequant = self.weights_int8.astype(np.float32) * self.scale
            logits = x @ w_dequant + self.bias_fp32

        probs = self._softmax(logits)
        cls_idx = int(np.argmax(probs))
        conf = float(probs[cls_idx])
        label = self.labels[cls_idx]
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 4)

        boxes = (
            [DetectionBox(label=label, confidence=round(conf, 4), x=32, y=28, w=96, h=72)]
            if label != "normal"
            else []
        )
        return FrameInferenceResult(boxes=boxes, confidence=round(conf, 4), latency_ms=elapsed_ms, precision=precision)


def benchmark_fp32_vs_int8(num_frames: int = 300, feature_dim: int = 256) -> dict:
    """Benchmark FP32 vs INT8 latency, throughput, memory footprint, and top-1 agreement."""
    model = EdgeDefectModel(feature_dim=feature_dim)
    rng = np.random.default_rng(7)
    frames = rng.normal(0.0, 1.0, size=(num_frames, feature_dim)).astype(np.float32)

    fp32_latencies: list[float] = []
    int8_latencies: list[float] = []
    agreements = 0

    for f in frames:
        r_fp32 = model.infer_features(f, precision="fp32")
        r_int8 = model.infer_features(f, precision="int8")
        fp32_latencies.append(r_fp32.latency_ms)
        int8_latencies.append(r_int8.latency_ms)
        l_fp32 = r_fp32.boxes[0].label if r_fp32.boxes else "normal"
        l_int8 = r_int8.boxes[0].label if r_int8.boxes else "normal"
        if l_fp32 == l_int8:
            agreements += 1

    fp32_mem_kb = round(model.weights_fp32.nbytes / 1024, 3)
    int8_mem_kb = round(model.weights_int8.nbytes / 1024, 3)
    mem_reduction_pct = round((1.0 - (int8_mem_kb / fp32_mem_kb)) * 100, 1)

    def _stats(vals: list[float]) -> dict:
        arr = np.array(vals)
        mean_ms = float(np.mean(arr)) or 0.001
        return {
            "p50_ms": round(float(np.percentile(arr, 50)), 4),
            "p95_ms": round(float(np.percentile(arr, 95)), 4),
            "p99_ms": round(float(np.percentile(arr, 99)), 4),
            "fps": round(1000.0 / mean_ms, 1),
        }

    return {
        "num_frames": num_frames,
        "fp32_memory_kb": fp32_mem_kb,
        "int8_memory_kb": int8_mem_kb,
        "memory_reduction_pct": mem_reduction_pct,
        "top1_agreement_pct": round((agreements / num_frames) * 100, 2),
        "fp32": _stats(fp32_latencies),
        "int8": _stats(int8_latencies),
    }
