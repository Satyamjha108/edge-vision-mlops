from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np


def compute_psi(expected: list[float], actual: list[float], bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between baseline and live distributions."""
    if not expected or not actual:
        return 0.0
    exp_arr = np.asarray(expected, dtype=np.float64)
    act_arr = np.asarray(actual, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)

    exp_counts, _ = np.histogram(exp_arr, bins=edges)
    act_counts, _ = np.histogram(act_arr, bins=edges)

    eps = 1e-4
    exp_pct = np.clip(exp_counts / max(1, len(exp_arr)), eps, 1.0)
    act_pct = np.clip(act_counts / max(1, len(act_arr)), eps, 1.0)

    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(psi, 4)


class ADWINDetector:
    """Lightweight Adaptive Windowing (ADWIN) concept-drift detector over bounded streams."""

    def __init__(self, delta: float = 0.002, max_window: int = 200, min_subwindow: int = 15) -> None:
        self.delta = delta
        self.max_window = max_window
        self.min_subwindow = min_subwindow
        self.window: deque[float] = deque(maxlen=max_window)

    def update(self, value: float) -> bool:
        """Add observation and return True if a statistically significant mean shift is detected."""
        self.window.append(float(value))
        n = len(self.window)
        if n < self.min_subwindow * 2:
            return False

        arr = list(self.window)
        for split in range(self.min_subwindow, n - self.min_subwindow + 1):
            w0 = arr[:split]
            w1 = arr[split:]
            mean_diff = abs((sum(w0) / len(w0)) - (sum(w1) / len(w1)))
            m_harm = 1.0 / (1.0 / len(w0) + 1.0 / len(w1))
            eps_cut = math.sqrt((1.0 / (2.0 * m_harm)) * math.log(4.0 * n / self.delta))
            if mean_diff >= eps_cut:
                # Drop older subwindow after drift detection
                self.window = deque(w1, maxlen=self.max_window)
                return True
        return False


@dataclass
class DriftStatus:
    psi: float
    adwin_triggered: bool
    drift_detected: bool
    window_size: int


class StreamGuardWatchdog:
    """Monitors edge confidence distributions in real time via PSI + ADWIN."""

    def __init__(self, baseline_confidences: list[float] | None = None, psi_threshold: float = 0.25) -> None:
        self.psi_threshold = psi_threshold
        self.baseline = baseline_confidences or [0.92, 0.90, 0.88, 0.94, 0.91, 0.89, 0.93, 0.95] * 4
        self.live_window: deque[float] = deque(maxlen=100)
        self.adwin = ADWINDetector()

    def observe(self, confidence: float) -> DriftStatus:
        self.live_window.append(confidence)
        adwin_hit = self.adwin.update(confidence)
        psi = compute_psi(self.baseline, list(self.live_window)) if len(self.live_window) >= 10 else 0.0
        drift = adwin_hit or (psi >= self.psi_threshold)
        return DriftStatus(
            psi=psi,
            adwin_triggered=adwin_hit,
            drift_detected=drift,
            window_size=len(self.live_window),
        )
