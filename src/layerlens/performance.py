from __future__ import annotations

import time
from typing import Any

import torch


class PerformanceTracker:
    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self.step_times_ms: list[float] = []
        self._start_time: float | None = None
        self.cuda_peak_memory_bytes: int | None = None

    def start_step(self) -> None:
        self._start_time = time.perf_counter()

    def stop_step(self) -> float | None:
        if self._start_time is None:
            return None
        elapsed_ms = (time.perf_counter() - self._start_time) * 1000.0
        self._start_time = None
        self.step_times_ms.append(elapsed_ms)
        if torch.cuda.is_available() and self.device.startswith("cuda"):
            peak = int(torch.cuda.max_memory_allocated())
            if self.cuda_peak_memory_bytes is None or peak > self.cuda_peak_memory_bytes:
                self.cuda_peak_memory_bytes = peak
        return elapsed_ms

    def summary(self) -> dict[str, Any]:
        if not self.step_times_ms:
            return {
                "steps_timed": 0,
                "mean_step_ms": None,
                "min_step_ms": None,
                "max_step_ms": None,
                "total_ms": 0.0,
                "cuda_peak_memory_bytes": self.cuda_peak_memory_bytes,
                "timing_note": (
                    "Model-level wall-clock timing includes hook overhead and is not "
                    "valid per-layer GPU kernel timing under asynchronous CUDA execution."
                ),
            }
        total = sum(self.step_times_ms)
        return {
            "steps_timed": len(self.step_times_ms),
            "mean_step_ms": total / len(self.step_times_ms),
            "min_step_ms": min(self.step_times_ms),
            "max_step_ms": max(self.step_times_ms),
            "total_ms": total,
            "cuda_peak_memory_bytes": self.cuda_peak_memory_bytes,
            "timing_note": (
                "Model-level wall-clock timing includes hook overhead and is not "
                "valid per-layer GPU kernel timing under asynchronous CUDA execution."
            ),
        }
