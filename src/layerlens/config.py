from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def _require_int_at_least(name: str, value: Any, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _require_finite(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


@dataclass
class RuleThresholds:
    zero_tolerance: float = 0.0
    activation_low_std: float = 1e-6
    activation_high_zero_fraction: float = 0.95
    activation_high_abs_max: float = 1e4
    grad_low_norm: float = 1e-7
    grad_high_norm: float = 1e3
    grad_to_weight_low: float = 1e-6
    grad_to_weight_high: float = 1.0
    persistence_steps: int = 2
    eps: float = 1e-12

    def __post_init__(self) -> None:
        if _require_finite("zero_tolerance", self.zero_tolerance) < 0:
            raise ValueError("zero_tolerance must be >= 0")
        if _require_finite("activation_low_std", self.activation_low_std) < 0:
            raise ValueError("activation_low_std must be >= 0")
        zero_frac = _require_finite(
            "activation_high_zero_fraction", self.activation_high_zero_fraction
        )
        if not 0.0 <= zero_frac <= 1.0:
            raise ValueError("activation_high_zero_fraction must be between 0 and 1")
        if _require_finite("activation_high_abs_max", self.activation_high_abs_max) <= 0:
            raise ValueError("activation_high_abs_max must be > 0")
        grad_low = _require_finite("grad_low_norm", self.grad_low_norm)
        grad_high = _require_finite("grad_high_norm", self.grad_high_norm)
        if grad_low < 0 or grad_high <= grad_low:
            raise ValueError("grad_low_norm must be >= 0 and < grad_high_norm")
        ratio_low = _require_finite("grad_to_weight_low", self.grad_to_weight_low)
        ratio_high = _require_finite("grad_to_weight_high", self.grad_to_weight_high)
        if ratio_low < 0 or ratio_high <= ratio_low:
            raise ValueError("grad_to_weight_low must be >= 0 and < grad_to_weight_high")
        _require_int_at_least("persistence_steps", self.persistence_steps, 1)
        if _require_finite("eps", self.eps) <= 0:
            raise ValueError("eps must be > 0")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LayerLensConfig:
    output_dir: str | Path = "layerlens_report"
    run_name: str = "run"
    max_batches: int = 10
    sample_every_n_steps: int = 1
    collect_gradients: bool = True
    collect_parameters: bool = True
    track_parameter_updates: bool = False
    leaf_only: bool = True
    include_plots: bool = True
    thresholds: RuleThresholds = field(default_factory=RuleThresholds)

    def __post_init__(self) -> None:
        if not isinstance(self.output_dir, (str, Path)):
            raise TypeError("output_dir must be a string or Path")
        if isinstance(self.output_dir, str) and not self.output_dir.strip():
            raise ValueError("output_dir must not be empty")
        self.output_dir = Path(self.output_dir)
        if not isinstance(self.run_name, str) or not self.run_name.strip():
            raise ValueError("run_name must be a non-empty string")
        _require_int_at_least("max_batches", self.max_batches, 1)
        _require_int_at_least("sample_every_n_steps", self.sample_every_n_steps, 1)
        if not isinstance(self.thresholds, RuleThresholds):
            raise TypeError("thresholds must be a RuleThresholds instance")

    def should_sample_step(self, step: int, recorded_batches: int) -> bool:
        _require_int_at_least("step", step, 0)
        _require_int_at_least("recorded_batches", recorded_batches, 0)
        if recorded_batches >= self.max_batches:
            return False
        return step % self.sample_every_n_steps == 0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["output_dir"] = str(self.output_dir)
        return data
