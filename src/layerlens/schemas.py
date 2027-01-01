from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

SCHEMA_VERSION = "0.1.0"


class DiagnosticStatus(str, Enum):
    NORMAL = "NORMAL"
    INSPECT = "INSPECT"
    CRITICAL = "CRITICAL"
    UNAVAILABLE = "UNAVAILABLE"


@dataclass
class ModuleInfo:
    name: str
    module_type: str
    parent: str
    is_leaf: bool
    depth: int
    total_params: int
    trainable_params: int
    shared_params: int
    dtypes: list[str] = field(default_factory=list)
    devices: list[str] = field(default_factory=list)
    input_shapes: list[str] = field(default_factory=list)
    output_shapes: list[str] = field(default_factory=list)
    invocation_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ActivationRecord:
    step: int
    module_name: str
    module_type: str
    invocation_index: int
    tensor_path: str
    shape: list[int]
    dtype: str
    numel: int
    status: DiagnosticStatus
    mean: float | None = None
    std: float | None = None
    min_val: float | None = None
    max_val: float | None = None
    l1_norm: float | None = None
    l2_norm: float | None = None
    zero_fraction: float | None = None
    nan_count: int = 0
    inf_count: int = 0
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        return data


@dataclass
class GradientRecord:
    step: int
    module_name: str
    module_type: str
    source: str
    target: str
    status: DiagnosticStatus
    shape: list[int] | None = None
    dtype: str | None = None
    l2_norm: float | None = None
    mean: float | None = None
    std: float | None = None
    zero_fraction: float | None = None
    grad_to_weight_ratio: float | None = None
    nan_count: int = 0
    inf_count: int = 0
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        return data


@dataclass
class ParameterRecord:
    step: int
    module_name: str
    param_name: str
    requires_grad: bool
    is_shared: bool
    shape: list[int]
    dtype: str
    device: str
    status: DiagnosticStatus
    l2_norm: float | None = None
    mean: float | None = None
    std: float | None = None
    min_val: float | None = None
    max_val: float | None = None
    nan_count: int = 0
    inf_count: int = 0
    grad_l2_norm: float | None = None
    grad_to_weight_ratio: float | None = None
    update_l2_norm: float | None = None
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        return data


@dataclass
class DiagnosticFinding:
    rule_id: str
    status: DiagnosticStatus
    module_name: str
    scope: str
    metric: str
    observed_value: Any
    threshold: Any
    message: str
    suggestion: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        return data


@dataclass
class RunMetadata:
    schema_version: str
    package_version: str
    run_name: str
    started_at: str
    finished_at: str | None
    python_version: str
    torch_version: str
    device: str
    cuda_available: bool
    config: dict[str, Any]
    status: str = "COMPLETED"
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
