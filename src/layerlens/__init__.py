from layerlens.activations import compute_activation_record, format_activation_table
from layerlens.architecture import (
    ArchitectureSummary,
    describe_shapes,
    extract_tensors,
    inspect_architecture,
)
from layerlens.auditor import LayerLens
from layerlens.config import LayerLensConfig, RuleThresholds
from layerlens.diagnostics import compute_overall_status, evaluate_diagnostics
from layerlens.gradients import (
    collect_parameter_gradient_records,
    compute_output_gradient_record,
    format_gradient_table,
)
from layerlens.hooks import HookManager
from layerlens.parameters import collect_parameter_records, format_parameter_table
from layerlens.performance import PerformanceTracker
from layerlens.reporting import write_reports
from layerlens.schemas import DiagnosticStatus, SCHEMA_VERSION

__version__ = "0.1.0"

__all__ = [
    "ArchitectureSummary",
    "DiagnosticStatus",
    "HookManager",
    "LayerLens",
    "LayerLensConfig",
    "PerformanceTracker",
    "RuleThresholds",
    "SCHEMA_VERSION",
    "__version__",
    "collect_parameter_gradient_records",
    "collect_parameter_records",
    "compute_activation_record",
    "compute_output_gradient_record",
    "compute_overall_status",
    "describe_shapes",
    "evaluate_diagnostics",
    "extract_tensors",
    "format_activation_table",
    "format_gradient_table",
    "format_parameter_table",
    "inspect_architecture",
    "write_reports",
]
