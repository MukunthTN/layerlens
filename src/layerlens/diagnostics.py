from __future__ import annotations

from collections import defaultdict

from layerlens.architecture import ArchitectureSummary
from layerlens.config import RuleThresholds
from layerlens.schemas import (
    ActivationRecord,
    DiagnosticFinding,
    DiagnosticStatus,
    GradientRecord,
    ParameterRecord,
)


def evaluate_diagnostics(
    architecture: ArchitectureSummary,
    activations: list[ActivationRecord],
    gradients: list[GradientRecord],
    parameters: list[ParameterRecord],
    thresholds: RuleThresholds,
    errors: list[str] | None = None,
) -> list[DiagnosticFinding]:
    findings: list[DiagnosticFinding] = []

    for err in errors or []:
        findings.append(
            DiagnosticFinding(
                rule_id="RUN_ERROR",
                status=DiagnosticStatus.CRITICAL,
                module_name="<run>",
                scope="run",
                metric="execution_error",
                observed_value=err,
                threshold="no errors",
                message="Run terminated or encountered an instrumentation error.",
                suggestion="Inspect the error message and partial report artifacts.",
            )
        )

    for module in architecture.modules:
        if module.invocation_count == 0:
            findings.append(
                DiagnosticFinding(
                    rule_id="MODULE_UNINVOKED",
                    status=DiagnosticStatus.UNAVAILABLE,
                    module_name=module.name,
                    scope="module",
                    metric="invocation_count",
                    observed_value=0,
                    threshold=">= 1",
                    message="Module was not invoked during sampled steps.",
                    suggestion="Check whether this module belongs to an unused or conditional branch.",
                )
            )

    low_std_steps: dict[tuple[str, str], list[int]] = defaultdict(list)
    low_std_last: dict[tuple[str, str], float] = {}
    high_zero_steps: dict[tuple[str, str], list[int]] = defaultdict(list)
    high_zero_last: dict[tuple[str, str], float] = {}
    high_abs_seen: set[tuple[str, str]] = set()
    act_nonfinite_seen: set[tuple[str, str]] = set()

    for rec in activations:
        key = (rec.module_name, rec.tensor_path)
        if rec.nan_count > 0 or rec.inf_count > 0:
            if key not in act_nonfinite_seen:
                act_nonfinite_seen.add(key)
                findings.append(
                    DiagnosticFinding(
                        rule_id="ACT_NON_FINITE",
                        status=DiagnosticStatus.CRITICAL,
                        module_name=rec.module_name,
                        scope=rec.tensor_path,
                        metric="nan_inf_count",
                        observed_value={"step": rec.step, "nan": rec.nan_count, "inf": rec.inf_count},
                        threshold=0,
                        message="Non-finite activation values were observed.",
                        suggestion="Check upstream inputs, learning rate, divisions, logs, or normalization layers.",
                    )
                )

        if rec.std is not None and rec.std < thresholds.activation_low_std:
            if rec.step not in low_std_steps[key]:
                low_std_steps[key].append(rec.step)
            low_std_last[key] = rec.std

        if rec.zero_fraction is not None and rec.zero_fraction >= thresholds.activation_high_zero_fraction:
            if rec.step not in high_zero_steps[key]:
                high_zero_steps[key].append(rec.step)
            high_zero_last[key] = rec.zero_fraction

        if rec.min_val is not None and rec.max_val is not None:
            abs_max = max(abs(rec.min_val), abs(rec.max_val))
            if abs_max > thresholds.activation_high_abs_max and key not in high_abs_seen:
                high_abs_seen.add(key)
                findings.append(
                    DiagnosticFinding(
                        rule_id="ACT_HIGH_ABS_MAX",
                        status=DiagnosticStatus.INSPECT,
                        module_name=rec.module_name,
                        scope=rec.tensor_path,
                        metric="abs_max",
                        observed_value={"step": rec.step, "abs_max": abs_max},
                        threshold=thresholds.activation_high_abs_max,
                        message="Activation magnitude exceeded the configured upper threshold.",
                        suggestion="Check input scaling, residual accumulation, or layer normalization.",
                    )
                )

    for (module_name, scope), steps in low_std_steps.items():
        if len(steps) >= thresholds.persistence_steps:
            findings.append(
                DiagnosticFinding(
                    rule_id="ACT_LOW_STD",
                    status=DiagnosticStatus.INSPECT,
                    module_name=module_name,
                    scope=scope,
                    metric="std",
                    observed_value={"last_std": low_std_last[(module_name, scope)], "steps": steps},
                    threshold=f"< {thresholds.activation_low_std} for >= {thresholds.persistence_steps} steps",
                    message="Repeated low-variance activations were observed.",
                    suggestion="Inspect input diversity, bias initialization, and activation saturation.",
                )
            )

    for (module_name, scope), steps in high_zero_steps.items():
        if len(steps) >= thresholds.persistence_steps:
            findings.append(
                DiagnosticFinding(
                    rule_id="ACT_HIGH_ZERO_FRACTION",
                    status=DiagnosticStatus.INSPECT,
                    module_name=module_name,
                    scope=scope,
                    metric="zero_fraction",
                    observed_value={"last_zero_fraction": high_zero_last[(module_name, scope)], "steps": steps},
                    threshold=f">= {thresholds.activation_high_zero_fraction} for >= {thresholds.persistence_steps} steps",
                    message="Repeated high zero fraction was observed.",
                    suggestion="Verify whether high sparsity is expected for this layer (for example ReLU or masking).",
                )
            )

    grad_low_steps: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    grad_low_last: dict[tuple[str, str, str], float] = {}
    grad_high_seen: set[tuple[str, str, str]] = set()
    ratio_low_steps: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    ratio_low_last: dict[tuple[str, str, str], float] = {}
    ratio_high_seen: set[tuple[str, str, str]] = set()
    grad_nonfinite_seen: set[tuple[str, str, str]] = set()
    grad_unavail_seen: set[tuple[str, str, str, str]] = set()

    for rec in gradients:
        key = (rec.module_name, rec.source, rec.target)
        scope = f"{rec.source}:{rec.target}"

        if rec.status == DiagnosticStatus.UNAVAILABLE:
            reason = rec.reason or "gradient unavailable"
            unavail_key = (rec.module_name, rec.source, rec.target, reason)
            if unavail_key not in grad_unavail_seen:
                grad_unavail_seen.add(unavail_key)
                findings.append(
                    DiagnosticFinding(
                        rule_id="GRAD_UNAVAILABLE",
                        status=DiagnosticStatus.UNAVAILABLE,
                        module_name=rec.module_name,
                        scope=scope,
                        metric="gradient",
                        observed_value="UNAVAILABLE",
                        threshold="gradient tensor present",
                        message=f"Gradient observation unavailable: {reason}.",
                        suggestion="Confirm whether this run is forward-only or whether the parameter is frozen or unused.",
                    )
                )
            continue

        if rec.nan_count > 0 or rec.inf_count > 0:
            if key not in grad_nonfinite_seen:
                grad_nonfinite_seen.add(key)
                findings.append(
                    DiagnosticFinding(
                        rule_id="GRAD_NON_FINITE",
                        status=DiagnosticStatus.CRITICAL,
                        module_name=rec.module_name,
                        scope=scope,
                        metric="nan_inf_count",
                        observed_value={"step": rec.step, "nan": rec.nan_count, "inf": rec.inf_count},
                        threshold=0,
                        message="Non-finite gradient values were observed.",
                        suggestion="Inspect loss scaling, exploding activations, and gradient clipping.",
                    )
                )

        if rec.l2_norm is not None:
            if rec.l2_norm < thresholds.grad_low_norm:
                if rec.step not in grad_low_steps[key]:
                    grad_low_steps[key].append(rec.step)
                grad_low_last[key] = rec.l2_norm
            elif rec.l2_norm > thresholds.grad_high_norm and key not in grad_high_seen:
                grad_high_seen.add(key)
                findings.append(
                    DiagnosticFinding(
                        rule_id="GRAD_HIGH_NORM",
                        status=DiagnosticStatus.INSPECT,
                        module_name=rec.module_name,
                        scope=scope,
                        metric="grad_l2_norm",
                        observed_value={"step": rec.step, "grad_l2_norm": rec.l2_norm},
                        threshold=thresholds.grad_high_norm,
                        message="Gradient L2 norm exceeded the configured upper threshold.",
                        suggestion="Review learning rate, loss scale, and whether gradient clipping is needed.",
                    )
                )

        if rec.grad_to_weight_ratio is not None:
            if rec.grad_to_weight_ratio < thresholds.grad_to_weight_low:
                if rec.step not in ratio_low_steps[key]:
                    ratio_low_steps[key].append(rec.step)
                ratio_low_last[key] = rec.grad_to_weight_ratio
            elif rec.grad_to_weight_ratio > thresholds.grad_to_weight_high and key not in ratio_high_seen:
                ratio_high_seen.add(key)
                findings.append(
                    DiagnosticFinding(
                        rule_id="GRAD_TO_WEIGHT_HIGH",
                        status=DiagnosticStatus.INSPECT,
                        module_name=rec.module_name,
                        scope=scope,
                        metric="grad_to_weight_ratio",
                        observed_value={"step": rec.step, "ratio": rec.grad_to_weight_ratio},
                        threshold=thresholds.grad_to_weight_high,
                        message="Gradient-to-weight ratio exceeded the configured upper threshold.",
                        suggestion="Review weight initialization, optimizer step size, and parameter scale.",
                    )
                )

    for (module_name, source, target), steps in grad_low_steps.items():
        if len(steps) >= thresholds.persistence_steps:
            findings.append(
                DiagnosticFinding(
                    rule_id="GRAD_LOW_NORM",
                    status=DiagnosticStatus.INSPECT,
                    module_name=module_name,
                    scope=f"{source}:{target}",
                    metric="grad_l2_norm",
                    observed_value={"last_l2": grad_low_last[(module_name, source, target)], "steps": steps},
                    threshold=f"< {thresholds.grad_low_norm} for >= {thresholds.persistence_steps} steps",
                    message="Persistently small gradient norms were observed.",
                    suggestion="Compare with peer layers, activations, and loss scaling to check if weak flow is expected.",
                )
            )

    for (module_name, source, target), steps in ratio_low_steps.items():
        if len(steps) >= thresholds.persistence_steps:
            findings.append(
                DiagnosticFinding(
                    rule_id="GRAD_TO_WEIGHT_LOW",
                    status=DiagnosticStatus.INSPECT,
                    module_name=module_name,
                    scope=f"{source}:{target}",
                    metric="grad_to_weight_ratio",
                    observed_value={"last_ratio": ratio_low_last[(module_name, source, target)], "steps": steps},
                    threshold=f"< {thresholds.grad_to_weight_low} for >= {thresholds.persistence_steps} steps",
                    message="Persistently small gradient-to-weight ratio was observed.",
                    suggestion="Interpret alongside optimizer state and learning rate rather than in isolation.",
                )
            )

    param_nonfinite_seen: set[tuple[str, str]] = set()
    for rec in parameters:
        key = (rec.module_name, rec.param_name)
        if (rec.nan_count > 0 or rec.inf_count > 0) and key not in param_nonfinite_seen:
            param_nonfinite_seen.add(key)
            findings.append(
                DiagnosticFinding(
                    rule_id="PARAM_NON_FINITE",
                    status=DiagnosticStatus.CRITICAL,
                    module_name=rec.module_name,
                    scope=rec.param_name,
                    metric="nan_inf_count",
                    observed_value={"step": rec.step, "nan": rec.nan_count, "inf": rec.inf_count},
                    threshold=0,
                    message="Non-finite parameter values were observed.",
                    suggestion="Check optimizer updates, gradient overflow, and checkpoint loading.",
                )
            )

    return findings


def compute_overall_status(findings: list[DiagnosticFinding], has_measurements: bool) -> DiagnosticStatus:
    statuses = {f.status for f in findings}
    if DiagnosticStatus.CRITICAL in statuses:
        return DiagnosticStatus.CRITICAL
    if DiagnosticStatus.INSPECT in statuses:
        return DiagnosticStatus.INSPECT
    if not has_measurements:
        return DiagnosticStatus.UNAVAILABLE
    return DiagnosticStatus.NORMAL
