from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import platform
from typing import Any

import torch
import torch.nn as nn

from layerlens.activations import compute_activation_record
from layerlens.architecture import ArchitectureSummary, inspect_architecture
from layerlens.config import LayerLensConfig, RuleThresholds
from layerlens.diagnostics import compute_overall_status, evaluate_diagnostics
from layerlens.gradients import (
    collect_parameter_gradient_records,
    compute_output_gradient_record,
)
from layerlens.hooks import HookManager
from layerlens.parameters import collect_parameter_records
from layerlens.performance import PerformanceTracker
from layerlens.reporting import write_reports
from layerlens.schemas import (
    ActivationRecord,
    DiagnosticFinding,
    DiagnosticStatus,
    GradientRecord,
    ParameterRecord,
    RunMetadata,
    SCHEMA_VERSION,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _detect_device(model: nn.Module) -> str:
    for param in model.parameters():
        return str(param.device)
    for buffer in model.buffers():
        return str(buffer.device)
    return "cpu"


class LayerLens:
    def __init__(
        self,
        model: nn.Module,
        output_dir: str | Path = "layerlens_report",
        run_name: str = "run",
        max_batches: int = 10,
        sample_every_n_steps: int = 1,
        collect_gradients: bool = True,
        collect_parameters: bool = True,
        track_parameter_updates: bool = False,
        leaf_only: bool = True,
        include_plots: bool = True,
        thresholds: RuleThresholds | None = None,
        config: LayerLensConfig | None = None,
    ) -> None:
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module")

        self.model = model
        self.config = (
            config
            if config is not None
            else LayerLensConfig(
                output_dir=output_dir,
                run_name=run_name,
                max_batches=max_batches,
                sample_every_n_steps=sample_every_n_steps,
                collect_gradients=collect_gradients,
                collect_parameters=collect_parameters,
                track_parameter_updates=track_parameter_updates,
                leaf_only=leaf_only,
                include_plots=include_plots,
                thresholds=thresholds if thresholds is not None else RuleThresholds(),
            )
        )

        self.architecture: ArchitectureSummary = inspect_architecture(
            model, leaf_only=self.config.leaf_only
        )
        self.activations: list[ActivationRecord] = []
        self.gradients: list[GradientRecord] = []
        self.parameters: list[ParameterRecord] = []
        self.findings: list[DiagnosticFinding] = []
        self.step_history: list[dict[str, Any]] = []
        self.report_paths: dict[str, Path] = {}
        self.overall_status: DiagnosticStatus = DiagnosticStatus.UNAVAILABLE
        self.errors: list[str] = []

        self._device = _detect_device(model)
        self._perf = PerformanceTracker(device=self._device)
        self._prev_snapshots: dict[int, torch.Tensor] | None = None
        self._recorded_batches = 0
        self._current_step = 0
        self._current_step_active = False
        self._attached = False
        self._closed = False
        self._run_status = "COMPLETED"
        self._started_at: str | None = None
        self._finished_at: str | None = None

        self._hooks = HookManager(
            model=self.model,
            module_names=[m.name for m in self.architecture.modules],
            on_forward=self._on_forward,
            on_output_grad=self._on_output_grad if self.config.collect_gradients else None,
        )

    def _on_forward(
        self,
        step: int,
        module_name: str,
        module_type: str,
        invocation_index: int,
        _inputs: Any,
        _output: Any,
        tensors: list[tuple[str, torch.Tensor]],
    ) -> None:
        try:
            for path, tensor in tensors:
                self.activations.append(
                    compute_activation_record(
                        step=step,
                        module_name=module_name,
                        module_type=module_type,
                        invocation_index=invocation_index,
                        tensor_path=path,
                        tensor=tensor,
                        zero_tolerance=self.config.thresholds.zero_tolerance,
                    )
                )
        except Exception as exc:
            self.errors.append(f"forward hook error at {module_name} (step {step}): {exc}")

    def _on_output_grad(
        self,
        step: int,
        module_name: str,
        module_type: str,
        _invocation_index: int,
        tensor_path: str,
        grad: torch.Tensor,
    ) -> None:
        try:
            self.gradients.append(
                compute_output_gradient_record(
                    step=step,
                    module_name=module_name,
                    module_type=module_type,
                    tensor_path=tensor_path,
                    grad=grad,
                    zero_tolerance=self.config.thresholds.zero_tolerance,
                )
            )
        except Exception as exc:
            self.errors.append(f"gradient hook error at {module_name}:{tensor_path} (step {step}): {exc}")

    def attach(self) -> LayerLens:
        if self._attached:
            raise RuntimeError("LayerLens is already attached")
        if self._closed:
            raise RuntimeError("LayerLens instance is already closed")
        self._started_at = _utc_now()
        self._current_step = 0
        self._current_step_active = self.config.should_sample_step(0, 0)
        self._hooks.set_step(0, active=self._current_step_active)
        self._hooks.attach()
        self._attached = True
        self._perf.start_step()
        return self

    def record_step(self, step: int, loss: float | None = None) -> None:
        if not self._attached:
            raise RuntimeError("LayerLens must be attached before calling record_step")

        self._perf.stop_step()
        if self._current_step_active:
            try:
                self.gradients.extend(
                    collect_parameter_gradient_records(
                        step=step,
                        model=self.model,
                        eps=self.config.thresholds.eps,
                        zero_tolerance=self.config.thresholds.zero_tolerance,
                        collect_gradients=self.config.collect_gradients,
                    )
                )
                if self.config.collect_parameters:
                    step_params, next_snaps = collect_parameter_records(
                        step=step,
                        model=self.model,
                        eps=self.config.thresholds.eps,
                        collect_gradients=self.config.collect_gradients,
                        track_updates=self.config.track_parameter_updates,
                        prev_snapshots=self._prev_snapshots,
                    )
                    self.parameters.extend(step_params)
                    if self.config.track_parameter_updates:
                        self._prev_snapshots = next_snaps
            except Exception as exc:
                self.errors.append(f"record_step error (step {step}): {exc}")

            self.step_history.append({"step": step, "loss": loss})
            self._recorded_batches += 1

        next_step = step + 1
        self._current_step = next_step
        self._current_step_active = self.config.should_sample_step(next_step, self._recorded_batches)
        self._hooks.set_step(next_step, active=self._current_step_active)
        self._perf.start_step()

    def close(self) -> dict[str, Path]:
        if self._closed:
            return self.report_paths

        self._closed = True
        if self._attached:
            try:
                self._hooks.detach()
            except Exception as exc:
                self.errors.append(f"hook cleanup error: {exc}")
            self._attached = False

        if self._started_at is None:
            self._started_at = _utc_now()
        self._finished_at = _utc_now()

        for module in self.architecture.modules:
            module.invocation_count = self._hooks.total_invocations.get(module.name, 0)
            module.input_shapes = list(self._hooks.input_shapes.get(module.name, []))
            module.output_shapes = list(self._hooks.output_shapes.get(module.name, []))

        if self.errors and self._run_status == "COMPLETED":
            self._run_status = "COMPLETED_WITH_ERRORS"

        self.findings = evaluate_diagnostics(
            architecture=self.architecture,
            activations=self.activations,
            gradients=self.gradients,
            parameters=self.parameters,
            thresholds=self.config.thresholds,
            errors=self.errors,
        )
        has_measurements = bool(self.activations or self.gradients or self.parameters)
        self.overall_status = compute_overall_status(self.findings, has_measurements)

        metadata = RunMetadata(
            schema_version=SCHEMA_VERSION,
            package_version="0.1.0",
            run_name=self.config.run_name,
            started_at=self._started_at,
            finished_at=self._finished_at,
            python_version=platform.python_version(),
            torch_version=torch.__version__,
            device=self._device,
            cuda_available=torch.cuda.is_available(),
            config=self.config.to_dict(),
            status=self._run_status,
            errors=list(self.errors),
        )

        self.report_paths = write_reports(
            output_dir=self.config.output_dir,
            metadata=metadata,
            overall_status=self.overall_status,
            architecture=self.architecture,
            activations=self.activations,
            gradients=self.gradients,
            parameters=self.parameters,
            findings=self.findings,
            performance=self._perf.summary(),
            step_history=self.step_history,
            include_plots=self.config.include_plots,
        )
        return self.report_paths

    def __enter__(self) -> LayerLens:
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, _tb: Any) -> bool:
        if exc is not None:
            self._run_status = "FAILED"
            self.errors.append(f"{exc_type.__name__}: {exc}")
        self.close()
        return False

    def format_report(self) -> str:
        perf = self._perf.summary()
        mean_ms = f"{perf['mean_step_ms']:.2f} ms" if perf.get("mean_step_ms") is not None else "N/A"
        lines = [
            "=" * 92,
            f"LayerLens Summary | Run: {self.config.run_name} | Status: {self.overall_status.value}",
            f"Model: {self.architecture.model_class} | Params: {self.architecture.total_params:,} "
            f"(trainable: {self.architecture.trainable_params:,}) | Device: {self._device} | "
            f"Avg step: {mean_ms}",
            "=" * 92,
        ]

        latest_act: dict[str, ActivationRecord] = {}
        for rec in self.activations:
            if rec.module_name not in latest_act or rec.step >= latest_act[rec.module_name].step:
                latest_act[rec.module_name] = rec

        latest_grad: dict[str, GradientRecord] = {}
        for rec in self.gradients:
            if rec.source == "output_grad":
                if rec.module_name not in latest_grad or rec.step >= latest_grad[rec.module_name].step:
                    latest_grad[rec.module_name] = rec

        layer_status: dict[str, DiagnosticStatus] = {}
        order = {
            DiagnosticStatus.NORMAL: 0,
            DiagnosticStatus.UNAVAILABLE: 1,
            DiagnosticStatus.INSPECT: 2,
            DiagnosticStatus.CRITICAL: 3,
        }
        for f in self.findings:
            prev = layer_status.get(f.module_name)
            if prev is None or order[f.status] > order[prev]:
                layer_status[f.module_name] = f.status

        header = (
            f"{'Layer':<18} {'Type':<14} {'Params':>8} {'Shape':<18} "
            f"{'Mean':>8} {'Std':>8} {'Zero%':>6} {'Grad L2':>10} {'Status':<11}"
        )
        lines.extend([header, "-" * len(header)])
        for m in self.architecture.modules:
            act = latest_act.get(m.name)
            grad = latest_grad.get(m.name)
            shape = str(act.shape) if act is not None else "-"
            mean = f"{act.mean:.3f}" if act is not None and act.mean is not None else "-"
            std = f"{act.std:.3f}" if act is not None and act.std is not None else "-"
            zero = f"{act.zero_fraction * 100:.1f}%" if act is not None and act.zero_fraction is not None else "-"
            g_l2 = f"{grad.l2_norm:.2e}" if grad is not None and grad.l2_norm is not None else "N/A"
            status = layer_status.get(m.name, act.status if act is not None else DiagnosticStatus.UNAVAILABLE)
            lines.append(
                f"{m.name:<18} {m.module_type:<14} {m.total_params:>8,} {shape:<18} "
                f"{mean:>8} {std:>8} {zero:>6} {g_l2:>10} {status.value:<11}"
            )

        lines.append("")
        if not self.findings:
            lines.append("Issues: None found in sampled steps.")
        else:
            lines.append(f"Issues ({len(self.findings)}):")
            f_header = f"{'Status':<11} {'Layer':<18} {'Check':<24} {'What to look at'}"
            lines.extend([f_header, "-" * len(f_header)])
            for f in self.findings:
                lines.append(
                    f"{f.status.value:<11} {f.module_name:<18} {f.rule_id:<24} {f.suggestion}"
                )

        if self.report_paths:
            lines.extend(["", f"Saved full report to: {self.config.output_dir}"])
        return "\n".join(lines)

    def print_report(self) -> None:
        print(self.format_report())

    def summary(self) -> str:
        counts: dict[str, int] = {}
        for f in self.findings:
            key = f.status.value
            counts[key] = counts.get(key, 0) + 1
        return (
            f"LayerLens[{self.config.run_name}] status={self.overall_status.value} "
            f"findings={counts} output={self.config.output_dir}"
        )
