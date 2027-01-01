from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from layerlens.architecture import ArchitectureSummary
from layerlens.schemas import (
    ActivationRecord,
    DiagnosticFinding,
    DiagnosticStatus,
    GradientRecord,
    ParameterRecord,
    RunMetadata,
)

ACTIVATION_FIELDS = [
    "step",
    "module_name",
    "module_type",
    "invocation_index",
    "tensor_path",
    "shape",
    "dtype",
    "numel",
    "status",
    "mean",
    "std",
    "min_val",
    "max_val",
    "l1_norm",
    "l2_norm",
    "zero_fraction",
    "nan_count",
    "inf_count",
    "reason",
]

GRADIENT_FIELDS = [
    "step",
    "module_name",
    "module_type",
    "source",
    "target",
    "status",
    "shape",
    "dtype",
    "l2_norm",
    "mean",
    "std",
    "zero_fraction",
    "grad_to_weight_ratio",
    "nan_count",
    "inf_count",
    "reason",
]

PARAMETER_FIELDS = [
    "step",
    "module_name",
    "param_name",
    "requires_grad",
    "is_shared",
    "shape",
    "dtype",
    "device",
    "status",
    "l2_norm",
    "mean",
    "std",
    "min_val",
    "max_val",
    "nan_count",
    "inf_count",
    "grad_l2_norm",
    "grad_to_weight_ratio",
    "update_l2_norm",
    "reason",
]


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            serialized = {}
            for key in fieldnames:
                value = row.get(key)
                if value is None:
                    serialized[key] = ""
                elif isinstance(value, (list, dict)):
                    serialized[key] = json.dumps(value)
                else:
                    serialized[key] = value
            writer.writerow(serialized)


def _generate_plots(
    plots_dir: Path,
    activations: list[ActivationRecord],
    gradients: list[GradientRecord],
    parameters: list[ParameterRecord],
) -> tuple[list[Path], str | None]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        return [], f"matplotlib unavailable: {exc}"

    plots_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    def save_bar(filename: str, title: str, ylabel: str, values: dict[str, list[float]], log_y: bool = False) -> None:
        if not values:
            return
        labels = list(values.keys())
        means = [sum(v) / len(v) for v in values.values()]
        if log_y and any(m <= 0 for m in means):
            log_y = False
        fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.65), 4))
        ax.bar(range(len(labels)), means)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        if log_y:
            ax.set_yscale("log")
        fig.tight_layout()
        out_path = plots_dir / filename
        fig.savefig(out_path, dpi=120)
        plt.close(fig)
        created.append(out_path)

    act_l2: dict[str, list[float]] = defaultdict(list)
    act_zero: dict[str, list[float]] = defaultdict(list)
    for rec in activations:
        label = rec.module_name if rec.tensor_path == "out" else f"{rec.module_name}:{rec.tensor_path}"
        if rec.l2_norm is not None:
            act_l2[label].append(rec.l2_norm)
        if rec.zero_fraction is not None:
            act_zero[label].append(rec.zero_fraction)

    grad_l2: dict[str, list[float]] = defaultdict(list)
    for rec in gradients:
        if rec.l2_norm is not None:
            label = f"{rec.module_name}:{rec.target}"
            grad_l2[label].append(rec.l2_norm)

    param_l2: dict[str, list[float]] = defaultdict(list)
    for rec in parameters:
        if rec.l2_norm is not None and not rec.is_shared:
            label = f"{rec.module_name}:{rec.param_name}"
            param_l2[label].append(rec.l2_norm)

    save_bar("activation_l2.png", "Mean Activation L2 Norm", "L2 norm", act_l2)
    save_bar("activation_zero_fraction.png", "Mean Activation Zero Fraction", "Zero fraction", act_zero)
    save_bar("gradient_l2.png", "Mean Gradient L2 Norm", "Gradient L2 norm", grad_l2, log_y=True)
    save_bar("parameter_l2.png", "Mean Parameter L2 Norm", "Weight/bias L2 norm", param_l2)

    return created, None


def _fmt(value: float | None, sci: bool = False) -> str:
    if value is None:
        return "UNAVAILABLE"
    return f"{value:.4e}" if sci else f"{value:.4f}"


def _build_markdown(
    metadata: RunMetadata,
    overall_status: DiagnosticStatus,
    architecture: ArchitectureSummary,
    activations: list[ActivationRecord],
    gradients: list[GradientRecord],
    parameters: list[ParameterRecord],
    findings: list[DiagnosticFinding],
    performance: dict[str, Any],
    step_history: list[dict[str, Any]],
    plot_paths: list[Path],
    plot_note: str | None,
) -> str:
    counts = Counter(f.status.value for f in findings)
    lines = [
        f"# LayerLens Diagnostic Report — `{metadata.run_name}`",
        "",
        f"**Overall Status:** `{overall_status.value}`  ",
        f"**Run Status:** `{metadata.status}`  ",
        f"**Schema Version:** `{metadata.schema_version}` | **Package Version:** `{metadata.package_version}`  ",
        f"**Python:** `{metadata.python_version}` | **PyTorch:** `{metadata.torch_version}` | **Device:** `{metadata.device}`  ",
        f"**Started:** `{metadata.started_at}` | **Finished:** `{metadata.finished_at or 'N/A'}`  ",
        "",
        "## Disclaimer",
        "",
        "LayerLens makes internal computation observable. A diagnostic flag indicates a pattern worth investigating, not proof of a model defect or scientific validity.",
        "",
        "## Finding Counts",
        "",
        "| Status | Count |",
        "| :--- | ---: |",
        f"| CRITICAL | {counts.get('CRITICAL', 0)} |",
        f"| INSPECT | {counts.get('INSPECT', 0)} |",
        f"| UNAVAILABLE | {counts.get('UNAVAILABLE', 0)} |",
        f"| NORMAL | {counts.get('NORMAL', 0)} |",
        "",
    ]

    if metadata.errors:
        lines.extend(["## Execution Errors", ""])
        for err in metadata.errors:
            lines.append(f"- `{err}`")
        lines.append("")

    lines.extend(["## Findings", ""])
    if not findings:
        lines.append("No diagnostic rules triggered across the sampled observations.")
    else:
        lines.extend(
            [
                "| Status | Rule | Module | Scope | Observed | Threshold | Suggestion |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        for f in findings:
            lines.append(
                f"| `{f.status.value}` | `{f.rule_id}` | `{f.module_name}` | `{f.scope}` | "
                f"`{f.observed_value}` | `{f.threshold}` | {f.suggestion} |"
            )
    lines.append("")

    lines.extend(
        [
            "## Architecture Inventory",
            "",
            f"Model class: `{architecture.model_class}` | Total params: `{architecture.total_params}` | "
            f"Trainable: `{architecture.trainable_params}` | Shared refs: `{architecture.shared_params}`",
            "",
            "| Module | Type | Params | Trainable | Shared | Invocations | Output Shapes |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for m in architecture.modules:
        shapes = ", ".join(m.output_shapes) if m.output_shapes else "UNAVAILABLE"
        lines.append(
            f"| `{m.name}` | `{m.module_type}` | {m.total_params} | {m.trainable_params} | "
            f"{m.shared_params} | {m.invocation_count} | `{shapes}` |"
        )
    lines.append("")

    if activations:
        last_step = activations[-1].step
        sample = [r for r in activations if r.step == last_step]
        lines.extend(
            [
                f"## Activation Snapshot (step {last_step})",
                "",
                "| Module | Path | Shape | Status | Mean | Std | Zero Frac | L2 | NaN | Inf |",
                "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in sample:
            lines.append(
                f"| `{r.module_name}` | `{r.tensor_path}` | `{r.shape}` | `{r.status.value}` | "
                f"{_fmt(r.mean)} | {_fmt(r.std)} | {_fmt(r.zero_fraction)} | {_fmt(r.l2_norm)} | "
                f"{r.nan_count} | {r.inf_count} |"
            )
        lines.append("")

    if gradients:
        last_step = gradients[-1].step
        sample = [r for r in gradients if r.step == last_step]
        lines.extend(
            [
                f"## Gradient Snapshot (step {last_step})",
                "",
                "| Module | Source | Target | Status | L2 | Zero Frac | Grad/Weight | NaN | Inf |",
                "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in sample:
            lines.append(
                f"| `{r.module_name}` | `{r.source}` | `{r.target}` | `{r.status.value}` | "
                f"{_fmt(r.l2_norm, sci=True)} | {_fmt(r.zero_fraction)} | "
                f"{_fmt(r.grad_to_weight_ratio, sci=True)} | {r.nan_count} | {r.inf_count} |"
            )
        lines.append("")

    if parameters:
        last_step = parameters[-1].step
        sample = [r for r in parameters if r.step == last_step]
        lines.extend(
            [
                f"## Parameter Snapshot (step {last_step})",
                "",
                "| Module | Param | Shape | Status | L2 | Mean | Std | Grad L2 | Update L2 |",
                "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in sample:
            lines.append(
                f"| `{r.module_name}` | `{r.param_name}` | `{r.shape}` | `{r.status.value}` | "
                f"{_fmt(r.l2_norm)} | {_fmt(r.mean)} | {_fmt(r.std)} | "
                f"{_fmt(r.grad_l2_norm, sci=True)} | {_fmt(r.update_l2_norm, sci=True)} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Performance Summary",
            "",
            f"- Steps timed: `{performance.get('steps_timed', 0)}`",
            f"- Mean step (ms): `{_fmt(performance.get('mean_step_ms'))}`",
            f"- Min / Max step (ms): `{_fmt(performance.get('min_step_ms'))}` / `{_fmt(performance.get('max_step_ms'))}`",
            f"- CUDA peak memory (bytes): `{performance.get('cuda_peak_memory_bytes')}`",
            f"- Caveat: {performance.get('timing_note', '')}",
            "",
        ]
    )

    if step_history:
        lines.extend(["## Sampled Steps", "", "| Step | Loss |", "| ---: | ---: |"])
        for entry in step_history:
            loss_val = entry.get("loss")
            lines.append(f"| {entry['step']} | {_fmt(loss_val)} |")
        lines.append("")

    lines.extend(["## Generated Plots", ""])
    if plot_paths:
        for p in plot_paths:
            lines.append(f"- `plots/{p.name}`")
    elif plot_note:
        lines.append(f"Plots unavailable: {plot_note}")
    else:
        lines.append("No plots generated.")
    lines.append("")

    return "\n".join(lines)


def write_reports(
    output_dir: Path,
    metadata: RunMetadata,
    overall_status: DiagnosticStatus,
    architecture: ArchitectureSummary,
    activations: list[ActivationRecord],
    gradients: list[GradientRecord],
    parameters: list[ParameterRecord],
    findings: list[DiagnosticFinding],
    performance: dict[str, Any],
    step_history: list[dict[str, Any]],
    include_plots: bool = True,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    arch_path = output_dir / "architecture.json"
    arch_payload = {
        "schema_version": metadata.schema_version,
        "run_name": metadata.run_name,
        **architecture.to_dict(),
    }
    arch_path.write_text(json.dumps(arch_payload, indent=2), encoding="utf-8")
    paths["architecture"] = arch_path

    layer_csv = output_dir / "layer_metrics.csv"
    _write_csv(layer_csv, ACTIVATION_FIELDS, [r.to_dict() for r in activations])
    paths["layer_metrics"] = layer_csv

    grad_csv = output_dir / "gradient_metrics.csv"
    _write_csv(grad_csv, GRADIENT_FIELDS, [r.to_dict() for r in gradients])
    paths["gradient_metrics"] = grad_csv

    param_csv = output_dir / "parameter_metrics.csv"
    _write_csv(param_csv, PARAMETER_FIELDS, [r.to_dict() for r in parameters])
    paths["parameter_metrics"] = param_csv

    plot_paths: list[Path] = []
    plot_note: str | None = None
    if include_plots:
        plot_paths, plot_note = _generate_plots(output_dir / "plots", activations, gradients, parameters)
        for p in plot_paths:
            paths[f"plot_{p.stem}"] = p

    counts = Counter(f.status.value for f in findings)
    summary_path = output_dir / "diagnostic_summary.json"
    summary_payload = {
        "overall_status": overall_status.value,
        "metadata": metadata.to_dict(),
        "finding_counts": {
            "CRITICAL": counts.get("CRITICAL", 0),
            "INSPECT": counts.get("INSPECT", 0),
            "UNAVAILABLE": counts.get("UNAVAILABLE", 0),
            "NORMAL": counts.get("NORMAL", 0),
        },
        "performance": performance,
        "step_history": step_history,
        "plots": [f"plots/{p.name}" for p in plot_paths],
        "plot_note": plot_note,
        "findings": [f.to_dict() for f in findings],
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    paths["summary"] = summary_path

    report_path = output_dir / "diagnostic_report.md"
    markdown = _build_markdown(
        metadata=metadata,
        overall_status=overall_status,
        architecture=architecture,
        activations=activations,
        gradients=gradients,
        parameters=parameters,
        findings=findings,
        performance=performance,
        step_history=step_history,
        plot_paths=plot_paths,
        plot_note=plot_note,
    )
    report_path.write_text(markdown, encoding="utf-8")
    paths["report"] = report_path

    return paths
