from __future__ import annotations

import torch
import torch.nn as nn

from layerlens.schemas import DiagnosticStatus, GradientRecord


def _analyze_tensor(
    tensor: torch.Tensor,
    zero_tolerance: float = 0.0,
) -> tuple[
    DiagnosticStatus,
    list[int],
    str,
    float | None,
    float | None,
    float | None,
    float | None,
    int,
    int,
    str | None,
]:
    shape = list(tensor.shape)
    dtype = str(tensor.dtype).replace("torch.", "")
    if tensor.numel() == 0:
        return DiagnosticStatus.UNAVAILABLE, shape, dtype, None, None, None, None, 0, 0, "empty tensor"

    with torch.no_grad():
        data = tensor.detach()
        if data.is_complex():
            return (
                DiagnosticStatus.UNAVAILABLE,
                shape,
                dtype,
                None,
                None,
                None,
                None,
                0,
                0,
                "complex dtype not supported",
            )
        if not data.is_floating_point():
            return (
                DiagnosticStatus.UNAVAILABLE,
                shape,
                dtype,
                None,
                None,
                None,
                None,
                0,
                0,
                "non-floating dtype",
            )

        work = data if data.dtype in (torch.float32, torch.float64) else data.float()
        nan_count = int(torch.isnan(work).sum().item())
        inf_count = int(torch.isinf(work).sum().item())

        if nan_count > 0 or inf_count > 0:
            finite = work[torch.isfinite(work)]
            if finite.numel() == 0:
                return (
                    DiagnosticStatus.CRITICAL,
                    shape,
                    dtype,
                    None,
                    None,
                    None,
                    None,
                    nan_count,
                    inf_count,
                    "all gradient values are non-finite",
                )
            stats_tensor = finite
            status = DiagnosticStatus.CRITICAL
            reason = f"non-finite gradient values detected (nan={nan_count}, inf={inf_count})"
        else:
            stats_tensor = work
            status = DiagnosticStatus.NORMAL
            reason = None

        if zero_tolerance > 0:
            zero_frac = float((stats_tensor.abs() <= zero_tolerance).float().mean().item())
        else:
            zero_frac = float((stats_tensor == 0).float().mean().item())

        return (
            status,
            shape,
            dtype,
            float(torch.linalg.vector_norm(stats_tensor).item()),
            float(stats_tensor.mean().item()),
            float(stats_tensor.std(unbiased=False).item()),
            zero_frac,
            nan_count,
            inf_count,
            reason,
        )


def compute_output_gradient_record(
    step: int,
    module_name: str,
    module_type: str,
    tensor_path: str,
    grad: torch.Tensor,
    zero_tolerance: float = 0.0,
) -> GradientRecord:
    status, shape, dtype, l2_norm, mean, std, zero_frac, nan_count, inf_count, reason = (
        _analyze_tensor(grad, zero_tolerance=zero_tolerance)
    )
    return GradientRecord(
        step=step,
        module_name=module_name,
        module_type=module_type,
        source="output_grad",
        target=tensor_path,
        status=status,
        shape=shape,
        dtype=dtype,
        l2_norm=l2_norm,
        mean=mean,
        std=std,
        zero_fraction=zero_frac,
        nan_count=nan_count,
        inf_count=inf_count,
        reason=reason,
    )


def collect_parameter_gradient_records(
    step: int,
    model: nn.Module,
    eps: float = 1e-12,
    zero_tolerance: float = 0.0,
    collect_gradients: bool = True,
) -> list[GradientRecord]:
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")

    records: list[GradientRecord] = []
    seen_ids: set[int] = set()

    for name, module in model.named_modules():
        direct = list(module.named_parameters(recurse=False))
        if not direct:
            continue
        module_name = "<root>" if name == "" else name
        module_type = module.__class__.__name__

        for param_name, param in direct:
            param_id = id(param)
            if param_id in seen_ids:
                continue
            seen_ids.add(param_id)

            shape = list(param.shape)
            dtype = str(param.dtype).replace("torch.", "")

            if not collect_gradients:
                records.append(
                    GradientRecord(
                        step=step,
                        module_name=module_name,
                        module_type=module_type,
                        source="param_grad",
                        target=param_name,
                        status=DiagnosticStatus.UNAVAILABLE,
                        shape=shape,
                        dtype=dtype,
                        reason="gradient collection disabled",
                    )
                )
                continue

            if not param.requires_grad:
                records.append(
                    GradientRecord(
                        step=step,
                        module_name=module_name,
                        module_type=module_type,
                        source="param_grad",
                        target=param_name,
                        status=DiagnosticStatus.UNAVAILABLE,
                        shape=shape,
                        dtype=dtype,
                        reason="frozen (requires_grad=False)",
                    )
                )
                continue

            if param.grad is None:
                records.append(
                    GradientRecord(
                        step=step,
                        module_name=module_name,
                        module_type=module_type,
                        source="param_grad",
                        target=param_name,
                        status=DiagnosticStatus.UNAVAILABLE,
                        shape=shape,
                        dtype=dtype,
                        reason="no gradient accumulated",
                    )
                )
                continue

            status, gshape, gdtype, l2_norm, mean, std, zero_frac, nan_count, inf_count, reason = (
                _analyze_tensor(param.grad, zero_tolerance=zero_tolerance)
            )

            ratio: float | None = None
            if l2_norm is not None and param.is_floating_point() and not param.is_complex() and param.numel() > 0:
                with torch.no_grad():
                    weight_work = (
                        param.detach()
                        if param.dtype in (torch.float32, torch.float64)
                        else param.detach().float()
                    )
                    if torch.isfinite(weight_work).all():
                        weight_norm = float(torch.linalg.vector_norm(weight_work).item())
                        ratio = l2_norm / max(weight_norm, eps)

            records.append(
                GradientRecord(
                    step=step,
                    module_name=module_name,
                    module_type=module_type,
                    source="param_grad",
                    target=param_name,
                    status=status,
                    shape=gshape,
                    dtype=gdtype,
                    l2_norm=l2_norm,
                    mean=mean,
                    std=std,
                    zero_fraction=zero_frac,
                    grad_to_weight_ratio=ratio,
                    nan_count=nan_count,
                    inf_count=inf_count,
                    reason=reason,
                )
            )

    return records


def format_gradient_table(records: list[GradientRecord]) -> str:
    header = (
        f"{'Module':<20} {'Source':<12} {'Target':<10} {'Status':<11} "
        f"{'L2':>10} {'Mean':>10} {'Zero%':>7} {'Grad/W':>10}"
    )
    lines = [header, "-" * len(header)]
    for r in records:
        l2 = f"{r.l2_norm:.4e}" if r.l2_norm is not None else "-"
        mean = f"{r.mean:.4e}" if r.mean is not None else "-"
        zero_p = f"{r.zero_fraction * 100:.1f}%" if r.zero_fraction is not None else "-"
        ratio = f"{r.grad_to_weight_ratio:.4e}" if r.grad_to_weight_ratio is not None else "-"
        lines.append(
            f"{r.module_name:<20} {r.source:<12} {r.target:<10} {r.status.value:<11} "
            f"{l2:>10} {mean:>10} {zero_p:>7} {ratio:>10}"
        )
    return "\n".join(lines)
