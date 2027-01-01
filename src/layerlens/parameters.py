from __future__ import annotations

import torch
import torch.nn as nn

from layerlens.schemas import DiagnosticStatus, ParameterRecord


def collect_parameter_records(
    step: int,
    model: nn.Module,
    eps: float = 1e-12,
    collect_gradients: bool = True,
    track_updates: bool = False,
    prev_snapshots: dict[int, torch.Tensor] | None = None,
) -> tuple[list[ParameterRecord], dict[int, torch.Tensor]]:
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")

    records: list[ParameterRecord] = []
    seen_ids: set[int] = set()
    next_snapshots: dict[int, torch.Tensor] = {}

    for name, module in model.named_modules():
        direct = list(module.named_parameters(recurse=False))
        if not direct:
            continue
        module_name = "<root>" if name == "" else name

        for param_name, param in direct:
            param_id = id(param)
            is_shared = param_id in seen_ids
            seen_ids.add(param_id)

            shape = list(param.shape)
            dtype = str(param.dtype).replace("torch.", "")
            device = str(param.device)

            if param.numel() == 0:
                records.append(
                    ParameterRecord(
                        step=step,
                        module_name=module_name,
                        param_name=param_name,
                        requires_grad=param.requires_grad,
                        is_shared=is_shared,
                        shape=shape,
                        dtype=dtype,
                        device=device,
                        status=DiagnosticStatus.UNAVAILABLE,
                        reason="empty parameter",
                    )
                )
                continue

            with torch.no_grad():
                data = param.detach()
                if data.is_complex() or not data.is_floating_point():
                    records.append(
                        ParameterRecord(
                            step=step,
                            module_name=module_name,
                            param_name=param_name,
                            requires_grad=param.requires_grad,
                            is_shared=is_shared,
                            shape=shape,
                            dtype=dtype,
                            device=device,
                            status=DiagnosticStatus.UNAVAILABLE,
                            reason="non-floating or complex parameter dtype",
                        )
                    )
                    continue

                work = data if data.dtype in (torch.float32, torch.float64) else data.float()
                nan_count = int(torch.isnan(work).sum().item())
                inf_count = int(torch.isinf(work).sum().item())

                if nan_count > 0 or inf_count > 0:
                    finite = work[torch.isfinite(work)]
                    if finite.numel() == 0:
                        records.append(
                            ParameterRecord(
                                step=step,
                                module_name=module_name,
                                param_name=param_name,
                                requires_grad=param.requires_grad,
                                is_shared=is_shared,
                                shape=shape,
                                dtype=dtype,
                                device=device,
                                status=DiagnosticStatus.CRITICAL,
                                nan_count=nan_count,
                                inf_count=inf_count,
                                reason="all parameter values are non-finite",
                            )
                        )
                        continue
                    stats_tensor = finite
                    status = DiagnosticStatus.CRITICAL
                    reason = f"non-finite parameter values detected (nan={nan_count}, inf={inf_count})"
                else:
                    stats_tensor = work
                    status = DiagnosticStatus.NORMAL
                    reason = None

                weight_norm = float(torch.linalg.vector_norm(stats_tensor).item())
                grad_l2: float | None = None
                ratio: float | None = None

                if collect_gradients and param.grad is not None and param.grad.is_floating_point():
                    grad_work = (
                        param.grad.detach()
                        if param.grad.dtype in (torch.float32, torch.float64)
                        else param.grad.detach().float()
                    )
                    if torch.isfinite(grad_work).all():
                        grad_l2 = float(torch.linalg.vector_norm(grad_work).item())
                        if nan_count == 0 and inf_count == 0:
                            ratio = grad_l2 / max(weight_norm, eps)

                update_l2: float | None = None
                if track_updates and not is_shared:
                    cpu_snap = work.cpu().clone()
                    if prev_snapshots is not None and param_id in prev_snapshots:
                        prev = prev_snapshots[param_id]
                        if prev.shape == cpu_snap.shape and torch.isfinite(prev).all() and torch.isfinite(cpu_snap).all():
                            update_l2 = float(torch.linalg.vector_norm(cpu_snap - prev).item())
                    next_snapshots[param_id] = cpu_snap

                records.append(
                    ParameterRecord(
                        step=step,
                        module_name=module_name,
                        param_name=param_name,
                        requires_grad=param.requires_grad,
                        is_shared=is_shared,
                        shape=shape,
                        dtype=dtype,
                        device=device,
                        status=status,
                        l2_norm=weight_norm,
                        mean=float(stats_tensor.mean().item()),
                        std=float(stats_tensor.std(unbiased=False).item()),
                        min_val=float(stats_tensor.min().item()),
                        max_val=float(stats_tensor.max().item()),
                        nan_count=nan_count,
                        inf_count=inf_count,
                        grad_l2_norm=grad_l2,
                        grad_to_weight_ratio=ratio,
                        update_l2_norm=update_l2,
                        reason=reason,
                    )
                )

    return records, next_snapshots


def format_parameter_table(records: list[ParameterRecord]) -> str:
    header = (
        f"{'Module':<20} {'Param':<10} {'Shape':<18} {'Status':<11} "
        f"{'L2':>9} {'Mean':>9} {'Std':>9} {'GradL2':>10} {'UpdateL2':>10}"
    )
    lines = [header, "-" * len(header)]
    for r in records:
        l2 = f"{r.l2_norm:.4f}" if r.l2_norm is not None else "-"
        mean = f"{r.mean:.4f}" if r.mean is not None else "-"
        std = f"{r.std:.4f}" if r.std is not None else "-"
        grad_l2 = f"{r.grad_l2_norm:.3e}" if r.grad_l2_norm is not None else "-"
        upd_l2 = f"{r.update_l2_norm:.3e}" if r.update_l2_norm is not None else "-"
        lines.append(
            f"{r.module_name:<20} {r.param_name:<10} {str(r.shape):<18} {r.status.value:<11} "
            f"{l2:>9} {mean:>9} {std:>9} {grad_l2:>10} {upd_l2:>10}"
        )
    return "\n".join(lines)
