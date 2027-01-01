from __future__ import annotations

import torch

from layerlens.schemas import ActivationRecord, DiagnosticStatus


def compute_activation_record(
    step: int,
    module_name: str,
    module_type: str,
    invocation_index: int,
    tensor_path: str,
    tensor: torch.Tensor,
    zero_tolerance: float = 0.0,
) -> ActivationRecord:
    shape = list(tensor.shape)
    dtype = str(tensor.dtype).replace("torch.", "")
    numel = int(tensor.numel())

    if numel == 0:
        return ActivationRecord(
            step=step,
            module_name=module_name,
            module_type=module_type,
            invocation_index=invocation_index,
            tensor_path=tensor_path,
            shape=shape,
            dtype=dtype,
            numel=numel,
            status=DiagnosticStatus.UNAVAILABLE,
            reason="empty tensor",
        )

    with torch.no_grad():
        data = tensor.detach()

        if data.is_complex():
            return ActivationRecord(
                step=step,
                module_name=module_name,
                module_type=module_type,
                invocation_index=invocation_index,
                tensor_path=tensor_path,
                shape=shape,
                dtype=dtype,
                numel=numel,
                status=DiagnosticStatus.UNAVAILABLE,
                reason="complex dtype not supported",
            )

        if not data.is_floating_point():
            if zero_tolerance > 0:
                zero_frac = float((data.abs() <= zero_tolerance).float().mean().item())
            else:
                zero_frac = float((data == 0).float().mean().item())
            return ActivationRecord(
                step=step,
                module_name=module_name,
                module_type=module_type,
                invocation_index=invocation_index,
                tensor_path=tensor_path,
                shape=shape,
                dtype=dtype,
                numel=numel,
                status=DiagnosticStatus.UNAVAILABLE,
                zero_fraction=zero_frac,
                reason="non-floating dtype",
            )

        work = data if data.dtype in (torch.float32, torch.float64) else data.float()
        nan_count = int(torch.isnan(work).sum().item())
        inf_count = int(torch.isinf(work).sum().item())

        if nan_count > 0 or inf_count > 0:
            finite = work[torch.isfinite(work)]
            if finite.numel() == 0:
                return ActivationRecord(
                    step=step,
                    module_name=module_name,
                    module_type=module_type,
                    invocation_index=invocation_index,
                    tensor_path=tensor_path,
                    shape=shape,
                    dtype=dtype,
                    numel=numel,
                    status=DiagnosticStatus.CRITICAL,
                    nan_count=nan_count,
                    inf_count=inf_count,
                    reason="all values are non-finite",
                )
            stats_tensor = finite
            status = DiagnosticStatus.CRITICAL
            reason = f"non-finite values detected (nan={nan_count}, inf={inf_count})"
        else:
            stats_tensor = work
            status = DiagnosticStatus.NORMAL
            reason = None

        if zero_tolerance > 0:
            zero_frac = float((stats_tensor.abs() <= zero_tolerance).float().mean().item())
        else:
            zero_frac = float((stats_tensor == 0).float().mean().item())

        return ActivationRecord(
            step=step,
            module_name=module_name,
            module_type=module_type,
            invocation_index=invocation_index,
            tensor_path=tensor_path,
            shape=shape,
            dtype=dtype,
            numel=numel,
            status=status,
            mean=float(stats_tensor.mean().item()),
            std=float(stats_tensor.std(unbiased=False).item()),
            min_val=float(stats_tensor.min().item()),
            max_val=float(stats_tensor.max().item()),
            l1_norm=float(stats_tensor.abs().sum().item()),
            l2_norm=float(torch.linalg.vector_norm(stats_tensor).item()),
            zero_fraction=zero_frac,
            nan_count=nan_count,
            inf_count=inf_count,
            reason=reason,
        )


def format_activation_table(records: list[ActivationRecord]) -> str:
    header = (
        f"{'Module':<20} {'Path':<10} {'Shape':<18} {'Status':<11} "
        f"{'Mean':>9} {'Std':>9} {'Min':>9} {'Max':>9} {'Zero%':>7} {'L2':>10}"
    )
    lines = [header, "-" * len(header)]
    for r in records:
        shape = str(r.shape)
        mean = f"{r.mean:.4f}" if r.mean is not None else "-"
        std = f"{r.std:.4f}" if r.std is not None else "-"
        min_v = f"{r.min_val:.4f}" if r.min_val is not None else "-"
        max_v = f"{r.max_val:.4f}" if r.max_val is not None else "-"
        zero_p = f"{r.zero_fraction * 100:.1f}%" if r.zero_fraction is not None else "-"
        l2 = f"{r.l2_norm:.4f}" if r.l2_norm is not None else "-"
        lines.append(
            f"{r.module_name:<20} {r.tensor_path:<10} {shape:<18} {r.status.value:<11} "
            f"{mean:>9} {std:>9} {min_v:>9} {max_v:>9} {zero_p:>7} {l2:>10}"
        )
    return "\n".join(lines)
