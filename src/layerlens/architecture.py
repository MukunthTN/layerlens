from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import torch
import torch.nn as nn

from layerlens.schemas import ModuleInfo


def extract_tensors(value: Any, prefix: str = "out") -> list[tuple[str, torch.Tensor]]:
    if isinstance(value, torch.Tensor):
        return [(prefix, value)]
    if isinstance(value, dict):
        items: list[tuple[str, torch.Tensor]] = []
        for key, item in value.items():
            items.extend(extract_tensors(item, f"{prefix}[{key!r}]"))
        return items
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        items = []
        for field_name in value._fields:
            items.extend(extract_tensors(getattr(value, field_name), f"{prefix}.{field_name}"))
        return items
    if isinstance(value, (tuple, list)):
        items = []
        for idx, item in enumerate(value):
            items.extend(extract_tensors(item, f"{prefix}[{idx}]"))
        return items
    return []


def describe_shapes(value: Any, prefix: str = "out") -> list[str]:
    result: list[str] = []
    for path, tensor in extract_tensors(value, prefix=prefix):
        dtype = str(tensor.dtype).replace("torch.", "")
        result.append(f"{path}:{list(tensor.shape)}:{dtype}")
    return result


@dataclass
class ArchitectureSummary:
    model_class: str
    leaf_only: bool
    total_params: int
    trainable_params: int
    shared_params: int
    modules: list[ModuleInfo] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_class": self.model_class,
            "leaf_only": self.leaf_only,
            "total_params": self.total_params,
            "trainable_params": self.trainable_params,
            "shared_params": self.shared_params,
            "modules": [asdict(m) for m in self.modules],
        }

    def format_table(self) -> str:
        header = (
            f"{'Module':<28} {'Type':<20} {'Leaf':<5} "
            f"{'Params':>10} {'Trainable':>10} {'Shared':>8} {'Dtypes'}"
        )
        lines = [
            f"Model: {self.model_class} | Total: {self.total_params} | "
            f"Trainable: {self.trainable_params} | Shared refs: {self.shared_params}",
            header,
            "-" * len(header),
        ]
        for m in self.modules:
            dtypes = ",".join(m.dtypes) if m.dtypes else "-"
            lines.append(
                f"{m.name:<28} {m.module_type:<20} {str(m.is_leaf):<5} "
                f"{m.total_params:>10} {m.trainable_params:>10} {m.shared_params:>8} {dtypes}"
            )
        return "\n".join(lines)


def _count_params(
    params: list[nn.Parameter],
    seen: set[int],
) -> tuple[int, int, int, list[str], list[str]]:
    total = 0
    trainable = 0
    shared = 0
    dtypes: list[str] = []
    devices: list[str] = []
    for param in params:
        numel = param.numel()
        dtype = str(param.dtype).replace("torch.", "")
        device = str(param.device)
        if dtype not in dtypes:
            dtypes.append(dtype)
        if device not in devices:
            devices.append(device)
        param_id = id(param)
        if param_id in seen:
            shared += numel
            continue
        seen.add(param_id)
        total += numel
        if param.requires_grad:
            trainable += numel
    return total, trainable, shared, dtypes, devices


def inspect_architecture(model: nn.Module, leaf_only: bool = True) -> ArchitectureSummary:
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")

    seen_model: set[int] = set()
    all_params: list[nn.Parameter] = []
    for _, module in model.named_modules():
        all_params.extend(module.parameters(recurse=False))
    model_total, model_trainable, model_shared, _, _ = _count_params(all_params, seen_model)

    modules: list[ModuleInfo] = []
    seen_leaf: set[int] = set()
    named = list(model.named_modules())

    for name, module in named:
        is_leaf = len(list(module.children())) == 0
        direct_params = list(module.parameters(recurse=False))

        if name == "":
            if not (is_leaf or len(named) == 1 or direct_params):
                continue
            display_name = "<root>"
            parent = ""
            depth = 0
        else:
            display_name = name
            parent = name.rsplit(".", 1)[0] if "." in name else ""
            depth = name.count(".") + 1

        if leaf_only and not is_leaf and not direct_params:
            continue

        if leaf_only or is_leaf:
            total, trainable, shared, dtypes, devices = _count_params(direct_params, seen_leaf)
        else:
            total, trainable, shared, dtypes, devices = _count_params(
                list(module.parameters(recurse=True)), set()
            )

        modules.append(
            ModuleInfo(
                name=display_name,
                module_type=module.__class__.__name__,
                parent=parent,
                is_leaf=is_leaf,
                depth=depth,
                total_params=total,
                trainable_params=trainable,
                shared_params=shared,
                dtypes=dtypes,
                devices=devices,
            )
        )

    return ArchitectureSummary(
        model_class=model.__class__.__name__,
        leaf_only=leaf_only,
        total_params=model_total,
        trainable_params=model_trainable,
        shared_params=model_shared,
        modules=modules,
    )
