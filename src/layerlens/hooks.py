from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn

from layerlens.architecture import describe_shapes, extract_tensors

ForwardCallback = Callable[[int, str, str, int, Any, Any, list[tuple[str, torch.Tensor]]], None]
GradCallback = Callable[[int, str, str, int, str, torch.Tensor], None]


class HookManager:
    def __init__(
        self,
        model: nn.Module,
        module_names: list[str],
        on_forward: ForwardCallback | None = None,
        on_output_grad: GradCallback | None = None,
        max_shapes_per_module: int = 8,
    ) -> None:
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module")
        self.model = model
        self.module_names = list(module_names)
        self.on_forward = on_forward
        self.on_output_grad = on_output_grad
        self.max_shapes_per_module = max_shapes_per_module

        self._handles: list[Any] = []
        self._attached = False
        self._active = True
        self._current_step = 0
        self._step_invocations: dict[str, int] = {}

        self.total_invocations: dict[str, int] = {name: 0 for name in self.module_names}
        self.input_shapes: dict[str, list[str]] = {name: [] for name in self.module_names}
        self.output_shapes: dict[str, list[str]] = {name: [] for name in self.module_names}

    @property
    def is_attached(self) -> bool:
        return self._attached

    def set_step(self, step: int, active: bool = True) -> None:
        self._current_step = step
        self._active = active
        self._step_invocations.clear()

    def attach(self) -> None:
        if self._attached:
            raise RuntimeError("Hooks are already attached")

        named_modules = dict(self.model.named_modules())
        missing: list[str] = []
        for display_name in self.module_names:
            lookup_name = "" if display_name == "<root>" else display_name
            if lookup_name not in named_modules:
                missing.append(display_name)
        if missing:
            raise ValueError(f"Unknown module names: {missing}")

        try:
            for display_name in self.module_names:
                lookup_name = "" if display_name == "<root>" else display_name
                module = named_modules[lookup_name]
                handle = module.register_forward_hook(self._make_forward_hook(display_name))
                self._handles.append(handle)
        except Exception:
            self.detach()
            raise

        self._attached = True

    def detach(self) -> None:
        first_error: Exception | None = None
        for handle in self._handles:
            try:
                handle.remove()
            except Exception as exc:
                if first_error is None:
                    first_error = exc
        self._handles.clear()
        self._attached = False
        if first_error is not None:
            raise first_error

    def _record_shapes(self, target: dict[str, list[str]], module_name: str, shapes: list[str]) -> None:
        bucket = target[module_name]
        for shape in shapes:
            if shape not in bucket and len(bucket) < self.max_shapes_per_module:
                bucket.append(shape)

    def _make_forward_hook(self, module_name: str) -> Callable[[nn.Module, Any, Any], None]:
        def hook(module: nn.Module, inputs: Any, output: Any) -> None:
            if not self._active:
                return

            invocation_index = self._step_invocations.get(module_name, 0)
            self._step_invocations[module_name] = invocation_index + 1
            self.total_invocations[module_name] += 1

            self._record_shapes(self.input_shapes, module_name, describe_shapes(inputs, prefix="in"))
            self._record_shapes(self.output_shapes, module_name, describe_shapes(output, prefix="out"))

            tensors = extract_tensors(output, prefix="out")
            module_type = module.__class__.__name__

            if self.on_forward is not None:
                self.on_forward(
                    self._current_step,
                    module_name,
                    module_type,
                    invocation_index,
                    inputs,
                    output,
                    tensors,
                )

            if self.on_output_grad is not None and torch.is_grad_enabled():
                step = self._current_step
                for tensor_path, tensor in tensors:
                    if tensor.requires_grad:
                        handle = tensor.register_hook(
                            self._make_grad_hook(step, module_name, module_type, invocation_index, tensor_path)
                        )
                        self._handles.append(handle)

        return hook

    def _make_grad_hook(
        self,
        step: int,
        module_name: str,
        module_type: str,
        invocation_index: int,
        tensor_path: str,
    ) -> Callable[[torch.Tensor], None]:
        def grad_hook(grad: torch.Tensor) -> None:
            if self.on_output_grad is not None:
                self.on_output_grad(step, module_name, module_type, invocation_index, tensor_path, grad)

        return grad_hook
