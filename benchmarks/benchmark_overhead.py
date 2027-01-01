from __future__ import annotations

import json
from pathlib import Path
import platform
import tempfile
import time
import tracemalloc
from typing import Callable

import torch
import torch.nn as nn

from layerlens import LayerLens


class BenchCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(32, 10))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class BenchGRU(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gru = nn.GRU(16, 64, num_layers=2, batch_first=True)
        self.head = nn.Linear(64, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out[:, -1, :])


def make_mlp() -> tuple[nn.Module, Callable[[], tuple[torch.Tensor, torch.Tensor]]]:
    model = nn.Sequential(
        nn.Linear(64, 128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 10),
    )
    return model, lambda: (torch.randn(64, 64), torch.randint(0, 10, (64,)))


def make_cnn() -> tuple[nn.Module, Callable[[], tuple[torch.Tensor, torch.Tensor]]]:
    return BenchCNN(), lambda: (torch.randn(32, 3, 16, 16), torch.randint(0, 10, (32,)))


def make_gru() -> tuple[nn.Module, Callable[[], tuple[torch.Tensor, torch.Tensor]]]:
    return BenchGRU(), lambda: (torch.randn(32, 20, 16), torch.randint(0, 10, (32,)))


def run_step(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
    hook: Callable[[int, float], None] | None = None,
    step: int = 0,
) -> None:
    opt.zero_grad(set_to_none=True)
    loss = nn.functional.cross_entropy(model(x), y)
    loss.backward()
    if hook is not None:
        hook(step, float(loss.detach()))
    opt.step()


def measure_mode(
    builder: Callable[[], tuple[nn.Module, Callable[[], tuple[torch.Tensor, torch.Tensor]]]],
    mode: str,
    steps: int = 40,
    warmup: int = 5,
) -> dict[str, float | int | str]:
    torch.manual_seed(0)
    model, make_batch = builder()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    batches = [make_batch() for _ in range(warmup + steps)]

    for i in range(warmup):
        run_step(model, opt, batches[i][0], batches[i][1])

    tracemalloc.start()
    start = time.perf_counter()

    if mode == "baseline":
        for i in range(steps):
            x, y = batches[warmup + i]
            run_step(model, opt, x, y)

    elif mode == "manual_hooks":
        stats: list[tuple[float, float]] = []
        handles = []
        for m in model.modules():
            if len(list(m.children())) == 0:
                def _fwd(_mod: nn.Module, _inp: object, out: object) -> None:
                    t = out[0] if isinstance(out, tuple) else out
                    if isinstance(t, torch.Tensor):
                        with torch.no_grad():
                            stats.append((float(t.mean().item()), float(t.std(unbiased=False).item())))
                handles.append(m.register_forward_hook(_fwd))
        try:
            for i in range(steps):
                x, y = batches[warmup + i]
                run_step(model, opt, x, y)
        finally:
            for h in handles:
                h.remove()

    elif mode == "torch_profiler":
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU],
            record_shapes=True,
        ):
            for i in range(steps):
                x, y = batches[warmup + i]
                run_step(model, opt, x, y)

    elif mode in ("layerlens_forward_only", "layerlens_sampled_5", "layerlens_full"):
        collect_grads = mode != "layerlens_forward_only"
        collect_params = mode != "layerlens_forward_only"
        every_n = 5 if mode == "layerlens_sampled_5" else 1
        max_batches = steps
        with tempfile.TemporaryDirectory() as tmp:
            with LayerLens(
                model=model,
                output_dir=Path(tmp) / mode,
                run_name=mode,
                max_batches=max_batches,
                sample_every_n_steps=every_n,
                collect_gradients=collect_grads,
                collect_parameters=collect_params,
                include_plots=False,
            ) as auditor:
                for i in range(steps):
                    x, y = batches[warmup + i]
                    run_step(model, opt, x, y, hook=auditor.record_step, step=i)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "mode": mode,
        "steps": steps,
        "total_ms": elapsed_ms,
        "ms_per_step": elapsed_ms / steps,
        "peak_py_kb": peak_bytes / 1024.0,
    }


def main() -> None:
    torch.set_num_threads(1)
    modes = [
        "baseline",
        "manual_hooks",
        "torch_profiler",
        "layerlens_forward_only",
        "layerlens_sampled_5",
        "layerlens_full",
    ]
    archs = [("MLP", make_mlp), ("CNN", make_cnn), ("GRU", make_gru)]
    results: dict[str, list[dict[str, float | int | str]]] = {}

    md_lines = [
        "# LayerLens Performance Benchmarks (CPU)",
        "",
        f"Environment: Python `{platform.python_version()}` | PyTorch `{torch.__version__}` | `threads=1` | `steps=40` | `warmup=5`",
        "",
        "Overhead is measured relative to the uninstrumented PyTorch training loop (`baseline`). `layerlens_*` rows include full report generation (JSON/CSV/Markdown, `include_plots=False`).",
        "",
    ]

    for arch_name, builder in archs:
        arch_rows = [measure_mode(builder, mode) for mode in modes]
        base_ms = float(arch_rows[0]["ms_per_step"])
        for row in arch_rows:
            ms = float(row["ms_per_step"])
            row["overhead_pct"] = ((ms - base_ms) / max(base_ms, 1e-9)) * 100.0
            row["slowdown_x"] = ms / max(base_ms, 1e-9)
        results[arch_name] = arch_rows

        md_lines.extend(
            [
                f"## {arch_name}",
                "",
                "| Mode | Total (ms) | ms / step | Overhead | Slowdown | Peak Python Mem (KB) |",
                "| :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in arch_rows:
            md_lines.append(
                f"| `{row['mode']}` | {row['total_ms']:.2f} | {row['ms_per_step']:.2f} | "
                f"{row['overhead_pct']:+.1f}% | {row['slowdown_x']:.2f}x | {row['peak_py_kb']:.1f} |"
            )
        md_lines.append("")

    out_dir = Path("benchmarks")
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "environment": {
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "device": "cpu",
            "threads": 1,
            "steps": 40,
            "warmup": 5,
        },
        "results": results,
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_dir / "benchmark_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    print("\n".join(md_lines))


if __name__ == "__main__":
    main()
