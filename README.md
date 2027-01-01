# LayerLens

Lightweight neural network layer diagnostics and observability for PyTorch.

LayerLens attaches removable hooks to an existing `torch.nn.Module`, collects bounded aggregate activation, gradient, and parameter statistics, evaluates conservative diagnostic rules, and writes portable JSON, CSV, Markdown, and PNG reports — without modifying your model, optimizer, or loss.

> **Disclaimer:** LayerLens makes internal computation observable. A flag indicates a pattern worth investigating, not proof of a model defect, convergence, generalization, or scientific validity.

## Installation

From this repository:

```bash
pip install -e .
```

Requires Python 3.10+, PyTorch 2.1+, and matplotlib 3.7+.

## Quickstart

```python
import torch
import torch.nn as nn
from layerlens import LayerLens

model = nn.Sequential(
    nn.Linear(8, 16),
    nn.ReLU(),
    nn.Linear(16, 4),
)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
criterion = nn.CrossEntropyLoss()

with LayerLens(
    model=model,
    output_dir="reports/demo_mlp",
    run_name="demo_mlp",
    max_batches=10,
    track_parameter_updates=True,
) as auditor:
    for step in range(10):
        x = torch.randn(32, 8)
        y = torch.randint(0, 4, (32,))
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward()
        auditor.record_step(step=step, loss=float(loss.detach()))
        optimizer.step()

auditor.print_report()
```

Forward-only inspection works the same way with `collect_gradients=False` (missing gradients are recorded as `UNAVAILABLE`, never zero).

## Status Values

| Status | Meaning |
| :--- | :--- |
| `NORMAL` | No configured rule triggered in sampled observations. |
| `INSPECT` | A pattern merits investigation (e.g. persistent low variance, high zero fraction, gradient/weight spike). |
| `CRITICAL` | Non-finite values (`NaN`/`Inf`) or an execution/instrumentation error. |
| `UNAVAILABLE` | Metric could not be obtained or does not apply (e.g. frozen, unused, or forward-only). |

## Generated Artifacts

Every `close()` (including on exceptions inside `with LayerLens(...)`) writes:

- `architecture.json` — module hierarchy, parameter totals, shared refs, invocation counts, observed shapes.
- `layer_metrics.csv` — bounded activation statistics per sampled module invocation.
- `gradient_metrics.csv` — output-gradient and parameter-gradient statistics and availability status.
- `parameter_metrics.csv` — weight/bias summaries and optional update L2 deltas.
- `diagnostic_summary.json` — metadata, versions, config, finding counts, performance summary, and findings.
- `diagnostic_report.md` — human-readable summary, tables, and caveats.
- `plots/*.png` — static bar charts generated from aggregated values.

## Documentation & Benchmarks

- [docs/math_foundations.md](docs/math_foundations.md) — exact formulas, finite-mask handling, rule definitions, and missing-value semantics.
- [docs/limitations.md](docs/limitations.md) — generic-hook blind spots and profiling caveats.
- [benchmarks/benchmark_report.md](benchmarks/benchmark_report.md) — measured CPU overhead vs uninstrumented baseline, manual hooks, and `torch.profiler`.
- Examples: [examples/demo_mlp.py](examples/demo_mlp.py), [examples/demo_cnn.py](examples/demo_cnn.py), [examples/demo_gru_lstm.py](examples/demo_gru_lstm.py), [examples/demo_dual_branch.py](examples/demo_dual_branch.py).

## Tested Environment (V0.1.0)

- Python `3.14.2`
- PyTorch `2.10.0+cpu`
- matplotlib `3.10.8`
- Windows (`CPU` only; optional CUDA peak-memory path not yet CI-verified)

Run the test suite:

```bash
python -m unittest discover -s tests -v
```

Run benchmarks:

```bash
python benchmarks/benchmark_overhead.py
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
