# LayerLens Performance Benchmarks (CPU)

Environment: Python `3.14.2` | PyTorch `2.10.0+cpu` | `threads=1` | `steps=40` | `warmup=5`

Overhead is measured relative to the uninstrumented PyTorch training loop (`baseline`). `layerlens_*` rows include full report generation (JSON/CSV/Markdown, `include_plots=False`).

## MLP

| Mode | Total (ms) | ms / step | Overhead | Slowdown | Peak Python Mem (KB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 32.82 | 0.82 | +0.0% | 1.00x | 4.2 |
| `manual_hooks` | 53.37 | 1.33 | +62.6% | 1.63x | 34.1 |
| `torch_profiler` | 264.43 | 6.61 | +705.6% | 8.06x | 240.5 |
| `layerlens_forward_only` | 221.06 | 5.53 | +573.5% | 6.73x | 633.8 |
| `layerlens_sampled_5` | 121.87 | 3.05 | +271.3% | 3.71x | 432.8 |
| `layerlens_full` | 280.29 | 7.01 | +753.9% | 8.54x | 989.2 |

## CNN

| Mode | Total (ms) | ms / step | Overhead | Slowdown | Peak Python Mem (KB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 297.64 | 7.44 | +0.0% | 1.00x | 2.9 |
| `manual_hooks` | 297.54 | 7.44 | -0.0% | 1.00x | 33.1 |
| `torch_profiler` | 422.90 | 10.57 | +42.1% | 1.42x | 8.4 |
| `layerlens_forward_only` | 770.82 | 19.27 | +159.0% | 2.59x | 703.5 |
| `layerlens_sampled_5` | 465.76 | 11.64 | +56.5% | 1.56x | 467.1 |
| `layerlens_full` | 1375.10 | 34.38 | +362.0% | 4.62x | 1133.5 |

## GRU

| Mode | Total (ms) | ms / step | Overhead | Slowdown | Peak Python Mem (KB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 616.00 | 15.40 | +0.0% | 1.00x | 5.5 |
| `manual_hooks` | 495.77 | 12.39 | -19.5% | 0.80x | 10.2 |
| `torch_profiler` | 4384.70 | 109.62 | +611.8% | 7.12x | 9.0 |
| `layerlens_forward_only` | 977.35 | 24.43 | +58.7% | 1.59x | 720.8 |
| `layerlens_sampled_5` | 575.63 | 14.39 | -6.6% | 0.93x | 444.5 |
| `layerlens_full` | 736.85 | 18.42 | +19.6% | 1.20x | 1078.0 |
