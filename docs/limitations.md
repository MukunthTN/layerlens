# LayerLens V0.1.0 Limitations

- **Registered modules only:** LayerLens observes registered `torch.nn.Module` instances via forward hooks and differentiable output tensor hooks. Pure functional operations (such as `torch.cat`, `torch.softmax`, `torch.sigmoid`, or inline arithmetic) are not shown as separate rows.
- **No per-layer GPU latency claims:** Wall-clock step timing is model-level and includes hook overhead. Because CUDA execution is asynchronous, naive hook timing is not valid per-layer GPU kernel latency. Use `torch.profiler` separately for kernel-level profiling.
- **Observation, not diagnosis of correctness:** Conservative thresholds flag patterns to investigate (`INSPECT`) or numerical/runtime failures (`CRITICAL`). Healthy layer statistics do not prove convergence, generalization, fairness, or scientific validity.
- **Threshold transferability:** Default thresholds are conservative starting points and may not fit every architecture (for example, sparse ReLU layers or heavily imbalanced survival datasets). Every threshold used in a run is stored in `diagnostic_summary.json`.
- **Bounded sampling:** By default LayerLens inspects only the configured `max_batches` window and does not store full activation tensors or raw inputs/labels.
- **Unused outputs in tuples:** When a module returns multiple tensors (such as `nn.GRU` or `nn.LSTM` returning `(output, hidden)`) and downstream code discards one element, only differentiable tensors that participate in `backward()` emit output-gradient records.
- **Tested coverage:** V0.1.0 has been verified on CPU (`Python 3.14.2`, `PyTorch 2.10.0+cpu`, Windows). CUDA-specific peak memory tracking and multi-OS CI are deferred until hardware/CI coverage is available.
