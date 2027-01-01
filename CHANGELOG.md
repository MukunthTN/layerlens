# Changelog

## 0.1.0

Initial MVP release of LayerLens for PyTorch (CPU-first).

- Architecture inventory with leaf-only default, shared-parameter deduplication, and recursive nested-output shape extraction.
- Removable forward hooks and bounded activation statistics (`mean`, `std`, `min`, `max`, `l1_norm`, `l2_norm`, `zero_fraction`, `nan_count`, `inf_count`).
- Output-gradient hooks, parameter-gradient summaries, safe `grad_to_weight_ratio`, and honest `UNAVAILABLE` semantics for frozen, unused, or forward-only runs.
- Parameter summaries and opt-in update L2 delta tracking.
- Configurable rule engine (`NORMAL`, `INSPECT`, `CRITICAL`, `UNAVAILABLE`) with evidence-backed findings and step numbers on spike checks.
- Student-friendly terminal table summary via `auditor.print_report()`.
- Report export: `architecture.json`, `layer_metrics.csv`, `gradient_metrics.csv`, `parameter_metrics.csv`, `diagnostic_summary.json`, `diagnostic_report.md`, and static PNG plots.
- Automated test suite (40 unit tests), CPU overhead benchmarks, mathematical foundations doc, limitations doc, examples, and Apache-2.0 license.
