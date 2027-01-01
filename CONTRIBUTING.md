# Contributing to LayerLens

Thank you for helping improve LayerLens.

## Setup

```bash
python -m venv .venv
python -m pip install -e ".[dev]"
```

## Run Tests

```bash
python -m unittest discover -s tests -v
```

## Style Guidelines

- Keep code simple, typed, and easy to read.
- Preserve non-invasiveness: hooks must never mutate forward outputs or gradients.
- Represent missing or inapplicable metrics as `UNAVAILABLE`, never `0`.
- Include unit tests for any new metric, rule, or edge case.
- All contributions are licensed under the Apache License, Version 2.0.
