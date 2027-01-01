# Mathematical Foundations

This document defines every scalar statistic, numerical guard, and diagnostic rule implemented in **LayerLens V0.1.0**.

## 1. Tensor Preprocessing & Non-Finite Separation

For any observed floating-point tensor $T$ (activation, output gradient, parameter gradient, or parameter) with $N = |T|$ elements, LayerLens detaches $T$ inside `torch.no_grad()` so the autograd graph is untouched. Low-precision floats (`float16`, `bfloat16`) are cast to `float32` for reduction stability.

Let:

$$N_{\text{nan}} = \sum_{i=1}^{N} \mathbb{1}[\text{isnan}(t_i)], \qquad N_{\text{inf}} = \sum_{i=1}^{N} \mathbb{1}[\text{isinf}(t_i)]$$

The finite subset is:

$$F = \{ t_i \in T : \text{isfinite}(t_i) \}, \qquad M = |F|$$

- If $N_{\text{nan}} > 0$ or $N_{\text{inf}} > 0$, the record status is immediately marked `CRITICAL`.
- If $M = 0$, all distribution statistics are marked `UNAVAILABLE` (`None`), never `0`.
- If $M > 0$, summary statistics below are computed over $F = (x_1, \dots, x_M)$ so the user sees both the exact fault counts and the scale of surrounding finite values.

## 2. Activation Statistics (`src/layerlens/activations.py`)

For finite values $x_1, \dots, x_M$:

| Metric | Formula |
| :--- | :--- |
| **Mean** | $\mu = \frac{1}{M}\sum_{i=1}^{M} x_i$ |
| **Population Std** | $\sigma = \sqrt{\frac{1}{M}\sum_{i=1}^{M} (x_i - \mu)^2}$ |
| **Extrema** | $x_{\min} = \min_i x_i, \qquad x_{\max} = \max_i x_i$ |
| **L1 Norm** | $\|x\|_1 = \sum_{i=1}^{M} |x_i|$ |
| **L2 Norm** | $\|x\|_2 = \sqrt{\sum_{i=1}^{M} x_i^2}$ |
| **Zero Fraction** | $z(\tau) = \frac{1}{M}\sum_{i=1}^{M} \mathbb{1}[|x_i| \le \tau]$ |

- **Population standard deviation** (`unbiased=False`) is used deliberately so single-element tensors ($M = 1$) yield $\sigma = 0.0$ rather than `NaN` (which Bessel's correction $\frac{1}{M-1}$ would produce).
- Default zero tolerance is $\tau = 0.0$ (exact equality check).

## 3. Gradient & Parameter Statistics (`src/layerlens/gradients.py`, `src/layerlens/parameters.py`)

For an output gradient $G_{\text{out}} = \frac{\partial \mathcal{L}}{\partial y}$ or parameter gradient $G_W = \frac{\partial \mathcal{L}}{\partial W}$, LayerLens computes $\|G\|_2$, $\mu_G$, $\sigma_G$, $z_G(\tau)$, $N_{\text{nan}}$, and $N_{\text{inf}}$ using the same finite-mask definitions.

### Gradient-to-Weight Ratio

When both $W$ and $G_W$ are finite floating-point tensors:

$$r_W = \frac{\|G_W\|_2}{\max(\|W\|_2, \varepsilon)}, \qquad \varepsilon = 10^{-12}$$

**Caution:** $r_W$ measures the raw relative gradient scale, not the optimizer update magnitude (adaptive optimizers such as Adam rescale gradients using first and second moments, learning rate, and weight decay). Also, zero-initialized biases (for example `BatchNorm2d.bias` on step 0) produce $\|W\|_2 = 0$, causing $\max(\|W\|_2, \varepsilon) = \varepsilon$ and a large ratio until weights move off zero.

### Parameter Update Delta (Opt-In)

When `track_parameter_updates=True`, LayerLens stores a detached CPU snapshot $W^{(t_{\text{prev}})}$ of each unique non-shared parameter at the previous sampled step and computes:

$$\Delta W^{(t)} = \|W^{(t)} - W^{(t_{\text{prev}})}\|_2$$

Disabled by default to preserve minimal memory overhead.

## 4. Parameter Counting & Deduplication (`src/layerlens/architecture.py`)

Every parameter object is tracked by Python object identity `id(p)`. If two modules reference the same tied `nn.Parameter`:

- It is counted once in `total_params` and `trainable_params` (if `requires_grad=True`).
- Subsequent references are recorded under `shared_params` so the total reconciles cleanly with PyTorch's unique parameter count.

## 5. Diagnostic Rule Engine (`src/layerlens/diagnostics.py`)

Rules combine **point checks**, **upper-bound checks**, and **persistence checks** over sampled step count $K$ (default $K = 2$):

| Rule ID | Status | Trigger Condition |
| :--- | :--- | :--- |
| `RUN_ERROR` | `CRITICAL` | Unhandled or instrumentation exception recorded during the run |
| `ACT_NON_FINITE` | `CRITICAL` | Activation $N_{\text{nan}} + N_{\text{inf}} > 0$ |
| `GRAD_NON_FINITE` | `CRITICAL` | Gradient $N_{\text{nan}} + N_{\text{inf}} > 0$ |
| `PARAM_NON_FINITE` | `CRITICAL` | Parameter $N_{\text{nan}} + N_{\text{inf}} > 0$ |
| `ACT_LOW_STD` | `INSPECT` | $\sigma < \theta_{\text{std}}$ across $\ge K$ distinct sampled steps |
| `ACT_HIGH_ZERO_FRACTION` | `INSPECT` | $z(\tau) \ge \theta_z$ across $\ge K$ distinct sampled steps |
| `ACT_HIGH_ABS_MAX` | `INSPECT` | $\max(|x_{\min}|, |x_{\max}|) > \theta_{\text{abs}}$ |
| `GRAD_LOW_NORM` | `INSPECT` | $\|G\|_2 < \theta_{g,\text{low}}$ across $\ge K$ distinct sampled steps |
| `GRAD_HIGH_NORM` | `INSPECT` | $\|G\|_2 > \theta_{g,\text{high}}$ |
| `GRAD_TO_WEIGHT_LOW` | `INSPECT` | $r_W < \theta_{r,\text{low}}$ across $\ge K$ distinct sampled steps |
| `GRAD_TO_WEIGHT_HIGH` | `INSPECT` | $r_W > \theta_{r,\text{high}}$ |
| `MODULE_UNINVOKED` | `UNAVAILABLE` | `invocation_count == 0` over sampled steps |
| `GRAD_UNAVAILABLE` | `UNAVAILABLE` | Forward-only mode, `requires_grad=False`, or `param.grad is None` |

### Overall Status Precedence

$$\text{status}_{\text{run}} = \begin{cases} \text{CRITICAL} & \text{if any finding is CRITICAL} \\ \text{INSPECT} & \text{else if any finding is INSPECT} \\ \text{UNAVAILABLE} & \text{else if no measurements were collected} \\ \text{NORMAL} & \text{otherwise} \end{cases}$$

### Missing-Value Semantics

Missing or inapplicable metrics are always represented as `None` (serialized as `""` in CSV, `null` in JSON, and `UNAVAILABLE` in Markdown reports), never imputed with `0`.
