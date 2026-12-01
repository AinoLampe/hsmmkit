# Clocks and supports

<!-- Implements: FR-G02, FR-G03 -->

A **clock** turns the time stamps of the data into the step sizes `Delta_t` that every emission and duration
receives, and continues the grid for forecasts.

| Clock | `Delta_t` | Time column | Parameters are |
|---|---|---|---|
| `steps` (default) | `1` | optional | per step |
| `calendar` | elapsed days / 365.25 | required | per year |
| clocks of installed extensions | their own | their own | their own unit |

```yaml
data:
  clock: steps              # or calendar; an extension's clock is selected by its name
  clock_options: {}         # options of the clock, validated by the clock's own model
```

All parameters are in clock units, never partly per step and partly per year; the library never converts between units
after the fact. Poisson counts use `Delta_t` as the exposure, families with `scale_by_dt` scale their location and variance
with it. The explicit-duration engine assumes a regular grid (see [durations](durations_topology.md)). The registered
clocks are listed by `hsmmkit plugins list --kind clock`; to add one see [Extending: clocks](../extending/clocks.md)
and the [math](../../math/clocks.md).

## Supports

Every family declares the support of the observations it models and the data are checked against it when the
model is built:

| Support | Values | Families |
|---|---|---|
| `real` | `R^M` | `gaussian`, `student_t`, `msar`, `mixture` of real families |
| `count` | `N^M` | `poisson` |
| `binary` | `{0, 1}^M` | `bernoulli` |
| `categorical` | `{0, ..., K-1}` | `categorical` |

A `product` emission combines blocks of series with different supports.
