# Clocks

<!-- Implements: FR-G02, FR-G03 -->

A *clock* gives the step size `\Delta_t` of every row and the grid of a forecast. It is a registered component
(kind `clock`, ADR-0015); the observations' own time column is never interpreted by the engines, only through the
clock.

| Clock | `\Delta_t` | Future grid | Parameters are |
|---|---|---|---|
| `steps` (default) | `1` | the next `h` rows, continuing the median spacing | per step |
| `calendar` | `(\tau_t - \tau_{t-1}) / 365.25` years | the next `h` days after `\tau_T` (weekends optionally skipped) | per year |
| application clock | defined by its `dt(times, n, opts)` | defined by its `future_grid(...)` | per its own unit |

Parameters (rates, scales, mean sojourns) are expressed per clock unit throughout: there is no second
unit conversion anywhere in the library. A family declares `scale_by_dt`: when `True` its location and
variance scale with `\Delta_t`; Poisson counts use `\Delta_t` as the exposure. The explicit-duration engine
discretizes sojourns on the nominal step `\Delta = \operatorname{median}(\Delta_t)` and warns when the grid is
irregular (`max / min > 1.5`, ADR-0007). See [time conventions](time.md) for lags and index conventions.

## Observation supports

A family declares the support of its observations: `real`, `count`, `binary` or `categorical`; the data are
checked against it when the model is built.

## Symbols and code names

| Math | Code |
|---|---|
| `\Delta_t` | `PreparedDataset.dt`, `Clock.dt` |
| nominal `\Delta` | `PreparedDataset.nominal_dt` |
| future grid | `Clock.future_grid`, `utils.clock.future_grid` |
| clock registry | `REGISTRY` kind `clock`, `data.clock`, `data.clock_options` |
| support | `EmissionFamily.support` |
