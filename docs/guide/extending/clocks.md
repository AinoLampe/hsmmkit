# Clocks

A **clock** (kind `clock`, entry-point group `hsmmkit.clock`) defines the step sizes `Delta_t` of a grid and
the grid of a forecast, in the unit its parameters use. The core provides `steps` and `calendar`; an application
may add, for example, a clock for business-day data. A clock has

| Member | Meaning |
|---|---|
| `name` | the value of `data.clock` |
| `unit` | `"year"` or `"step"`: what a clock unit is |
| `options_model` | pydantic model of `data.clock_options` (`NoOptions` when there are none) |
| `days_per_year` | days in a clock year, or `None` for a step clock |
| `dt(times, n, opts)` | `(n,)` positive step sizes of the observed grid |
| `future_grid(last_time, h, opts, times)` | `(horizon_times (h,), dt (h,))` of the next `h` steps |
| `steps_per_day(opts)` | grid steps per calendar day (used to convert a mean sojourn given in days) |

Branching on a clock *name* is allowed only inside `hsmmkit.utils.clock`, `hsmmkit.data.calendar` and the registry;
everything else asks the clock. Prove the contract with `hsmmkit.testing.clock_contract.check_clock(name)`,
parametrized over `REGISTRY.names("clock")`. Parameters are always expressed per clock unit: a clock
that defines a year of `252 H` bars (`H` bars per day) and one that defines `365.25` days are both just values of
`days_per_year`.

See [math: clocks](../../math/clocks.md) and ADR-0015.
