# Durations, topology and censoring

<!-- Implements: FR-DU01, FR-DU02, FR-DU03, FR-DU04, FR-DU05 -->

**Durations.** `geometric` (a plain HMM sojourn) and `negbin` (`r` phases, shifted negative binomial) use the
*phase representation* and run on either engine; `gamma`, `weibull`, `lognormal`, `poisson` and `nonparametric`
are *explicit* pmfs on `1..d_max` and need `model.engine: explicit`. `model.d_max` truncates the pmf; the engine
warns when more than `10^-6` of the mass is cut or `d_max` is below twice the mean sojourn.

```yaml
model:
  engine: explicit
  d_max: 300
  duration:
    family: gamma
    params: {shape: {mode: free, init: 2.0}, scale: {mode: free, init_mean_sojourn_steps: [20, 40]}}
```

**Per-state families.** `model.duration.per_state` gives each regime its own family (for example geometric for one
and gamma for another); it requires `model.engine: explicit` and allows any mix of registered duration families.

**Duration-dependent jumps.** `model.duration.duration_dependent_jumps: true` lets the jump probabilities
`pi_ij(d)` depend on the length `d` of the segment being left (explicit engine only).

**Topology.** `model.topology` restricts the jumps: `full` (default), `left_to_right`, `cyclic`,
`{banded: k}` or `{matrix: [[0/1, ...]]}`. A regime without an allowed target is **absorbing**: it never leaves and
the last segment is right-censored (the explicit posterior needs `d_max >= T`).

**Left-censoring.** `model.left_censored: true` treats the first segment as started before the data: the explicit
engine uses the residual-life pmf, the expanded engine the stationary initial distribution
([math](../../math/left_censoring.md), [topology](../../math/topology.md)).

**Regular grids.** The explicit engine replaces an irregular `Delta_t` by the nominal step and warns; use the
expanded engine for irregularly spaced data.
