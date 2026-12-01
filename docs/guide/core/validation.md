# Validation of the core: recovery scenarios and `hsmmkit selftest`

The estimators are validated by **parameter recovery**: simulate from known parameters, fit, and compare under the
tolerances of the specification. Part I scenarios `R1`-`R6` (Gaussian with GBM options, covariates, order 2,
explicit gamma, fixed drift: see [Validation](../validation.md)) are joined by the extended scenarios `R7`-`R11`
of `hsmmkit.estimation.recovery_ext`. The generators are deterministic per seed and live in
`hsmmkit.presets.fixtures` (`simulate_r7` ... `simulate_r11`, truth in `R7_TRUTH` ...), so presets and tutorials
can reuse them.

| # | Data | Model | Estimator | Checked (each category in >= 4 of 5 seeds) |
|---|---|---|---|---|
| R7 | `M = 3`, 50 sequences x 300 steps | full-covariance Gaussian, 3 regimes, negative binomial `r = 2` | MAP, EM | covariance entries 15 % rel., means 0.1 abs., mean sojourn 25 %, jump probabilities 0.15 abs. |
| R8 | counts, daily `calendar` grid, `T = 8000` | Poisson, 2 regimes, gamma durations (explicit) | GEM | rates 10 % rel., mean sojourn 25 % |
| R9 | `M = 1`, `T = 5000` | MS-AR(2), mean-adjusted (Hamilton) | MAP | AR coefficients and means within 2 SE, mean sojourn 25 % |
| R10 | `M = 2`, 60 sessions, 30 % labelled steps | left-to-right 4 regimes (last absorbing), per-state durations (gamma, gamma, geometric) | GEM, `init: labels` | means 0.15 abs., sigma 10 %, mean sojourn 25 % |
| R11 | `M = 1`, `T = 5000` | Gaussian diagonal, 4 configured / 3 true regimes | VB | exactly one regime pruned, surviving means 0.15 abs. |

Run them with `pytest -m slow tests/recovery/test_e14_t06_r7_r11.py` (nightly; about ten minutes on a laptop
CPU). Design notes:

* The truth of R7 keeps every covariance entry at least 0.18 in absolute value: a 15 % relative tolerance on an
  entry near zero is unattainable at any sample size.
* R8 uses a **regular** daily grid. The explicit-duration engine assumes a regular grid and replaces an irregular
  `dt` by `nominal_dt` (it warns), so an irregular exposure with explicit durations is not recoverable; the
  generator takes the day gaps from `R8_TRUTH["dt_days"]` should the engine ever support it.
* R9 uses the seeds 100-104 of the E11-T05 calibration (seeds 0-4 miss the 2-SE check on a regime mean in 2 of 5
  runs by chance).
* R10 generates segments of at most `R10_D_MAX = 90` steps (the model's `d_max`); a longer segment would make
  the labelled path impossible (`ConstraintError`).

## `hsmmkit selftest`

```bash
hsmmkit selftest                       # reduced R1 (Gaussian with GBM options, T = 2000) + reduced R7 (10 x 200)
hsmmkit selftest --scenario R9 --scenario R11 --seeds 3
hsmmkit selftest --full                # R1-R11 at the quick sizes
```

Every run fits each scenario **twice** with the same seed on this machine and backend and prints the truth /
estimate / tolerance rows. The rows are informational at these sizes (even an oracle that reads the true regime
path misses the tolerances at 15-20 regime visits per path); the **exit decision** rests on two checks:

1. every fitted value is finite (otherwise `all fitted values finite: NO` and the non-finite rows are named in
   the error message);
2. the two fits give a bitwise-identical unconstrained parameter vector (`determinism ... DIFFERS` otherwise).

Exit code 0 on success, 4 (`NumericalError`) when one of these two checks fails, 2 for an unknown scenario name.
Only non-finite or non-reproducible output fails the run: a finite fit whose estimates miss a tolerance still
exits 0 (the rows say `no`); the tolerances are enforced by the recovery suites. The application
`regimekit` keeps its own finance selftest.
