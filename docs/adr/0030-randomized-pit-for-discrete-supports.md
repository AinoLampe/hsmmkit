# ADR-0030: Randomized PIT for the pseudo-residuals of discrete supports

Status: accepted (audit ticket ST-77, owner-approved). Date: 2026-12-21. Amends concept Part II §14.12 ("for
discrete supports, mid-distribution pseudo-residuals") and E14-T05 AC3.

## Context

The pseudo-residuals `r_t = Phi^-1(u_t)` with `u_t = F_t(y_t)` (one-step predictive cdf) are tested for normality
(Shapiro-Wilk) and independence (Ljung-Box). For a discrete support `F_t(y_t)` is not uniform, so the concept took
the mid-distribution value `u_t = (F_t(y_t - 1) + F_t(y_t)) / 2`. That value is still discrete (atoms, ties) and
under-dispersed (variance below 1/12): at the true parameters of a 2-regime Poisson or Bernoulli model the
Shapiro-Wilk test rejects at 5 % in 60-100 % of data sets. The fit report's PIT/KS diagnostic used the plain
`F_t(y_t)` and rejected a correct Poisson model in every data set.

## Decision

Discrete supports (`count`, `binary`, `categorical`) use the randomized PIT (Dunn & Smyth 1996; Brockwell 2007)
`u_t = F_t(y_t - 1) + V_t (F_t(y_t) - F_t(y_t - 1))`, `V_t ~ U(0, 1)` i.i.d., `F_t(-1) = 0`. At the true parameters
`u_t` is exactly i.i.d. `U(0, 1)` whatever the category order. The draws are seeded
(`key_for(seed, PURPOSE_PSEUDO_RESID, draw)`; `seed=` keyword, `project.seed` in the CLI and the fit report);
`n_draws > 1` reports median statistics as a summary (not a calibrated p-value). The fit report's PIT histogram,
KS test and Ljung-Box use the same first draw. The mid-distribution value and the residual segment
`[Phi^-1(F_t(y_t - 1)), Phi^-1(F_t(y_t))]` are kept in `ResidualResult.extra` for plots only.

## Alternatives

- Keep the mid-PIT and calibrate the tests by simulation: needs a parametric bootstrap per report.
- Test the residual segments (interval-censored normality): no standard test, no Ljung-Box analogue.
- Average several randomizations into one residual: the average is again under-dispersed.

## Consequences

- Results are random given the data; they are reproducible for a fixed `seed`.
- `ResidualResult.kind` is `"randomized"` for discrete supports (was `"mid-distribution"`); the E14-T05 tests
  and the counts tutorial are amended. Continuous and Rosenblatt residuals are unchanged (bitwise).
- Block products get per-column residuals (discrete columns randomized) instead of being skipped.
