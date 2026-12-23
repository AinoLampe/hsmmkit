# ADR-0029: Restart dispersion as an absolute gap in nats

Status: accepted (audit ticket ST-73, owner-approved). Date: 2026-12-21. Amends the fit-report diagnostic of
concept §4.10 / E5-T04 ("warn if best two objectives differ by > 1 %").

## Context

`restart_dispersion` compared the two best restart objectives by their relative gap `|J2 - J1| / |J1|` and warned
above 1 %. The objectives are negative log-likelihoods (or log-posteriors): they grow linearly with `T`, can be
near 0 or negative for continuous densities, and shift by `T log c` when the data are rescaled by `c`. At
`T = 20 000` (`|J| ~ 30 000`) a gap of 300 nats -- overwhelming evidence of different modes -- went unflagged,
while near `|J| ~ 0` a gap of 1e-6 nats was flagged.

## Decision

The diagnostic reports the absolute gap `J2 - J1` in nats and warns above `restart_gap_nats = 2.0` (a likelihood
ratio of `e^2 ~ 7.4`: a posterior-density ratio for MAP, an ELBO difference for VB; close to `chi2_1(0.95) / 2`).
Only converged restarts count when at least two converged: a restart stopped by `max_iter` can sit many nats above
its optimum. The threshold is a keyword of `estimation.report.diagnose` (no config field).

## Alternatives

- Keep the relative rule: depends on `T` and the data units (the defect above).
- A threshold scaled to `tol_f max(1, |J|)`: the residual of converged restarts is orders of magnitude below 2 nats
  for every `T` in scope, so the scaling adds a knob without changing a flag.
- A BIC-type `0.5 log T`: restarts compare the same model, so no dimension penalty applies.

## Consequences

- The value of `restart_dispersion` changes meaning (nats instead of a fraction); the E5-T04 AC1 test is amended.
- The flag no longer depends on `T` or on the data units.
- Parameter dispersion between restarts of nearly equal objective (weak identifiability) is not reported: the
  restarts table keeps no per-restart parameters (follow-up in `spec/STATUS.md`).
