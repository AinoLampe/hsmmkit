# E18-T01 — Explicit-engine predictive distribution and simulation with covariates, left-censoring and duration-dependent jumps

| Repo | Size | Requirements | Milestone | Concept refs |
|---|---|---|---|---|
| hsmmkit | M | FR-EV05, FR-EV06, FR-DU03, FR-DU04 | post-0.5.0 (follow-up of E16-T05; not part of the Part II index of `10-OVERVIEW`) | Part II FR-EV05 / FR-EV06 (bootstrap, pseudo-residuals, predictive checks); ADR-0007; E14-T04, E14-T05, E12-T04, E12-T05 |

## Goal
Make PIT values, pseudo-residuals, the PIT block of the fit report and the parametric bootstrap / posterior predictive checks work for explicit-duration models that use covariates, left-censoring or duration-dependent jumps.

## Context (self-contained)
E16-T05 added two explicit-engine capabilities with deliberately narrow scope:

1. `hsmmkit.engine.explicit_duration.predictive_regime_probs(posterior, theta, spec, data) -> (T, N)`, the one-step predictive regime law `P(z_t = k | y_{1:t-1})`, dispatched from `evaluation.metrics.predictive.predictive_regime_probs` when `posterior.engine == "explicit"`. With the forward table `alpha_{t-1}(j, e)` (state index `j * D_max + e - 1`, the filtered law over `(regime, elapsed)`), the sojourn hazard `h_j(e) = p_j(e) / P(D_j >= e)` (`model.duration.hazard.hazard` of the renormalized `log_pmf`) and the jump matrix `pi` (zero diagonal; absorbing regimes have hazard 0):

   `P(z_t = k) = sum_{j,e} alpha_{t-1}(j, e) [ (1 - h_j(e)) 1[j = k] + h_j(e) pi_jk ]`, and for `t = 1` the initial regime law.

   It raises `ConfigError` for: transition or duration covariates, `duration_dependent_jumps`, `left_censored`, and a chunked posterior (collapsed over elapsed time).
2. `inference.simulate._simulate_explicit_path` (used by `simulate_paths` for `spec.engine == "explicit"`, hence by `Project.bootstrap` and `ppc`): draws a sojourn from the pmf, then a jump from `pi`; absorbing regimes stay. It raises `ConfigError` for duration covariates and duration-dependent jumps, and a left-censored model simulates a full first sojourn instead of the residual life.

Consequences today: for such models `diagnose()` / `Project.fit(write=True)` write `fit_report.json` without the PIT block (warning `diagnostics_unavailable`), `pseudo_residuals` is skipped with a note, and `Project.bootstrap` / `ppc` refuse duration covariates and duration-dependent jumps. Nothing is silently wrong; the gap is coverage.

**Predictive law, to be implemented** (conventions of the engine: `_log_jump` rows and entry-time duration links are indexed by the *segment start*; verify each point against the enumeration reference before relying on it):

* *Covariates.* The running segment of cell `(j, e)` at step `t-1` started at `s = t - e` (code index). Its hazard uses the pmf at the entry covariates of that start, `p_j^{(z_d[s])}`; the jump at step `t` uses `pi_t = jump_probs(theta, z_pi[t], layout)` (the matrix of a segment *starting* at `t`). Implement as a gather over `(T, N, D_max)` start indices (same memory as the forward table; no new `(T, S, S)` array), or in a scan with a ring buffer of the last `D_max` covariate rows when memory matters.
* *Left-censoring.* Cells whose segment started at the sequence start use the residual-life pmf `p^res_j(d) = S_j(d-1) / E[d_j]` (engine: `_build_inputs`), and `t = 1` uses the stationary-occupancy initial law `_log_rho(spec, theta, log_pmf0)`.
* *Duration-dependent jumps.* The jump out of a segment with elapsed `e` is `pi_jk(e)` (`spec.transition.jump_probs_dur`); the dd engine has its own forward (`engine/explicit_dd.py`): check its `log_alpha` layout first.
* *Chunked posterior.* Optional: compute the predictive inside the chunked scan, or keep the refusal and document it.

**Simulator, to be implemented:** entry-time duration covariates (draw the sojourn of a new segment from `family.log_pmf(theta, d_max, nominal_dt, z_d[start])`), `pi_jk(d)` for the elapsed `d` of the ended segment, residual-life first segment and stationary initial regime for `left_censored`.

## Creates
- `src/hsmmkit/engine/explicit_duration.py` (extend `predictive_regime_probs`; may move to `engine/explicit_predictive.py`), `src/hsmmkit/inference/simulate.py` (extend `_simulate_explicit_path`)
- `tests/reference/` pure NumPy oracle for the predictive law (enumeration of all state paths of a tiny model, as `tests/reference/ref_hsmm_dd.py` does for the dd engine)
- `tests/golden/test_e18_t01_explicit_predictive.py`, `tests/integration/test_e18_t01_explicit_simulation.py`
- docs: `docs/guide/core/adequacy.md` (what is available per model class), `docs/math/em_gem.md` untouched; `docs/math/model_selection.md` (predictive law with covariates), `docs/roadmap.md` (remove the open item), `changelog.d/E18-T01.feature.md`

## Acceptance criteria
1. For every combination of {no covariates, transition covariates, duration covariates, both} x {not censored, `left_censored`} x {constant jumps, duration-dependent jumps} on tiny models (`N <= 3`, `T <= 7`, `D_max <= 4`), `predictive_regime_probs` equals the enumeration oracle within 1e-8 (Part I Appendix D, engine vs reference).
2. With geometric durations (both engines represent them), the explicit predictive equals the expanded engine's for models with transition and duration covariates, within 1e-6 (the `D_max` truncation tolerance of the engine-equivalence row); `left_censored` explicit equals `initial_state: stationary` expanded.
3. `diagnose()` and `Project.fit(write=True)` now write the PIT block (`pit_hist`, `pit_ks_*`, `ljung_box`) for these models; `pseudo_residuals` returns `kind` `continuous` / `mid-distribution` instead of a skip note.
4. Calibration: on data simulated from a covariate-driven explicit model (fixed seeds, `T = 3000`) the PIT values pass a two-sided Kolmogorov-Smirnov bound `D <= 1.63 / sqrt(n)` for each of three seeds.
5. `simulate_paths` supports duration covariates, `pi(d)` and `left_censored` on the explicit engine: sojourn moments within 3 SE of the analytic pmf moments (Part I Appendix D, simulation moments), absorbing regimes still absorb; `Project.bootstrap` and `ppc` run on such a model (a smoke test with 3 replicates).
6. Models that stay unsupported (chunked posterior, if not implemented) still raise a `ConfigError` that names the reason; no test, tolerance or golden value is loosened or regenerated.

## Tests
Enumeration oracle (AC1), engine equivalence (AC2), report integration (AC3), calibration (AC4), simulation moments and smoke bootstrap (AC5). The explicit-engine predictive tests of E16-T05 (`tests/integration/test_e16_t05_explicit_predictive.py`, `..._explicit_simulation.py`) stay; the refusal tests for covariates and `left_censored` are replaced by the oracle tests.

## Out of scope
- The online filter for the explicit engine (roadmap item).
- `log_score_mixture` for explicit models: the future-step predictive (one more step of the same law with next-step covariates) is a natural follow-up, but needs `dt_next` / `z_emission_next` plumbing; do it only if it falls out of the implementation.
- Irregular grids in the explicit engine (ADR-0007).

## Connections
- Depends on: E16-T05 (first explicit predictive and simulator), E12-T04, E12-T05, E14-T04, E14-T05
- Blocks: nothing
- Relates to: E16-T05 (origin of the limitation), `docs/roadmap.md`, `spec/STATUS.md` Follow-ups
