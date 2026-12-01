# ADR-0026: Online parameter updates — recursive EM (Cappé & Moulines) on the expanded engine

Status: accepted (E13-T08). Decision: **go** for E15-T05 with the Cappé–Moulines online EM on the
**expanded engine**, closed-form components only, `kappa = 0.6` (amended in E15-T05; the spike's best value was 0.7).
Implemented by: E13-T08, E15-T05.

## Context

`OnlineFilter` (E15-T01) filters with fixed parameters. Streams drift, and a user may want the parameters to follow
the data. The requirement (FR-ON05) is an *optional*, deterministic update that builds on the filter and on the EM
sufficient statistics (E13-T01a / E13-T02a) without a second inference code path.

The recursion (Cappé & Moulines 2009; Cappé 2011) keeps running expected sufficient statistics. With the filter
`alpha_t`, the backward kernel `phi_t(i | j) = alpha_{t-1}(i) A_ij / sum_i' alpha_{t-1}(i') A_i'j`, the step
`g_t = t^-kappa`, `kappa in (0.5, 1]`, and the per-step statistics `s(i, j, y_t)`:

```
rho_t(j) = sum_i phi_t(i | j) [ (1 - g_t) rho_{t-1}(i) + g_t s(i, j, y_t) ]
S_t      = sum_j alpha_t(j) rho_t(j)        theta_t = m_step(S_t)  for t >= t_min
```

`spikes/online_em.py` is a NumPy prototype of exactly this for Gaussian emissions and geometric durations
(`A_ii = 1 - a_i`, `A_ij = a_i pi_ij`; the M-step maps the transition counts back to `(a_i, pi_ij)` as
`estimation.em` does). `tests/spikes/test_e13_t08_online_em.py` (slow marker) carries the evidence below.

## Evidence (prototype, 2 regimes, mean sojourn 25, rough start: means and scales off by 30 %)

| Check | Result |
|---|---|
| Frozen parameters, `g_t = 1/t` (the fastest admissible decay): `t S_t` vs the offline expected statistics | equal to `1e-8` against an independent NumPy forward-backward, and to `3e-12` (relative; the test asserts 1 %) against `expanded_estep` (`gamma_regime`, `stay`): the recursion is *exact* for fixed `theta`, which is the "reproduces offline EM statistics" requirement |
| Tracking a regime-1 `sigma` that drifts +50 % over `T = 20 000` (mean abs. relative error after `t = 2000`, 5 seeds; `python spikes/online_em.py` prints the table) | `kappa = 0.7`: 2.1 - 3.5 %; `0.6`: 3.4 - 4.3 %; `0.8`: 3.1 - 4.4 %; `0.55`: 4.4 - 5.1 %; **`kappa = 1`: 9.2 - 11.2 %** (no forgetting: the average lags the drift and misses the 10 % bound in 4 of 5 seeds) |
| Stationary data, `kappa = 1`, one pass over `T = 20 000` | `sigma = (0.502, 1.205)` for truth `(0.5, 1.2)`, means `(-0.002, 1.492)` for `(0, 1.5)` |
| Cost of the NumPy prototype | `O(N^2 K)` per step with `K = N^2 + 3 N`; 49 microseconds per step for `N = 2` (pure NumPy, one CPU core) |

## Decisions

1. **Algorithm: Cappé–Moulines online EM.** Alternatives considered: *mini-batch / block EM* (re-run the E-step on a
   window every `m` steps: simple and reuses `expanded_estep`, but it is not a per-step update, doubles the code
   paths and forgets with a hard window); *SGD on the filtered log-likelihood* (works for families without a closed
   M-step but needs forward sensitivities `O(S p)` per step and step-size tuning per parameter scale). Block EM is
   kept as a possible follow-up for non-closed-form components; SGD is not planned.
2. **Supported components (E15-T05).** Expanded engine only. Updated online: every component the batch EM updates in
   closed form (the same capability discovery as `EMEstimator`): emission families with `sufficient_stats` /
   `m_step` (Gaussian diagonal and full, Poisson, Bernoulli, categorical, MS-AR and products of them; finite mixtures with several components return no statistics without the parameters and stay frozen;
   Student-t returns `None` and stays frozen), geometric and fixed-`r` negative-binomial durations (stay / advance
   counts per rate row through `estimation.mstep.phase_mstep`, not through a duration `m_step`), jump matrices and
   the initial distribution (frozen after the
   first step: it does not matter on a stream). **Frozen at the fitted values:** components without a closed-form
   M-step (`m_step` returns `None`), covariate links (`gamma`, `delta`, `a`, `b`, `c`: no closed form), priors
   (online EM is the maximum-likelihood recursion; `use_priors` is ignored with a warning), and everything on the
   **explicit engine** — its `(regime, elapsed)` state would make `rho` `(N D_max, K)` and the update
   `O((N D_max)^2 K)` per step, and nonparametric duration pmfs have no per-step form. `duration_conditioning` other than `current` is out
   of scope too (batch EM refuses it as well). An unsupported model raises a `ConfigError` naming the component.
3. **Defaults.** `kappa = 0.7` for the lowest drift-tracking error, **amended in E15-T05 to `0.6`**: the
   implementation measured the response to a step change of a scale (`1.2 -> 1.8`, step at `t = 2000` / `3000`, three
   seeds): `kappa = 0.6` reaches 90 % of the step within 25-225 steps, `kappa = 0.7` needs 150-850, above the
   500-step bound of E15-T05's AC1, while the linear-drift error is 3.5 % (0.6) vs 2.1 % (0.7), both far below 10 %
   (`kappa = 1` is allowed and means "stationary data"), burn-in `t_min = max(500, 25 * n_free)` observations with the parameters held fixed while
   the statistics accumulate, `update_every = 1` (an integer `> 1` runs the M-step every `k` observations and counts
   observations, never calls), an M-step entry that is not finite (a regime whose weight underflowed gives 0/0) keeps its previous value. Configuration under `online.em: {kappa, burn_in,
   update_every}`; absent = no online updates (the current behaviour).
4. **`OnlineState` layout (state version 2).** Added to the arrays of `state.safetensors`: `rho (S, K)` float64
   (`K` = size of the statistics vector: the rate-row stay / advance counts and the jump counts of the state
   space's `rate_index_of` / `row_of_state` layout plus the family statistics; the prototype's `N^2` counts are the
   geometric-only special case),
   `stats (K,)`, `u (n_free,)` the *current* unconstrained parameter vector, and the integer `n_updates`; the
   metadata gains `online_em: {kappa, burn_in, update_every}`. Size `8 (S K + K + n_free)` bytes, e.g. `S = 6`,
   `K = 40`: about 2 kB. `spec_hash` is **not** changed and keeps being the hash of the *original fit* (it includes
   the parameter values, `online/state.py`): a state loads only against the fit it came from, and the saved `u`
   then overrides that fit's parameters. E15-T05 must make `OnlineFilter` and `load_state` apply `u` over the fit's
   parameters, bump `STATE_VERSION` to 2, **read and check the version on load** (reject unknown versions; a
   version-1 state loads without online EM and with the fit's parameters).
5. **Reproducibility.** The update is part of the single jitted `OnlineFilter.update` step (same function for
   `push` and `push_many`), so streaming one row at a time, `push_many` and a save / load round trip in the middle
   are **bitwise equal** to each other; the schedule counts observations (`t`), not calls. Equality with the *offline*
   E-step is numerical (`1e-8`, different summation order), not bitwise: the offline-filter bitwise guarantee of
   E15-T01 holds for fixed parameters only (`online.em` absent).
6. **Drift detection and alerts.** The alert rules of E15-T03 keep reading regime probabilities and are unchanged.
   The parameter trajectory is exposed instead: `OnlineStep` gains `theta_change` (`||u_t - u_{t-1}||_2`, `0`
   before `t_min`) and the stream CLI can emit the current constrained parameters with `--emit-params`. A
   parameter-drift alert (relative change over a window above a tolerance) is a follow-up, not part of E15-T05.

## Complexity

| Quantity | Cost per observation |
|---|---|
| Filter (E15-T01) | `O(S^2)` dense, less with the structured `transition_fn` |
| `rho` update `phi^T rho` | `O(S^2 K)` (dense); the transition / rate columns are one-hot per `(i, j)`, so only the family block needs the full product |
| `S_t` and M-step | `O(S K)` and the family's closed form (`O(N M^2)` for a full covariance) |
| Memory | `O(S K)` |

## Consequences

* E15-T05 implements decision 1-6 with the existing `m_step` / `sufficient_stats` protocol methods and adds no
  dependency; its acceptance tests are the prototype's: tracking error `< 10 %` on the drifting-`sigma` series,
  exactness for frozen parameters against `expanded_estep`, stream equality (push / `push_many` / save / load).
* The explicit engine, covariate links and non-closed-form families stay frozen online; users who need them refit
  (the walk-forward / backtest path) or wait for the block-EM follow-up.
* `kappa` is data dependent (forgetting horizon `~ t^kappa`): the guide must say that a smaller `kappa` follows
  faster drift and is noisier, and that `kappa = 1` converges to the batch fixed point on stationary data.
