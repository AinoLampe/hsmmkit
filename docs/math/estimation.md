# Estimation

MAP estimation (ADR-0005) maximizes the log-posterior of $\theta$, searching over the unconstrained
parameterization `u` (parameters section):

$$
\hat{u} = \arg\max_u \; \log p(y_{1:T} \mid \theta = g(u)) + \log p_{\text{prior}}(g(u)), \qquad \hat\theta = g(\hat u)
$$

The objective has no change-of-variables term (ADR-0028): the mode of a density is invariant under a
bijection only when the density itself is not transformed, so $\hat\theta$ is the mode of $p(\theta \mid y)$
whatever bijector `g` is used. Adding $\log|\det \partial\theta/\partial u|$ would give the mode of the
density of `u` instead, which depends on the parametrization and acts as a hidden prior (an implicit
$\mathrm{Dirichlet}(2)$ on every `simplex_ref` row, $\log\sigma(u)$ on every `softplus` parameter). Without
priors (`mode: none` on every parameter) MAP therefore equals the MLE.

## The objective (E5-T01)

`estimation/objective.py` builds the scalar the optimizers minimize, for any family and engine:

$$
J(u) = -\ell(\theta(u)) - \log p(\theta(u)) \quad(\text{MAP}),
\qquad J(u) = -\ell(\theta(u)) \quad(\text{MLE, } \texttt{use\_priors=False}).
$$

$\ell$ is `engine.loglik` and $\log p$ is `ParamManager.log_prior` plus the transition model's own extra term
(the Dirichlet prior on the jump matrix when covariate logits are configured). Only the MCMC estimator, which
samples `u`, adds the change of variables $-\log|\det \partial\theta/\partial u|$
(`make_objective(..., log_det_jacobian=True)`). `make_objective(spec, space, engine,
manager, data, use_priors)` returns an `Objective` with jitted `value(u)` and `value_and_grad(u)`; `spec`,
`engine` and `manager` are static, `space` and `data` are pytree arguments. Passing another dataset of the same
shapes (`value_and_grad(u, data=fold)`) reuses the compilation: the static bookkeeping in `PreparedDataset`
(`times`, `prep_stats`, `snapshot_ids`) never reaches an engine and is replaced by constants before the call.
`check_finite(J, g, u, names)` raises `NumericalError` naming the first non-finite gradient coordinate.

## Optimizers (E5-T02)

`estimation/optimizers.py`'s `minimize(objective, u0, cfg, log) -> RunRecord` drives one run from one starting
point. `cfg.optimizer` selects the algorithm:

- `lbfgs` (default): `optax.lbfgs` with a zoom line search (`optax.scale_by_zoom_linesearch`,
  `max_linesearch_steps=20`), driven by the `value_and_grad_from_state` idiom so the line search's own
  evaluations at the accepted point are reused rather than recomputed.
- `adam`: learning rate `1e-2` under `optax.cosine_decay_schedule` to `0` over `cfg.max_iter` steps. Its
  convergence tests are only evaluated every 10 iterations (its per-step objective is noisier than
  lbfgs's line-search-verified one); disabled entirely (`tol_f`/`tol_g` at or below zero) it simply runs
  the full decay schedule, which is how a "ground truth" reference run is obtained in practice — with
  early stopping enabled, a decaying-to-zero step size makes `|\Delta J| \le \texttt{tol\_f}` trivially
  true near the end of *any* fixed-length run regardless of how close `u` actually is to the optimum.

Convergence, checked once per iteration for `lbfgs` and every 10th for `adam`:

$$
|\Delta J| \le \texttt{tol\_f} \cdot \max(1, |J|) \quad\text{(`reason="tol_f"`)}, \qquad
\lVert \nabla J \rVert_\infty \le \texttt{tol\_g} \quad\text{(`reason="tol_g"`)},
$$

else the run stops at `cfg.max_iter` with `converged=False, reason="max_iter"`. A non-finite `J` or
gradient at any iteration aborts the run — never raises — returning the last known-finite `u` with
`reason="non_finite"` (or `"non_finite_start"` when `u0` itself is already non-finite). The whole
optimizer update (line search included) is fused into one `jax.jit`-ed step per iteration, since an
unfused, eagerly-dispatched line search dominates the wall clock otherwise. `minimize` has no randomness
and never touches an RNG key: identical inputs give bitwise identical output.

## Initialization and multi-start (E5-T03)

`estimation/init.py` builds a starting `theta` (constrained space) for one restart, from three
methods (`estimation.init` config, cycled over `estimation.restarts`):

- `rolling_kmeans(data, spec, key)`: clusters a 21-step rolling scale estimate
  (`sqrt(mean(y^2) / nominal_dt)`) into `n_states` regimes via 1-D k-means (k-means++
  seeding, 20 iterations; deterministic from `key` via a derived NumPy seed). Cluster centers, sorted
  ascending, become `sigma` (or `s`); the cluster mean of `y / nominal_dt` becomes `mu`/`m`; each
  cluster's mean run length (steps, via run-length encoding) becomes the duration params through
  `spec.duration.init_from_mean_sojourn`; an order-1 empirical run-boundary transition matrix
  (Laplace-smoothed) becomes `transition.pi_rows`, broadcasting the same per-current-state row to every
  memory-tuple row at `order > 1` (the label sequence alone cannot identify true higher-order
  conditionals). Everything else (coefficients, covariate-conditioned transition logits, `nu`, ...) keeps
  its config baseline.
- `lattice_jitter(spec, key)`: the config's own `init`/lattice values, with every `mode == "free"` entry
  jittered by about 10% -- multiplicative (`exp(0.1 eps)`) for `positive`, the same shifted by `2` for
  `nu_gt_2` (`2 + (value - 2) exp(0.1 eps)`, since scaling `nu` itself can jitter it below its `> 2`
  floor), additive-proportional for `real`. `constraint="increasing"` and simplex-domain specs
  (`transition.pi_rows`, nonparametric-duration `logits`) are left untouched, since jitter could break
  the ordering the `increasing` bijector's inverse needs, or land outside the simplex.
- `random(data, spec, key)`: scale-free and clock-neutral via `s = sd(observations) / sqrt(nominal_dt)`
  (the ticket text omits `data` from this method's signature, but the formula needs it -- resolved as a
  ticket self-inconsistency, CLAUDE.md §10). `sigma ~ U[0.25, 4] s` (sorted), `mu ~ U[-1, 1] s`, mean
  sojourn `~ LogU[5, 250]` steps via `init_from_mean_sojourn`, no-covariate jump logits `~ N(0, 0.5)`
  (`transition.pi_rows` via `softmax(concat([0], u))`, `transition.a` directly), coefficient blocks
  (`emission.gamma`/`delta`, `duration.c`, `transition.b`) `~ N(0, 0.1)`.

`estimation/map.py`'s `fit(spec, data, cfg, seed) -> FitResult` builds the engine and state space from
`spec.engine` itself, runs `cfg.restarts` sequential `minimize` calls (deterministic order, each with its
own `key_for(seed, restart_idx)`), and keeps the best finite-objective run. If
`model.lattice.has_identifiability_guard(spec)` is false (no `constraint="increasing"` and no fully fixed
emission location/scale), the winner is relabelled by ascending `sigma`/`s`
(`model.lattice.post_sort_states`) with a warning, since the label ordering is otherwise arbitrary.

## Diagnostics and standard errors (E5-T04)

`estimation/report.py`'s `diagnose(fit, spec, space, engine, data) -> dict` computes the concept's
mandatory post-fit checks, each entry `{"value": ..., "warning": str | None}`:

- `regime_occupancy`: mean smoothed regime marginal; warns below `0.02` per state.
- `posterior_mean_duration` / `posterior_mean_duration_ratio`: mean sojourn per regime on the Viterbi path vs.
  the mean of the sojourn law the decoder uses, in steps (`spec.duration.mean_sojourn(theta, nominal_dt) /
  nominal_dt`; under the explicit engine the `D_max`-truncated, renormalized pmf; duration covariates at their
  baseline). The empirical mean is the steps spent in the regime divided by its completed sojourns: the last
  segment is right-censored and adds steps but no sojourn (the censored-data estimator, ST-74). It is
  consistent, and `E[time] / E[exits]` is exact for a stationary start; one window's value is a ratio estimate
  with an upward bias of order `1 / exits` (about +5 % at mean / T = 0.1). Averaging segment lengths instead is
  biased downward by about `mean / T` (the two window edges cut sojourns short). A regime with fewer than 3
  completed sojourns reports `None` and a warning (an absorbing regime reports `None` without one).
- `pit_hist` / `pit_ks_statistic` / `pit_ks_pvalue`: a 10-bin histogram and Kolmogorov-Smirnov test of
  the one-step-ahead PIT values against `Uniform(0, 1)` (`evaluation/metrics/predictive.py`, shared with
  E7-T01). `pit_values` needs the emission family's `cdf` (added alongside `log_prob`/`sample` on
  `EmissionFamily`); single-series only (`series=0` by default).
- `ljung_box`: `{lag: (Q, p_value)}` at lags 10 and 20 on the Rosenblatt residuals
  `Phi^{-1}(\text{PIT}_t)` (own implementation, `jax.scipy.special.gammainc` for the chi-square p-value
  -- no `scipy` runtime dependency).
- `ordering_check` / `label_switching_risk`: whether `sigma`/`s` is ascending, and whether that matters
  (it doesn't if `has_identifiability_guard(spec)`).
- `restart_dispersion`: absolute gap in nats between the best two restart objectives (negative log-likelihoods or
  log-posteriors; `-ELBO` for VB, where it is an ELBO difference; MCMC reports its MAP start's restarts); warns
  above 2 nats (`diagnose(..., restart_gap_nats=2.0)`). Only converged restarts count when at least two did. An
  absolute gap does not depend on `T` or on the units of the data, which a relative gap did (ST-73, ADR-0029).
- `timings`: total and per-restart wall time, restart count.

`std_errors(objective, u_hat, manager) -> dict[str, Array] | None`: `H = hessian(objective.value)(u_hat)`
is the observed information (`objective.value` is already the negative log-posterior/-likelihood, so no
sign flip); `Cov_u = inv(H)`; the delta method (`Cov_theta = J Cov_u J^T`, `J = jacfwd(manager.unflatten)`)
gives one SE array per `theta` key, shaped like that parameter. Returns `None` (not an exception) when
`H`'s smallest eigenvalue is non-positive or non-finite.

## Other estimators

EM and GEM: [EM and GEM](em_gem.md); variational Bayes: [VB](vb.md); MCMC: [MCMC](mcmc.md); posterior paths:
[FFBS](ffbs.md); several sequences: [batches](batching.md); constraints from labels:
[supervision](supervision.md).

## Symbols and code names

| Math | Code |
|---|---|
| `\hat u` | `FitResult.uparams` |
| objective | `estimation.objective.make_objective`, `value_and_grad` |
| fit | `hsmmkit.estimation.fit(spec, data, cfg, seed)` |
| restarts | `FitResult.restarts` (one row per start) |
| standard errors | `estimation.report.std_errors` |
| EM | `estimation.em.EMEstimator`, `em_fit`, `estimation.mstep` |
| MCMC | `estimation.mcmc.MCMCEstimator`, `estimation.gibbs.run_gibbs`, `estimation.relabel.relabel_draws`, `interop.arviz.to_inference_data` |
| GEM | `estimation.gem.GEMEstimator`, `censored_pmf`, `estimation.newton.newton_minimize` |
| E-step counts | `engine.estep.expanded_estep`, `ExpandedEStats` |
