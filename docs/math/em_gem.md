# EM and GEM

<!-- Implements: FR-ES01, FR-ES02, FR-ES06, FR-ES07, FR-EM07, NFR-13, NFR-17 -->

Expectation-maximization on the expanded chain (EM, with phase pooling) and generalized EM on the explicit-duration engine (GEM, Guédon 2003) are peers of MAP behind one `Estimator` interface (ADR-0018).

## EM cross-check (`estimation/em.py`, E5-T06)

For the covariate-free `dt`-scaled Gaussian model with an Itô-corrected mean and geometric or negative-binomial durations, `em_fit` runs Baum-Welch as an
independent check on MAP (it ignores priors, so compare with `use_priors: false`; the registered `EMEstimator` honours
them, see MAP-EM below). With smoothed weights
$w_{t,i}$ and expected transition counts $\Xi = \sum_t \xi_t$:

$$
\hat m_i = \frac{\sum_t w_{t,i} y_t}{\sum_t w_{t,i}\Delta_t}, \quad
\hat\sigma_i^2 = \frac{\sum_t w_{t,i}(y_t - \hat m_i\Delta_t)^2/\Delta_t}{\sum_t w_{t,i}}, \quad
\hat\mu_i = \hat m_i + \tfrac12\hat\sigma_i^2,
$$

$\hat a_i = \text{leave}_i / (\text{leave}_i + \text{stay}_i)$ from the expected advance-or-exit and stay counts
of the regime's phase states, $\hat\lambda_i = -\log(1-\hat a_i)/\Delta$, and each jump row is the normalised
expected exit counts. The pair $(m, \sigma)$ is a bijective reparameterization of $(\mu, \sigma)$, so the
emission update is exact in one step. The log-likelihood is non-decreasing; covariates, Student-t, the explicit
engine, order above 1 and irregular grids raise `ConfigError`.

## EM (`estimation.method: em`)

`EMEstimator` (registry kind `estimator`, ADR-0018) runs Baum-Welch on the expanded engine: one `expanded_estep`
and the closed-form M-steps per iteration, compiled as one function. M-steps: emissions through the family's
`sufficient_stats` / `m_step` (Gaussian diagonal and full, Poisson, Bernoulli, Categorical); the phase advance
`a_k = advance_k / occupancy_k`, `rate = -log(1 - a_k) / dt` (geometric / negative-binomial durations, constant
step); the jump rows `pi_rj ~ jump[r, j]` (+ the Dirichlet pseudo-counts `alpha - 1` when `use_priors`), also under a
topology (`transition.a`); `initial_state: free` from `gamma1`. `fixed` entries are kept and `bounded` ones clipped.
The monitored objective, the log-likelihood (or the log-posterior `loglik + log p` with `use_priors`, ST-72), is
non-decreasing (`HSMMKIT_DEBUG=1` raises on a decrease beyond `1e-10`); it stops when the gain is
`<= tol_f max(1, |objective|)` or at `max_iter`. Multi-start uses MAP's init methods and keys, the best final
objective wins.

**ECM.** A block without a closed form (covariate links, irregular steps, families whose `m_step` is `None` such as
Student-t, tied or ordered parameters) is updated by maximizing its expected complete-data log-likelihood with the
other blocks fixed: `Q_e = sum gamma log f`, `Q_d = sum (stay log(1-a) + advance log a)`, `Q_pi = sum jump log pi`
(per-step counts from `expanded_estep(..., keep_per_t=True)`), plus `log p(theta)` with priors. Each block takes
`estimation.em.ecm.inner_iter` (default 5) BFGS steps on its slice of `u`; a step is accepted only if `Q` (+ `log p`)
evaluated at the candidate increases, so the monitored log-posterior stays monotone. `FitResult.diagnostics["em"]` names `closed-form` / `ecm` / `fixed` per block.

**Tempering.** `estimation.em.tempering: {enabled, beta0, steps}` runs the first `steps` E-steps on `beta * ell`,
`beta_k = beta0^(1 - k/steps)` (deterministic annealing), then `beta = 1`; monotonicity is checked from `beta = 1` on.
`estimation.em.warm_start_from: map` runs EM from the best MAP start instead of the configured restarts (parity suite).
**MAP-EM (`use_priors`, ST-72).** No configured prior is dropped. The closed forms honour the Dirichlet priors of the
jump rows and of the initial distribution (pseudo-counts `alpha - 1`); a block with any other configured prior (a
Normal or LogNormal prior on an emission or duration parameter, a Normal prior on jump coefficients) is routed to ECM
(`block_plan(spec, pb, use_priors)`), which maximizes `Q + log p` of the block (its ParamSpec priors plus the
component's extra prior, as the MAP objective; no `log|J|`, ADR-0028). A non-Dirichlet prior on the initial
distribution is refused (`ConfigError`). GEM routes a geometric member with a prior to its Newton path. The monitored
quantity is the log-posterior `loglik + log p(theta)`: monotonicity (debug), convergence (`|Δ| <= tol_f max(1, |·|)`)
and the restart ranking use it, and `FitResult.objective = -(loglik + log p)`, the objective of `method: map`, so EM and
MAP with the same priors reach the same optimum and report the same objective. `restarts["loglik_trace"]` keeps the
log-likelihood, which may fall under prior shrinkage. `bounded` closed-form results are clipped, which is exact for
separable `Q` only. The inner optimizer is `jax.scipy.optimize` BFGS (not L-BFGS). Parity of EM with MAP:
`docs/generated/estimator_parity.md`.

`FitResult(estimator="em")` has the same fields as a MAP result and `restarts` gains `loglik_trace`.

## GEM (`estimation.method: gem`, explicit engine)

`GEMEstimator` (registry kind `estimator`) is EM on the explicit-duration engine (Guedon 2003): `explicit_estep`
gives the segment counts `eta` (complete segments), `eta_censored` (the final segment covering `T`) and `eta_first`
(the residual-life first segment under `left_censored`), the jump counts `xi` and `rho_post`. M-steps: emissions as
for EM (closed form, else ECM); jumps `pi_ij ~ xi_ij` (+ Dirichlet pseudo-counts under `use_priors`; also under a
topology); `initial_state: free` from `rho_post`; geometric durations
`a = n_done / (n_done + sum (d - 1)(eta + eta_first + eta_censored))`, `rate = -log(1 - a)/dt`.

**Nonparametric pmf with censoring.** With `S(d) = sum_{d' >= d} p(d')`,
`Q(p) = sum_d c_d log p_d + sum_d w_d log S(d) - n_first log mu(p)`, `c = eta (+ alpha - 1)`,
`w = eta_censored + eta_first`, `mu = sum d p_d`. Jensen on `log S` and the tangent of the convex `-log mu` give the
minorizer `p_d = (c_d + p0_d sum_{d' <= d} w_{d'} / S0(d')) / (nu + lambda d)`, `lambda = n_first / mu0`, `nu` from
`sum p = 1` by bisection; it is iterated to `||dp||_1 < 1e-12` (at most 200 steps) and never decreases `Q`
(without censoring it is `p ~ eta`). A segment that is both first and last is counted as a plain survival term
(an approximation, negligible for `T >> D_max`). Left-censoring needs `initial_state: free`: otherwise the engine sets
the first-segment law to the stationary occupancy of the jump matrix, which the M-steps do not model (the log-likelihood is then not monotone). Geometric durations ignore the truncation at `d_max` (warning above 1e-6
mass beyond it); absorbing regimes keep their pmf row. All other duration families (gamma, Weibull, lognormal, Poisson, negative binomial) and every member of a
per-state mix are updated by weighted maximum likelihood: the expected objective `Q_member` (complete, censored
and residual first segments on the member's rows of the counts, `+ log p` under priors) is minimized over
the member's unconstrained coordinates by `estimation.newton.newton_minimize` (modified Newton steps with
`max(|lambda|, 1e-6)` eigenvalues, step halving, at most 30 iterations; central differences of the gradient where
the objective has no second derivative, as the incomplete gamma; BFGS fallback when Newton stalls). With entry-time
duration covariates the counts per segment start (`eta_entry`) enter and `(phi, c)` is updated together.
Transition covariates, duration-dependent jumps, tempering and tied / ordered transition parameters are refused
with a `ConfigError`. `diagnostics["gem"]` names the method per block.

## E-step accumulators (expanded engine)

`engine.estep.expanded_estep` computes everything EM and VB need that is not a family sufficient statistic from one
forward pass and one fused backward / accumulation scan. With the pairwise posterior of a step,

$$\xi_t(s,s') = \exp\big(\log\alpha_{t-1}(s) + \log A_t(s,s') + \ell_t(s') + \log\beta_t(s') - \ell\big),$$

the `(S, S)` matrix of the current step is reduced at once with the static index arrays of the state space and added
to the carry; `(T, S, S)` is never formed (the program holds `alpha (T, S)`, the per-regime emissions `(T, N)` and
the regime marginals). Over the valid transitions of every sequence:

| Statistic | Definition |
|---|---|
| `stay[k]` | `sum xi_t(s, s)` over the states `s` of duration-rate row `k` |
| `advance[k]` | the other mass leaving `s`: the phase advance and the exits of the last phase |
| `occupancy[k]` | `sum gamma_{t-1}(s)` over the same states, so `stay + advance = occupancy` |
| `jump[r, j]` | `sum xi_t(s, entry(r, j))` over the last-phase states of jump-matrix row `r` |
| `gamma1[g]` | the first-step posterior summed over the sequences of initial group `g` |
| `gamma_regime` | regime marginals `(B, T, N)`, 0 on padding |

Tempered EM (`beta_temper = beta < 1`) runs the pass on `beta * ell`; `loglik` is always the untempered value.

## E-step accumulators (explicit-duration engine)

`engine.estep_explicit.explicit_estep` accumulates, inside scans over the segment start `s` (never as a
`(T, N, D_max)` table), the expected segment and jump counts of the segmental recursion:

| Statistic | Definition |
|---|---|
| `eta[j, d]` | expected complete segments of regime `j` and duration `d` (`s + d < T`) |
| `eta_censored[j, d]` | the segment covering `T`, by elapsed `d = T - s` (survival term) |
| `eta_first[j, d]` | closed left-censored first segments (residual-life pmf) |
| `xi[i, j]` | expected jumps `i -> j` |
| `gamma_regime`, `rho_post` | regime marginals and the first-segment regime posterior per initial group |
| `eta_entry`, `eta_entry_censored` | per-start segment counts, only with entry-time duration covariates |

Mass balance: `sum d (eta + eta_censored + eta_first) = T`; `sum_j xi[i, j] = sum_d (eta + eta_first)[i, d]`.
Duration-dependent jumps are handled by the expanded `(regime, elapsed)` chain (`expanded_estep`).

## Symbols and code names

| Math | Code |
|---|---|
| EM / ECM | `estimation.em.EMEstimator`, `estimation.mstep` |
| GEM | `estimation.gem.GEMEstimator`, `censored_pmf`, `estimation.newton.newton_minimize` |
| E-step counts | `engine.estep.expanded_estep`, `ExpandedEStats` |
| segment posteriors `\eta` | `engine.estep` (explicit engine) |
| tempering `\beta` | `estimation.em.EmCfg.tempering` |
