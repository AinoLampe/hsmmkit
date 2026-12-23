# Variational Bayes

<!-- Implements: FR-ES04, FR-ES06, FR-EM07, NFR-13 -->

Mean-field variational Bayes over the parameters with the exact structured posterior over the states (`estimation.method: vb`).

## VB (`estimation.method: vb`)

`VBEstimator` is mean-field variational Bayes `q(theta) prod_b q(s_b)` for fully conjugate models. Given `q(theta)`
the optimal `q(s)` is the exact forward-backward posterior of the chain whose log-weights are the expected
log-parameters: `E_q[log f_i(y_t)]` for the emissions (`EmissionFamily.expected_log_prob`: Normal-Gamma per series
for the diagonal Gaussian, Normal-Wishart for the full one, Gamma for Poisson, Beta for Bernoulli, Dirichlet for
Categorical), `E[log a_k]` / `E[log(1 - a_k)]` for the phase advance (`a_k ~ Beta`, geometric and negative-binomial
durations at a constant step) and `psi(alpha_rj) - psi(sum alpha_r)` for the jump rows (Dirichlet over the allowed
targets). The weights are sub-normalized; the forward normalizer is `log Z~`, and
`ELBO = log Z~ - sum KL(q || prior)` is non-decreasing over the iterations (coordinate ascent: E-step, then
`q <- posterior(prior, expected counts)` from `ExpandedEStats`). A run starts from the point estimate of an
initialization method (one E-step there gives the first `q`); restarts follow MAP and the best final ELBO wins.
`FitResult.params` are the posterior means (`rate = a/b`, `scale = sqrt(b/a)`, `pi ~ alpha`, `a = a/(a+b)` through
`from_advance_prob`), `objective = -ELBO`, `loglik` the log-likelihood at those means, and
`diagnostics["vb"]` has `elbo_trace` and `q_params`. Priors are the weakly informative defaults (Gaussian priors
scaled to the data: `E[tau] = 1 / var(y)`, `kappa0 = 0.01`; Beta(1, 1); Dirichlet(1)); `use_priors: false` is
invalid; `diagnostics["vb"]["q_params"]` keep the run's state numbering (per-regime entries are renumbered like `params`).
Expanded engine; `initial_state: uniform` or `free` (a `Dirichlet(1)` posterior per initial-law row).

**VB-EM hybrid.** A block is conjugate only if its family has a conjugate prior, no covariate link, a constant step
and free, untied, unordered parameters. Every other block (covariate links, Student-t, irregular steps, fixed /
bounded / tied / ordered parameters) is a *point* block: its parameters are point estimates, updated by the ECM
conditional step on the expected counts of the current `q(s)`; the E-step uses its log-density at the point estimate
and the ELBO contains `log p(theta)` at the point estimate instead of a KL term (the bound of a partially
collapsed objective; it is still non-decreasing). `diagnostics["vb"]["treatment"]` lists `conjugate` / `point` per
component.

**Pruning and report.** After convergence a regime with expected occupancy `sum gamma / sum T` below
`estimation.vb.prune_below` (default 0.01) is listed in `FitResult.pruned_states` and
`diagnostics["vb"]["occupancy"]`, with a warning that suggests a smaller `n_states`; the model keeps its structure
and `decode` returns the pruned regimes in `PosteriorResult.pruned_states`. `FitResult.std_errors` holds the
posterior standard deviations of the conjugate blocks on the constrained scale (delta method for `eta`, `scale`
and `rate`). Agreement with MAP: `docs/generated/estimator_parity.md`.

## Symbols and code names

| Math | Code |
|---|---|
| ELBO | `FitResult.elbo`, `diagnostics["vb"]["elbo_trace"]` |
| `q(\theta)` | `estimation.vb.VBEstimator`, `diagnostics["vb"]["q_params"]` |
| pruning | `FitResult.pruned_states`, `diagnostics["vb"]["occupancy"]` |
| conjugate prior | `EmissionFamily.conjugate_prior` |
