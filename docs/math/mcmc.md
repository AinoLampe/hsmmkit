# MCMC

<!-- Implements: FR-ES05, FR-ES06, FR-IO03, NFR-17 -->

NUTS on the marginalized log-joint and blocked Gibbs (FFBS plus conjugate updates), through the `bayes` extra; draws are exported as ArviZ `InferenceData` (ADR-0024).

## MCMC (`estimation.method: mcmc`, `bayes` extra)

`MCMCEstimator` samples the marginal posterior of the parameters with NumPyro's NUTS. The states are marginalized
by the forward algorithm, so the target is `log_joint(u) = sum_b loglik_b(theta(u)) + log p(theta(u)) +
log|d theta / d u|`, the negated MAP objective (`use_priors: true` is required). Each chain starts from the MAP
optimum plus Gaussian jitter (`estimation.mcmc.jitter`) with the key `key_for(seed, PURPOSE_MCMC, chain)`; the same
seed, backend and library versions give identical draws. Options: `chains`, `warmup`, `draws`, `target_accept`,
`max_tree_depth`, `chain_method: sequential | vectorized`, `log_likelihood`.

**Priors.** A free unbounded parameter without a prior makes the posterior improper. With
`default_priors: true` (the default) these weakly informative priors are attached: real parameters
`Normal(0, 10 max(1, |init|))`, positive ones `LogNormal(mean log init, 3)`, `nu > 2` `LogNormal(log 10, 1.5)`, and
packed Cholesky factors `LkjPrior(eta=1, scale=LogNormal(0, 3))` (the standard deviations `LogNormal(0, 3)`, uniform
correlations; an `lkj` prior without `sd` keeps its `eta` and gets this scale prior); compact domains (simplex, interval, pmf) are proper already.
With `default_priors: false` the parameters without a prior are listed in a `ConfigError`.

**Output.** `FitResult.posterior_samples` is an ArviZ object (`DataTree` with ArviZ 1.x, `InferenceData` with 0.x):
`posterior` (one variable per `ParamSpec` name; dims `(chain, draw, regime, series, ...)`; jump parameters `(memory_row, target)`, duration covariate coefficients `(regime, covariate)`), `sample_stats`
(`diverging`, `tree_depth` (approximate: `round(log2(num_steps + 1))`), `energy`, `potential_energy`) and `log_likelihood` (per sequence). `params` are the
posterior means on the constrained scale, `std_errors` the posterior SDs, `diagnostics["mcmc"]` has `r_hat`,
`ess_bulk`, `ess_tail` per parameter, `divergences`, the sampler settings and the library versions. Without an
identifiability guard (an ordering constraint or fixed location / scale parameters) the posterior can be multimodal by
label switching: the draws are relabelled afterwards (below). See ADR-0024.

**Blocked Gibbs (`sampler: gibbs`).** For fully conjugate models (the components of `vb_treatment` all `conjugate`) one
sweep draws the state paths by FFBS (`engine.ffbs`, one draw per sequence), forms the statistics of the sampled
paths (one-hot regime weights; stay / advance / exit counts per rate and jump row) and draws every block from its
conjugate posterior (Normal-Gamma / Normal-Wishart, Gamma, Beta, Dirichlet; `sample_params` of the conjugate
classes). The chains are `vmap`ped in one `lax.scan`; the key of chain `c`, sweep `k` is
`fold_in(fold_in(key_for(seed, PURPOSE_MCMC, c), 2), k)`. The priors are those of VB (the sampler targets the posterior under the VB default priors, not under the
`default_priors` of NUTS; a block with ordered / fixed / user-prior parameters is not conjugate and is refused). The
chains start at the MAP optimum with the same jitter as NUTS. `keep_paths_every: k` adds a
`path_samples` group with the regime paths of every k-th draw. Non-conjugate components give a `ConfigError`
listing them and suggesting `nuts`.

**Relabelling.** `estimation.relabel.relabel_draws` maps every draw to the labelling closest to the MAP pivot: the
permutation `sigma` minimizes `sum_i ||f_sigma(i)(draw) - f_i(pivot)||^2` over the emission location parameters
standardized by the spread of the pivot's states (Hungarian matching, `evaluation.metrics.matching.hungarian`) and
is applied to all state-indexed blocks by `model.lattice.permute_states`; `diagnostics["mcmc"]["relabelled_fraction"]`
is the share of draws that moved.

## Symbols and code names

| Math | Code |
|---|---|
| NUTS | `estimation.mcmc.MCMCEstimator` |
| blocked Gibbs | `estimation.gibbs.run_gibbs` |
| relabelling | `estimation.relabel.relabel_draws` |
| draws | `FitResult.posterior_samples`, `interop.arviz.to_inference_data` |
