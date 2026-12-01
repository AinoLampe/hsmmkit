# Forward-filtering backward-sampling

<!-- Implements: FR-ES03 -->

Exact posterior regime paths for both engines; used by `decode(..., samples=R)`, the blocked Gibbs sampler and the posterior predictive checks.

## Posterior path sampling (FFBS)

`engine.ffbs` draws exact posterior regime paths. Expanded engine: `s_T ~ softmax(alpha_T)`, then backwards
`P(s_{t-1} = s | s_t) ~ alpha_{t-1}(s) A_t(s, s_t)` (the step matrix is built once and shared by all samples).
Explicit engine: the last segment `(s, j)` is drawn from `inner + term` (right-censored), then the previous segment
`(i, d)` of a segment starting at `tau` with probability `~ g[tau - d, i] p(d) exp(C[tau, i]) pi_tau[i, j]`, until
`tau = 0`. `decode(..., samples=R, seed=s)` returns `path_samples (R, T)` and
`boundary_prob[t]` = fraction of samples with a regime change between `t - 1` and `t`.

## Symbols and code names

| Math | Code |
|---|---|
| sampled path `z^{(r)}_{1:T}` | `PosteriorResult.path_samples` `(R, T)` |
| boundary probability | `PosteriorResult.boundary_prob`, `inference.decode.boundary_probability` |
| sampler | `engine.ffbs.ffbs_expanded`, `ffbs_explicit` |
