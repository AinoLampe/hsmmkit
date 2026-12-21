# Deprecations

Deprecations are announced with a `DeprecationWarning` that names the removal version and are listed here
(policy: [ADR-0025](../adr/0025-deprecation-policy.md), from 0.3.0): a feature deprecated in `0.y` is removed no
earlier than `0.(y+2)`; callables use `hsmmkit.utils.deprecation.deprecated`, keys and options
`warn_deprecated`.

| Deprecated | Since | Removed in | Replacement |
|---|---|---|---|
| extra `hsmmkit[mcmc]` | 0.1.0 | 0.5.0 | `hsmmkit[bayes]` (the same packages: `numpyro`, `arviz`). The alias gave no runtime signal; it is already absent from `pyproject.toml`. |
| `hsmmkit.model.params.CholeskyDiagPrior` | 0.5.0 | 0.7.0 | `LkjPrior(eta=1.0, scale=...)`: the scalar prior on the standard deviations instead of `diag(L)` (ST-76). Config priors on `chol` already build `LkjPrior`. |

Nothing else is deprecated.
