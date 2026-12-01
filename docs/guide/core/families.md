# Emission and duration families

<!-- Implements: FR-EM01, FR-EM02, FR-EM03, FR-EM04, FR-EM05, FR-EM06, FR-EM07, FR-EM08 -->

| Family | Observations | Notes |
|---|---|---|
| `gaussian` | `real`, `M >= 1` | `covariance: diag` or `full` (Cholesky), optional `dt` scaling of mean and covariance and an Ito correction of the mean, covariate links on mean and log scale |
| `student_t` | `real` | independent (`m`, `s`, `nu`) or joint (`mean`, `scale`/`chol`, `nu`); `nu` free, tied or fixed |
| `poisson` | `count` | log link, exposure `Delta_t` |
| `bernoulli` | `binary` | logit link |
| `categorical` | `categorical` | softmax link |
| `msar` | `real` | Markov-switching autoregression `MS-AR(p)`: per-state intercept or mean, AR coefficient matrices and covariance; own lags enter as emission covariates |
| `mixture` | any base family | per-state finite mixture with a static component count |
| `product` | blocks | independent blocks of series, each any registered family |

Applications add families (for example a geometric Brownian motion in the finance application, which is a
`gaussian` with `dt` scaling and an Ito correction) by registering them; see [Extending](../extending/index.md).
A family may implement `sufficient_stats` / `m_step` (closed-form EM) and `conjugate_prior` (variational Bayes and
Gibbs); the optional hooks answer `None` when absent and the estimators degrade to numerical M-steps or MAP. A
custom family is registered through an entry point and must pass `hsmmkit.testing.family_contract`
([plug-ins](../extending/plugins.md)).

The [generated families table](../../generated/families.md) lists every registered emission and duration family
with its support, M-step and conjugate-prior capability (it also lists the families of installed plug-ins).
