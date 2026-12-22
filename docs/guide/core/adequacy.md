# Model adequacy: pseudo-residuals and posterior predictive checks

<!-- Implements: FR-EV06 -->

`estimation.diagnostics` selects the adequacy sections that `hsmmkit fit` adds to `fit_report.json`
(`diagnostics.pseudo_residuals`, `diagnostics.ppc`); the default is `[pseudo_residuals]`.

```yaml
estimation:
  diagnostics: [pseudo_residuals, ppc]
  ppc_replicates: 200
```

## Pseudo-residuals

```python
from hsmmkit.selection import pseudo_residuals, shapiro_wilk

res = pseudo_residuals(fit, data)
res.table  # per series: n, shapiro_w, shapiro_p, Ljung-Box p of r and r^2 at lags 10 / 20
res.qq  # theoretical vs sample quantiles, ready to plot
```

The one-step predictive distribution of series `m` is
`F_t(y) = Σ_i P(regime_t = i | y_{1:t−1}) F_{i,m}(y)` with the predictive regime probabilities of the filter.

| Support | Residual |
|---|---|
| `real` | `r_t = Φ⁻¹(F_t(y_t))` |
| `count`, `binary`, `categorical` | randomized PIT `u_t = F_t(y_t − 1) + V_t (F_t(y_t) − F_t(y_t − 1))`, `V_t ~ U(0, 1)`, `F_t(−1) = 0`, then `Φ⁻¹` |
| Gaussian with `full` covariance, `M > 1` | sequential Rosenblatt transform along the series order, with the regime weights updated by the earlier series of the same step |
| block product (`family: product` with `blocks`) | per-column marginal residuals given the past of all series; discrete columns randomized, a joint block's columns through their marginal cdfs |

A correct model gives i.i.d. standard normal residuals: look at the QQ data, the Shapiro–Wilk `W` and the
Ljung–Box tests of `r` (serial dependence left in the mean) and of `r²` (left in the variance). Unobserved steps
have no residual. Families without a usable `cdf` are skipped with a note.

!!! note "Discrete supports (randomized PIT, ST-77)"
    For counts, binary and categorical data the PIT is randomized inside the jump of the predictive cdf (Dunn &
    Smyth 1996; Brockwell 2007; ADR-0030): at the true parameters `u_t` is exactly i.i.d. `U(0, 1)` (with fitted
    parameters approximately, as for continuous data), whatever the category order, so the Shapiro–Wilk and
    Ljung–Box tests keep their nominal size. The fit report's PIT histogram, KS test and Ljung–Box use the same
    randomized PIT. The draws are seeded (`pseudo_residuals(fit, data, seed=..., n_draws=...)`; `hsmmkit fit`
    uses `project.seed`; the plot helpers take `seed=`): the same seed gives identical residuals.
    `n_draws > 1` reports the median statistics over several randomizations: a summary that smooths the
    randomization noise, not a calibrated p-value (it is usually conservative; only twice the median p-value is
    guaranteed valid). The
    mid-distribution `½ (F_t(y_t) + F_t(y_t − 1))` and the residual segment `[Φ⁻¹(F_t(y_t − 1)), Φ⁻¹(F_t(y_t))]`
    are in `res.extra` (`pseudo_residual_mid`, `pseudo_residual_lower`, `pseudo_residual_upper`) for plots only:
    they are discrete and under-dispersed, and a normality test on them over-rejects a correct model.

`shapiro_wilk(x)` is an own implementation of Royston's AS R94 (3 ≤ n ≤ 5000; longer samples use a seeded random
subsample of 5000 values, so the p-value is indicative only) and equals `scipy.stats.shapiro` to better than
1e-6 in `W` and `p`.

## Posterior predictive checks

```python
from hsmmkit.selection import ppc

chk = ppc(fit, data, R=200, seed=0, statistics=("acf_abs", "sojourn_mean", "kurtosis"))
chk.table  # statistic, element, observed, rep_mean, rep_lower, rep_upper, p
```

`R` datasets with the observed lengths, time steps and covariate paths are simulated from the fitted model (an
MCMC fit draws its parameters from the posterior for each replicate), a statistic `T(y)` is evaluated on the
data and on every replicate, and `p = 2 min(P(T_rep ≥ T_obs), P(T_rep ≤ T_obs))`. Defaults:

* `acf_abs`: autocorrelation of `|y|` at lags 1–20 (clustering of large values, regime persistence in the scale);
* `sojourn_mean`: mean decoded segment length per regime (the replicates are decoded with the **fitted**
  parameters);
* `kurtosis`: excess kurtosis (tails the emission cannot produce).

Statistics are registry kind `ppc_statistic`: a function `fn(y, ctx) -> {element: value}` registered under a
name (`REGISTRY.register("ppc_statistic", "my_stat", fn, provenance="my_pkg")`) is available by name. `ppc` takes
one sequence at a time and no autoregressive emissions.
