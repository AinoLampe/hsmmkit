# pandas / xarray conversions and the `hmmlearn` import

<!-- Implements: FR-IO02, FR-IO03, FR-IO04 -->

## Result objects as tables and datasets

Every result object has `to_pandas()` (no extra) and `to_xarray()` (extra `xarray`); the modules
`hsmmkit.interop.pandas` and `hsmmkit.interop.xarray` hold the functions behind them (and the batch forms).

| Object | `to_pandas()` (long format) | `to_xarray()` dimensions |
|---|---|---|
| `PosteriorResult` | `time, sequence, state, filtered, smoothed, viterbi` (one row per sequence, step and state; `viterbi` repeated over the states) | `filtered`, `smoothed` `(sequence, time, state)`, `viterbi` `(sequence, time)` |
| `ForecastResult` | `horizon, time, series, quantile, value`; `samples=True`: also `sim, horizon, series, value` | `samples (sim, horizon, series)`, `regime_probs (horizon, state)`, `cum_quantiles (horizon, quantile, series)` |
| `FitResult` | `name, index, value, se` | one variable per parameter (and `<name>.se`), dimensions `state`, `series` or `<name>_<axis>` |
| `BacktestResult` / `CVResult` | the stored long tables (`metrics` / `scores`) | `metrics (fold, horizon, metric)` |

Names: `state_names` (default `s0 ... s{N-1}`) and `series_names` (default `y0 ...`) are arguments. A batch of
posteriors (`decode` of a `SequenceBatch` returns a list) goes through
`posterior_frame(results, ids=...)` / `posterior_to_dataset(results, ids=...)`; sequences of different lengths are
padded with `NaN` and trimmed by the `length` variable.

`PosteriorResult.from_xarray(ds)`, `posterior_from_dataset(ds)` (a list) and `ForecastResult.from_xarray(ds)`
reconstruct the objects **bitwise**. The augmented posterior (`PosteriorResult.augmented`, the state-level
forward / backward arrays) is not stored: a reconstructed result carries a placeholder with an empty state axis;
call `decode` again for it.

## `hmmlearn` import (one way)

```python
from hsmmkit.interop.hmmlearn import from_hmmlearn, spec_of

cfg, theta = from_hmmlearn(fitted_gaussian_hmm)  # GaussianHMM or CategoricalHMM
spec = spec_of(cfg, n_series)  # then decode / score with the core engines
```

`GaussianHMM` with `covariance_type` `diag` or `spherical` becomes a diagonal Gaussian, `full` and `tied` the full
covariance (`tied`: the shared factor replicated per state; `emission.chol` has no tie groups). `A_ii` becomes a
geometric duration with exit probability `1 - A_ii`, `A_ij / (1 - A_ii)` the jump probabilities, `startprob_` a
free initial distribution; `A_ii = 1` is an absorbing state. The log-likelihood equals `model.score` to 1e-8
(relative); `hmmlearn` is not imported by `hsmmkit` (a dev dependency for the tests only). Export to `hmmlearn` is
not provided.
