# Plotting

<!-- Implements: FR-VZ01, FR-VZ02 -->

`hsmmkit.plot` (extra `plot`: `pip install 'hsmmkit[plot]'`) holds small, side-effect-free matplotlib helpers
for the result types. Importing `hsmmkit` or `hsmmkit.plot` never imports matplotlib; the first call does.

Every helper has the signature `fn(result, ..., ax=None, **kw) -> Axes`:

- a figure is created only when `ax is None`; with an `ax` no figure is created and the same axes come back;
- `plt.show()` is never called and no global `rcParams` change;
- colours come from the Okabe-Ito colour-blind-safe palette (`hsmmkit.plot.PALETTE`, state `i` uses colour
  `i mod 8`), overridable with `colors=`;
- the one documented exception is `diagnostics.panel`, which returns the `Figure` of a 2x2 layout.

| Helper | Draws |
|---|---|
| `regimes.observations(post, data, series=0, ax)` | the observation line, background shaded by Viterbi regime (`shade_by_probability=True`: alpha by smoothed probability) |
| `regimes.probabilities(post, kind="smoothed" or "filtered", ax)` | stacked area of the regime probabilities |
| `regimes.segments(post, ax)` | horizontal bars per segment; a boundary-probability band when the posterior has `path_samples` (`decode(..., samples=R)`) |
| `durations.pmf(fit, state=None, ax)` / `durations.hazard(...)` | sojourn pmf / hazard from the duration family, x axis in clock units (`nominal_dt=`) |
| `forecast.fan(fc, series=0, quantiles=None, ax)` | fan chart of the cumulative quantiles, optional `history=(times, values)` |
| `diagnostics.pit(residuals_or_fit, ax)` | PIT histogram with the 95 % uniform band |
| `diagnostics.qq(residuals, ax)` | normal QQ plot of pseudo-residuals |
| `diagnostics.restarts(fit, ax)` | objective of every restart, best one marked |
| `diagnostics.trace(fit, ax)` | ELBO (VB) or log-likelihood (EM / GEM) trace; MCMC: `arviz.plot_trace` |
| `diagnostics.panel(fit, post, residuals=None)` | 2x2 figure of probabilities, restarts, trace and QQ |

```python
import matplotlib.pyplot as plt
from hsmmkit import plot

post = decode(fit_result, data)  # hsmmkit.inference.decode.decode
fig, axes = plt.subplots(2, 1, sharex=True)
plot.regimes.observations(post, data, ax=axes[0])
plot.regimes.probabilities(post, ax=axes[1])
fig.savefig("regimes.png")
```

For a batch, pass the list of `PosteriorResult`s that `decode` returns and select one with `sequence=` (default: the first). Durations and hazards are per-step probabilities; only the x axis is in clock units, via `nominal_dt=` (the fit carries no clock).

## Image tests

`tests/unit/test_e16_t03_images.py` compares every helper's image with a baseline in `tests/images/`
(`matplotlib.testing.compare.compare_images`, tolerance 10). The images show the marks only (axes off): text renders differently across platforms and freetype builds, the marks do not. Baselines change only through
`PYTHONPATH=. uv run python scripts/regen_plot_baselines.py`; review the PNG diff before committing.
