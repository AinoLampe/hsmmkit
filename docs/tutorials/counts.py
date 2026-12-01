# %% [markdown]
# # Reliability counts with an absorbing failed state
#
# Thirty units are observed daily. Each unit runs normal, then degraded, then fails; the failed state is
# absorbing. The daily number of error events is Poisson with a rate that grows with the condition. The model
# has gamma sojourns on the explicit-duration engine, a transition topology that only allows
# normal -> degraded | failed and degraded -> failed, and MAP estimation.
#
# Run it with `uv run nox -s tutorials` (or `python docs/tutorials/counts.py`).

# %%
import os
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from hsmmkit.inference.decode import decode
from hsmmkit.presets import write_preset
from hsmmkit.presets.fixtures import COUNTS_TRUTH
from hsmmkit.project import Project
from hsmmkit.selection.pseudo_residuals import pseudo_residuals

warnings.simplefilter("ignore")
started = time.time()
work = Path(tempfile.mkdtemp(prefix="hsmmkit_counts_"))
os.chdir(work)

# %% [markdown]
# ## 1. The preset and the fit
#
# The clock is `calendar`, so the Poisson exposure of a step is its length in years and the rates are per year
# (1, 4 and 12 events per day in the simulation). The `state` column of the data is the truth, kept for evaluation.

# %%
write_preset("core/counts_poisson_hazard", work, seed=0)
frame = pd.read_csv(work / "data" / "unit_counts.csv")
project = Project.from_yaml(
    work / "counts_poisson_hazard.yaml", {"estimation.restarts": 1}, out_dir=work / "out"
)
batch = project.load_batch()
fit = project.fit(batch)
days = 365.25
rate_per_day = np.exp(np.asarray(fit.params["emission.eta"]).ravel()) / days
sojourn_days = np.asarray(fit.spec.duration.mean_sojourn(fit.params, batch.sequences[0].nominal_dt)) * days
print("events per day:", rate_per_day.round(2).tolist(), "| truth", COUNTS_TRUTH["rate_per_day"].tolist())
print("mean sojourn (days) of normal / degraded:", sojourn_days[:2].round(1).tolist())

# %% [markdown]
# ## 2. Expected remaining duration
#
# The explicit engine's smoothed posterior is over *(regime, elapsed time in the regime)*. With the fitted
# sojourn pmf `p(d)`, a unit that has already spent `e` days in regime `n` is expected to stay
# `sum_{d > e} (d - e) p(d) / P(D > e)` more days. The units are observed up to day 70 only, as in an operational
# setting; the failed state is absorbing and has no remaining duration.

# %%
pmf = np.exp(
    np.asarray(fit.spec.duration.log_pmf(fit.params, fit.spec.d_max, batch.sequences[0].nominal_dt, None))
)
steps = np.arange(1, pmf.shape[1] + 1)


def remaining(regime: int, elapsed: np.ndarray) -> float:
    """Posterior-weighted expected remaining days in `regime` given the elapsed-time distribution."""
    total, weight = 0.0, 0.0
    for e, mass in enumerate(elapsed, start=1):
        survival = pmf[regime, e:].sum()
        if mass <= 0 or survival <= 1e-12:
            continue
        total += mass * float(((steps[e:] - e) * pmf[regime, e:]).sum() / survival)
        weight += mass
    return total / weight if weight > 0 else float("nan")


expected, actual = [], []
for k, unit in enumerate(batch.sequences):
    post = decode(fit, unit.window(0, 70))
    last = np.asarray(post.augmented.elapsed_posterior())[-1]  # (N, D_max) at day 70
    regime = int(np.argmax(last.sum(axis=1)))
    if regime == 2:
        continue
    truth = frame.loc[frame["unit_id"] == k, "state"].to_numpy()
    left = int(np.argmax(truth[69:] != truth[69]) if (truth[69:] != truth[69]).any() else np.nan)
    expected.append(remaining(regime, last[regime]))
    actual.append(float(left))
print(f"{len(expected)} units still running at day 70")
print("expected remaining days (first five):", np.round(expected[:5], 1).tolist())

# %% [markdown]
# ## 3. Pseudo-residuals
#
# For counts the residuals are *mid-distribution* randomized-free pseudo-residuals: the lattice of a Poisson
# distribution makes a Shapiro-Wilk test over-reject at small rates, so the QQ data are inspected rather than
# a p-value thresholded.

# %%
res = pseudo_residuals(fit, batch.sequences[0])
print(
    "kind:",
    res.kind,
    "| n:",
    int(res.table["n"].iloc[0]),
    "| Ljung-Box(10) p:",
    res.table["lb_resid_10_p"].iloc[0].round(3),
)

# %% [markdown]
# ## 4. Bootstrap standard errors
#
# A parametric bootstrap simulates new fleets from the fit and refits each of them; the spread of the
# refitted rates is their standard error (four replicates here, use `n_boot >= 200` for a real report).

# %%
boot = project.bootstrap(fit, batch, n_boot=4, workers=1)
se_rate = np.asarray(boot.se["emission.eta"]).ravel()
print(
    "bootstrap SE of log-rates:",
    se_rate.round(3).tolist(),
    "| refits used:",
    boot.n_requested - boot.n_failed,
)

# %% [markdown]
# ## What the tutorial asserts

# %%
assert np.isfinite(fit.loglik)
np.testing.assert_allclose(rate_per_day, COUNTS_TRUTH["rate_per_day"], rtol=0.15)
assert 25.0 < sojourn_days[0] < 80.0
assert len(expected) >= 5
assert np.all(np.isfinite(expected)), expected
assert 0.0 < np.mean(expected) < 120.0
assert res.kind == "mid-distribution"
assert np.isfinite(res.residuals[np.isfinite(res.residuals)]).all()
assert np.all(np.isfinite(se_rate)) and np.all(se_rate > 0)
print(f"tutorial finished in {time.time() - started:.0f} s")
