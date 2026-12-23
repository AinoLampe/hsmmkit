"""Deterministic synthetic result objects for the plot tests (not collected)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from hsmmkit.inference.results import ForecastResult, PosteriorResult
from tests.helpers import em_models


def posterior(t_len: int = 120, with_samples: bool = False) -> tuple[PosteriorResult, SimpleNamespace]:
    """`(post, data)`: 2 regimes in blocks of 30 steps, smooth probabilities, a noisy series."""
    z = (np.arange(t_len) // 30) % 2
    rng = np.random.default_rng(0)
    smoothed = np.where(z[:, None] == np.arange(2)[None, :], 0.9, 0.1)
    y = np.where(z == 0, 0.0, 1.5) + 0.4 * rng.normal(size=t_len)
    segs = [(s, min(s + 29, t_len - 1), int(z[s])) for s in range(0, t_len, 30)]
    boundary = np.zeros(t_len)
    boundary[::30] = 0.8
    post = PosteriorResult(
        times=np.arange(t_len),
        filtered=smoothed * 0.95 + 0.025,
        smoothed=smoothed,
        viterbi=z,
        segments=segs,
        augmented=None,  # type: ignore[arg-type]
        loglik=-1.0,
        aic=0.0,
        bic=0.0,
        icl=0.0,
        path_samples=np.tile(z, (4, 1)) if with_samples else None,
        boundary_prob=boundary if with_samples else None,
    )
    data = SimpleNamespace(observations=y[:, None], mask=np.ones((t_len, 1), dtype=bool))
    return post, data


def forecast(horizon: int = 20) -> ForecastResult:
    """A 5-quantile forecast of one series."""
    levels = (0.05, 0.25, 0.5, 0.75, 0.95)
    h = np.arange(1, horizon + 1)
    spread = np.sqrt(h)[:, None] * np.array([-1.64, -0.67, 0.0, 0.67, 1.64])[None, :]
    cum = (0.05 * h)[:, None] + 0.3 * spread
    return ForecastResult(
        origin_time=np.datetime64("2020-01-01"),
        horizon_times=np.arange(horizon),
        regime_probs=np.full((horizon, 2), 0.5),
        samples=np.zeros((2, horizon, 1)),
        cum_quantiles=cum[:, :, None],
        mean=cum[:, 2:3],
        var=np.ones((horizon, 1)),
        quantile_levels=levels,
        covariate_forecaster="freeze",
        seed=0,
    )


def fit_like(tmp_path: Path, duration: str = "negbin", estimator: str = "em") -> SimpleNamespace:
    """A `FitResult` stand-in with the real spec and starting parameters of a 2-regime model."""
    spec, theta = em_models.build(tmp_path, "gaussian", duration)
    if duration == "negbin":  # fixed rates, so the image baselines do not depend on the init rule (ST-80)
        theta = {**theta, "duration.rate": np.array([2 / 15, 3 / 30])}
    restarts = pd.DataFrame({"restart": range(5), "objective": [10.0, 9.5, 9.7, 11.0, 9.5]})
    return SimpleNamespace(
        spec=spec,
        params=theta,
        restarts=restarts,
        estimator=estimator,
        diagnostics={"em": {"loglik_trace": [-50.0, -40.0, -36.0, -35.2, -35.0]}},
        posterior_samples=None,
    )


def render_all(out_dir: Path, work_dir: Path) -> list[str]:
    """Render every helper to `out_dir/<name>.png` (Agg, fixed size and dpi); returns the names."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from hsmmkit import plot

    post, data = posterior(with_samples=True)
    fit = fit_like(work_dir)
    fc = forecast()
    rng = np.random.default_rng(1)
    uniform, resid = rng.uniform(size=400), rng.normal(size=200)
    jobs = {
        "observations": lambda ax: plot.regimes.observations(post, data, 0, ax),
        "probabilities": lambda ax: plot.regimes.probabilities(post, "smoothed", ax),
        "segments": lambda ax: plot.regimes.segments(post, ax),
        "duration_pmf": lambda ax: plot.durations.pmf(fit, ax=ax, d_max=60),
        "duration_hazard": lambda ax: plot.durations.hazard(fit, ax=ax, d_max=60),
        "forecast_fan": lambda ax: plot.forecast.fan(fc, 0, None, ax),
        "pit": lambda ax: plot.diagnostics.pit(uniform, ax),
        "qq": lambda ax: plot.diagnostics.qq(resid, ax),
        "restarts": lambda ax: plot.diagnostics.restarts(fit, ax),
        "trace": lambda ax: plot.diagnostics.trace(fit, ax),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, job in jobs.items():
        fig, ax = plt.subplots(figsize=(6, 3), layout="constrained")
        job(ax)
        ax.set_axis_off()  # marks only: tick labels render differently across platforms and freetype builds
        fig.savefig(out_dir / f"{name}.png", dpi=80)  # a fixed canvas: sizes never depend on font metrics
        plt.close(fig)
    return list(jobs)
