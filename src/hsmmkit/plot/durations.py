"""Duration plots (E16-T03): sojourn pmfs and hazards in clock units."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import jax.numpy as jnp
import numpy as np

from hsmmkit.model.duration import hazard as _hazard
from hsmmkit.plot._common import get_ax, state_colors

__all__ = ["hazard", "pmf"]


def _log_pmf(fit: Any, d_max: int | None, nominal_dt: float) -> np.ndarray:  # noqa: ANN401
    spec = fit.spec
    dmax = int(d_max or max(spec.d_max, 1))
    lp = spec.duration.log_pmf(fit.params, dmax, nominal_dt, None)
    return np.asarray(lp)


def _plot(
    values: np.ndarray,
    nominal_dt: float,
    state: int | None,
    ax: Any,  # noqa: ANN401
    colors: Sequence[str] | None,
    ylabel: str,
) -> Any:  # noqa: ANN401
    axes = get_ax(ax)
    n = values.shape[0]
    cols = state_colors(n, colors)
    d = np.arange(1, values.shape[1] + 1) * nominal_dt
    for k in [state] if state is not None else range(n):
        axes.plot(d, values[k], color=cols[k], lw=1.4, label=f"regime {k}")
    axes.set_xlabel("sojourn length (clock units)")
    axes.set_ylabel(ylabel)
    return axes


def pmf(
    fit: Any,  # noqa: ANN401
    state: int | None = None,
    ax: Any | None = None,  # noqa: ANN401
    *,
    nominal_dt: float = 1.0,
    d_max: int | None = None,
    colors: Sequence[str] | None = None,
) -> Any:  # noqa: ANN401
    """Sojourn-length pmf of every regime (or of `state`) from `fit.spec.duration.log_pmf`.

    `nominal_dt` is the clock-unit length of one step (1 under `steps`); the x axis is in clock units.
    Both curves are per-step probabilities; only the x axis is scaled to clock units (`d * nominal_dt`).
    `fit` carries no clock, so `nominal_dt` must be passed under a year clock.
    `d_max` truncates or extends the displayed support (default: the model's `d_max`).
    """
    p = np.exp(_log_pmf(fit, d_max, nominal_dt))
    return _plot(p, nominal_dt, state, ax, colors, "pmf")


def hazard(
    fit: Any,  # noqa: ANN401
    state: int | None = None,
    ax: Any | None = None,  # noqa: ANN401
    *,
    nominal_dt: float = 1.0,
    d_max: int | None = None,
    colors: Sequence[str] | None = None,
) -> Any:  # noqa: ANN401
    """Discrete hazard `p(d) / S(d - 1)` of every regime (or of `state`)."""
    h = np.asarray(_hazard(jnp.asarray(_log_pmf(fit, d_max, nominal_dt))))
    return _plot(h, nominal_dt, state, ax, colors, "hazard")
