"""Forecast fan chart (E16-T03)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from hsmmkit.plot._common import get_ax

__all__ = ["fan"]


def fan(
    fc: Any,  # noqa: ANN401
    series: int = 0,
    quantiles: Sequence[float] | None = None,
    ax: Any | None = None,  # noqa: ANN401
    *,
    history: Any | None = None,  # noqa: ANN401
    color: str = "#0072B2",
) -> Any:  # noqa: ANN401
    """Fan chart of the cumulative quantiles of `series`, with an optional history tail.

    Args:
        fc: a `ForecastResult`.
        series: observation series.
        quantiles: levels to draw, symmetric pairs are filled as bands (default: all of `fc.quantile_levels`).
        ax: axes to draw into; a new figure is created only when `None`.
        history: optional `(times, values)` of the observed tail drawn before the origin.
        color: base colour of the bands.
    """
    axes = get_ax(ax)
    levels = np.asarray(fc.quantile_levels, dtype=float)
    wanted = levels if quantiles is None else np.asarray(quantiles, dtype=float)
    idx = [int(np.argmin(np.abs(levels - q))) for q in wanted]
    if any(abs(levels[i] - q) > 1e-9 for i, q in zip(idx, wanted, strict=True)):
        raise ValueError(f"quantiles {list(wanted)} are not among the forecast's levels {list(levels)}")
    order = np.argsort(levels[idx])
    idx = [idx[i] for i in order]
    q = np.asarray(fc.cum_quantiles)[:, :, series]  # (h, Q)
    x = np.asarray(fc.horizon_times)
    n = len(idx)
    for j in range(n // 2):
        lo, hi = q[:, idx[j]], q[:, idx[n - 1 - j]]
        axes.fill_between(x, lo, hi, color=color, alpha=0.18 + 0.12 * j, lw=0)
    if n % 2 == 1:
        axes.plot(x, q[:, idx[n // 2]], color=color, lw=1.6, label="median")
    if history is not None:
        hx, hy = history
        axes.plot(np.asarray(hx), np.asarray(hy), color="#222222", lw=0.9)
    axes.set_xlabel("time")
    axes.set_ylabel("cumulative value")
    return axes
