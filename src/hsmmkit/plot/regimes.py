"""Regime plots (E16-T03): observations with regime shading, probabilities, segments."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from hsmmkit.inference.results import PosteriorResult
from hsmmkit.plot._common import get_ax, pick, state_colors, step_width

__all__ = ["observations", "probabilities", "segments"]


def _x(post: PosteriorResult) -> np.ndarray:
    return np.asarray(post.times)


def observations(
    post: PosteriorResult,
    data: Any,  # noqa: ANN401
    series: int = 0,
    ax: Any | None = None,  # noqa: ANN401
    *,
    colors: Sequence[str] | None = None,
    shade_by_probability: bool = False,
    sequence: int = 0,
) -> Any:  # noqa: ANN401
    """Observation line `series` with the background shaded by Viterbi regime (alpha by smoothed probability).

    Args:
        post: decoded posterior of one sequence.
        data: the `PreparedDataset` (or any object with `observations (T, M)`) the posterior was decoded on.
        series: column of the observations.
        ax: axes to draw into; a new figure is created only when `None`.
        colors: per-regime colours (default: the documented palette).
        shade_by_probability: shade each step with alpha = its Viterbi regime's smoothed probability.
        sequence: sequence of a batch (`post` a list of results, `data` a batch or list); default the first.
    """
    post = pick(post, sequence)
    data = pick(data, sequence)
    axes = get_ax(ax)
    obs = np.asarray(data.observations)
    mask = getattr(data, "mask", None)
    if obs.ndim == 3:  # a padded batch: `(B, T_max, M)`; keep the real steps of this sequence
        obs = obs[sequence][: len(post.times)]
        mask = None if mask is None else np.asarray(mask)[sequence][: len(post.times)]
    y = obs[:, series]
    x = _x(post)
    if mask is not None:
        y = np.where(np.asarray(mask)[:, series], y, np.nan)
    path = np.asarray(post.viterbi)
    smoothed = np.asarray(post.smoothed)
    cols = state_colors(smoothed.shape[1], colors)
    lo, hi = np.nanmin(y), np.nanmax(y)
    width = step_width(x)
    for s, e, k in _runs(path):
        alpha = 0.18
        if shade_by_probability:
            alpha = 0.5 * float(np.mean(smoothed[s : e + 1, k]))
        stop = x[e + 1] if e + 1 < len(x) else x[e] + width
        axes.axvspan(x[s], stop, color=cols[k], alpha=alpha, lw=0)
    axes.plot(x, y, color="#222222", lw=0.8)
    if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
        axes.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
    axes.set_xlabel("time")
    axes.set_ylabel(f"series {series}")
    return axes


def _runs(path: np.ndarray) -> list[tuple[int, int, int]]:
    """`(start, end, regime)` runs of a path, `end` inclusive."""
    out: list[tuple[int, int, int]] = []
    if path.size == 0:
        return out
    start = 0
    for t in range(1, path.size + 1):
        if t == path.size or path[t] != path[start]:
            out.append((start, t - 1, int(path[start])))
            start = t
    return out


def probabilities(
    post: PosteriorResult,
    kind: str = "smoothed",
    ax: Any | None = None,  # noqa: ANN401
    *,
    colors: Sequence[str] | None = None,
    sequence: int = 0,
) -> Any:  # noqa: ANN401
    """Stacked area of the regime probabilities over time (`kind` is `"smoothed"` or `"filtered"`)."""
    if kind not in ("smoothed", "filtered"):
        raise ValueError(f"kind must be 'smoothed' or 'filtered', got {kind!r}")
    post = pick(post, sequence)
    axes = get_ax(ax)
    probs = np.asarray(getattr(post, kind))
    cols = state_colors(probs.shape[1], colors)
    axes.stackplot(
        _x(post), probs.T, colors=cols, labels=[f"regime {k}" for k in range(probs.shape[1])], alpha=0.9
    )
    axes.set_ylim(0.0, 1.0)
    axes.set_xlabel("time")
    axes.set_ylabel(f"{kind} probability")
    return axes


def segments(
    post: PosteriorResult,
    ax: Any | None = None,  # noqa: ANN401
    *,
    colors: Sequence[str] | None = None,
    sequence: int = 0,
) -> Any:  # noqa: ANN401
    """Horizontal bars per segment, one row per regime (Gantt-like).

    When the posterior carries `path_samples` (`decode(..., samples=R)`), a band below the bars shows the
    probability that a new segment starts at each step (`boundary_prob`), the uncertainty of the boundaries.
    """
    post = pick(post, sequence)
    axes = get_ax(ax)
    x = _x(post)
    width_last = step_width(x)
    n = np.asarray(post.smoothed).shape[1]
    cols = state_colors(n, colors)
    for s, e, k in post.segments:
        stop = x[e + 1] if e + 1 < len(x) else x[e] + width_last
        left = x[s]
        axes.barh(k, stop - left, left=left, height=0.6, color=cols[k], edgecolor="none")
    axes.set_yticks(range(n))
    axes.set_yticklabels([f"regime {k}" for k in range(n)])
    axes.set_xlabel("time")
    bp = None
    if post.boundary_prob is not None:
        bp = np.asarray(post.boundary_prob)
    elif post.path_samples is not None:  # P(a new segment starts at t) from the sampled paths
        paths = np.asarray(post.path_samples)
        bp = np.zeros(paths.shape[1])
        bp[1:] = np.mean(paths[:, 1:] != paths[:, :-1], axis=0)
    if bp is not None:
        axes.fill_between(x, -0.9, -0.9 + 0.6 * bp, color="#555555", alpha=0.6, lw=0, step="post")
        axes.set_ylim(-1.0, n - 0.4)
    else:
        axes.set_ylim(-0.6, n - 0.4)
    return axes
