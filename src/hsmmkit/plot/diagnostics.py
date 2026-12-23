"""Diagnostic plots (E16-T03): PIT, QQ, restarts, traces and the 2x2 panel."""

from __future__ import annotations

from typing import Any

import numpy as np

from hsmmkit.plot._common import PALETTE, get_ax, pick, pyplot

__all__ = ["panel", "pit", "qq", "restarts", "trace"]


def pit(
    fit_or_post: Any,  # noqa: ANN401
    ax: Any | None = None,  # noqa: ANN401
    *,
    data: Any | None = None,  # noqa: ANN401
    series: int = 0,
    bins: int = 20,
    sequence: int = 0,
    seed: int = 0,
) -> Any:  # noqa: ANN401
    """PIT histogram with the 95 % uniform band.

    `fit_or_post` is a `ResidualResult` (its `u`), a `FitResult` together with `data=` (the residuals are
    computed with `seed`: pass the report's `project.seed` to plot the reported randomized PIT of a discrete
    model), or an array of `u` values.
    """
    u = _pit_values(pick(fit_or_post, sequence), pick(data, sequence), series, seed)
    axes = get_ax(ax)
    axes.hist(u, bins=bins, range=(0.0, 1.0), density=True, color=PALETTE[0], alpha=0.8)
    n = max(u.size, 1)
    expected = 1.0
    half = 1.96 * np.sqrt((1.0 / bins) * (1.0 - 1.0 / bins) / n) * bins
    axes.axhline(expected, color="#222222", lw=1.0)
    axes.axhspan(expected - half, expected + half, color="#888888", alpha=0.25, lw=0)
    axes.set_xlabel("PIT")
    axes.set_ylabel("density")
    return axes


def _pit_values(obj: Any, data: Any, series: int, seed: int = 0) -> np.ndarray:  # noqa: ANN401
    if hasattr(obj, "u") and hasattr(obj, "residuals"):
        u = np.asarray(obj.u)[:, series]
    elif hasattr(obj, "spec") and hasattr(obj, "params"):
        if data is None:
            raise ValueError("a FitResult needs `data=` to compute its pseudo-residuals")
        from hsmmkit.selection.pseudo_residuals import pseudo_residuals

        u = np.asarray(pseudo_residuals(obj, data, seed=seed).u)[:, series]
    else:
        u = np.asarray(obj, dtype=float).reshape(-1)
    return u[np.isfinite(u)]


def qq(
    residuals: Any,  # noqa: ANN401
    ax: Any | None = None,  # noqa: ANN401
    *,
    series: int = 0,
    sequence: int = 0,
) -> Any:  # noqa: ANN401
    """Normal QQ plot of pseudo-residuals (a `ResidualResult`, its `residuals` array or any 1-D sample)."""
    residuals = pick(residuals, sequence)
    arr = np.asarray(residuals.residuals if hasattr(residuals, "residuals") else residuals, dtype=float)
    r = arr[:, series] if arr.ndim == 2 else arr
    r = np.sort(r[np.isfinite(r)])
    axes = get_ax(ax)
    n = r.size
    if n:
        from hsmmkit.selection.pseudo_residuals import _norm_ppf

        theo = np.asarray(_norm_ppf((np.arange(1, n + 1) - 0.375) / (n + 0.25)))
        axes.scatter(theo, r, s=6, color=PALETTE[0])
        lim = float(max(abs(theo).max(), abs(r).max()))
        axes.plot([-lim, lim], [-lim, lim], color="#222222", lw=1.0)
    axes.set_xlabel("theoretical quantile")
    axes.set_ylabel("sample quantile")
    return axes


def restarts(fit: Any, ax: Any | None = None) -> Any:  # noqa: ANN401
    """Dot plot of the objective of every restart (best one marked)."""
    axes = get_ax(ax)
    table = fit.restarts
    obj = np.asarray(table["objective"], dtype=float)
    ids = np.arange(obj.size)
    finite = np.isfinite(obj)
    axes.scatter(ids[finite], obj[finite], color=PALETTE[0], s=18)
    if finite.any():
        best = int(np.nanargmin(np.where(finite, obj, np.inf)))
        axes.scatter([ids[best]], [obj[best]], color=PALETTE[5], s=48, marker="*", zorder=3)
    axes.set_xlabel("restart")
    axes.set_ylabel("objective")
    return axes


def _trace_values(fit: Any) -> tuple[np.ndarray | None, str]:  # noqa: ANN401
    for block, key, label in (("vb", "elbo_trace", "ELBO"), ("em", "loglik_trace", "log-likelihood")):
        sec = fit.diagnostics.get(block)
        if isinstance(sec, dict) and key in sec:
            return np.asarray(sec[key], dtype=float), label
    for sec in fit.diagnostics.values():
        if isinstance(sec, dict):
            for key, label in (("elbo_trace", "ELBO"), ("loglik_trace", "log-likelihood")):
                if key in sec:
                    return np.asarray(sec[key], dtype=float), label
    return None, ""


def trace(fit: Any, ax: Any | None = None) -> Any:  # noqa: ANN401
    """ELBO trace (VB) or log-likelihood trace (EM / GEM); for MCMC the ArviZ trace plot.

    A MAP fit has no iteration trace: the axes then carry a note instead of data.
    """
    if fit.estimator == "mcmc" and fit.posterior_samples is not None:
        from hsmmkit.utils.optional import optional_import

        arviz = optional_import("arviz", extra="bayes")
        out = arviz.plot_trace(fit.posterior_samples)
        return out
    axes = get_ax(ax)
    values, label = _trace_values(fit)
    if values is None or values.size == 0:
        axes.text(
            0.5,
            0.5,
            f"no iteration trace for '{fit.estimator}'",
            ha="center",
            va="center",
            transform=axes.transAxes,
        )
        axes.set_xticks([])
        axes.set_yticks([])
        return axes
    axes.plot(np.arange(1, values.size + 1), values, color=PALETTE[0], lw=1.4)
    axes.set_xlabel("iteration")
    axes.set_ylabel(label)
    return axes


def panel(
    fit: Any,  # noqa: ANN401
    post: Any,  # noqa: ANN401
    residuals: Any | None = None,  # noqa: ANN401
    *,
    data: Any | None = None,  # noqa: ANN401
    sequence: int = 0,
    seed: int = 0,
) -> Any:  # noqa: ANN401
    """A 2x2 figure: regime probabilities, restarts, trace and QQ (PIT when no residuals are given).

    Returns the `Figure` (the documented exception to the `Axes` rule). `residuals` is a `ResidualResult`;
    without it the QQ/PIT cells are filled from `data=` when given (residuals with `seed`) and otherwise
    show a note.
    """
    from hsmmkit.plot.regimes import probabilities

    post = pick(post, sequence)
    plt = pyplot()
    fig, axs = plt.subplots(2, 2, figsize=(10, 6.5))
    probabilities(post, ax=axs[0, 0])
    restarts(fit, ax=axs[0, 1])
    trace(fit, ax=axs[1, 0])
    res = residuals
    if res is None and data is not None:
        from hsmmkit.selection.pseudo_residuals import pseudo_residuals

        res = pseudo_residuals(fit, data, seed=seed)
    if res is None:
        axs[1, 1].text(
            0.5, 0.5, "no residuals given", ha="center", va="center", transform=axs[1, 1].transAxes
        )
        axs[1, 1].set_xticks([])
        axs[1, 1].set_yticks([])
    else:
        qq(res, ax=axs[1, 1], sequence=sequence)
    fig.tight_layout()
    return fig
