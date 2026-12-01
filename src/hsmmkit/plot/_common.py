"""Shared plotting helpers (E16-T03): palette, lazy matplotlib, axes creation. Nothing here shows a figure."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from hsmmkit.utils.optional import optional_import

PALETTE: tuple[str, ...] = (
    "#0072B2",  # blue
    "#E69F00",  # orange
    "#009E73",  # green
    "#CC79A7",  # pink
    "#56B4E9",  # sky blue
    "#D55E00",  # vermilion
    "#F0E442",  # yellow
    "#000000",  # black
)
"""The Okabe-Ito colour-blind-safe qualitative palette; state `i` uses `PALETTE[i % 8]`."""


def pyplot() -> Any:  # noqa: ANN401
    """`matplotlib.pyplot`, imported lazily (extra `plot`)."""
    return optional_import("matplotlib.pyplot", extra="plot")


def get_ax(ax: Any | None, *, figsize: tuple[float, float] = (8.0, 3.2)) -> Any:  # noqa: ANN401
    """`ax` itself, or the axes of a new figure when it is `None` (no `plt.show`)."""
    if ax is not None:
        return ax
    _, new_ax = pyplot().subplots(figsize=figsize)
    return new_ax


def state_colors(n: int, colors: Sequence[str] | None = None) -> list[str]:
    """`n` colours: `colors` (cycled) when given, else the fixed palette."""
    source = tuple(colors) if colors else PALETTE
    return [source[i % len(source)] for i in range(n)]


def pick(result: Any, sequence: int = 0) -> Any:  # noqa: ANN401
    """One result of a batch: `result[sequence]` for a list/tuple (what `decode` returns for a batch)."""
    if isinstance(result, (list, tuple)):
        return result[sequence]
    return result


def step_width(x: Any) -> float:  # noqa: ANN401
    """The median spacing of `x` (1 for a single point), used to close the last bar or shaded run."""
    import numpy as np

    arr = (
        np.asarray(x, dtype=float) if np.asarray(x).dtype.kind not in "Mm" else np.arange(len(x), dtype=float)
    )
    return float(np.median(np.diff(arr))) if arr.size > 1 else 1.0
