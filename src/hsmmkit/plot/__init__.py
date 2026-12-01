"""Side-effect-free matplotlib helpers for every result type (E16-T03, extra `plot`).

Every helper takes `ax` and returns the `Axes` it drew on; a figure is created only when `ax is None`,
`plt.show()` is never called and no global `rcParams` change. `hsmmkit.plot` itself imports no matplotlib:
the first helper call does (`pip install 'hsmmkit[plot]'`).
"""

from __future__ import annotations

from hsmmkit.plot import diagnostics, durations, forecast, regimes
from hsmmkit.plot._common import PALETTE

__all__ = ["PALETTE", "diagnostics", "durations", "forecast", "regimes"]
