"""Long-format pandas tables of the result objects (E16-T02; pandas needs no extra).

Schemas (documented and asserted by `tests/integration/test_e16_t02_conversions.py`):

* posterior: `time, sequence, state, filtered, smoothed, viterbi` (one row per sequence, step and state;
  `viterbi` is the decoded regime index of that step, repeated over the states);
* forecast quantiles: `horizon, time, series, quantile, value`; forecast samples:
  `sim, horizon, series, value`;
* fit: `name, index, value, se` (`index` is the comma-separated element index; `se` the Hessian / posterior
  standard error where the fit has one, else `NaN`);
* backtest / cross-validation: the stored long tables (`metrics`, `scores`).

Names come from the arguments (`state_names` default `s0 ... s{N-1}`, `series_names` default `y0 ...`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from hsmmkit.estimation.results import FitResult
    from hsmmkit.inference.results import ForecastResult, PosteriorResult

__all__ = ["fit_frame", "forecast_frames", "posterior_frame"]


def _names(given: Sequence[str] | None, n: int, prefix: str) -> list[str]:
    if given is None:
        return [f"{prefix}{i}" for i in range(n)]
    if len(given) != n:
        raise ValueError(f"expected {n} {prefix} names, got {len(given)}")
    return [str(g) for g in given]


def posterior_frame(
    results: PosteriorResult | Sequence[PosteriorResult],
    *,
    ids: Sequence[str] | None = None,
    state_names: Sequence[str] | None = None,
) -> pd.DataFrame:
    """The long posterior table of one result or of a batch (`ids`: the sequence ids, default `0 ...`)."""
    seq = [results] if not isinstance(results, Sequence) else list(results)
    n_states = np.asarray(seq[0].filtered).shape[1]
    states = _names(state_names, n_states, "s")
    labels = [str(i) for i in range(len(seq))] if ids is None else [str(i) for i in ids]
    frames = []
    for lab, res in zip(labels, seq, strict=True):
        filt, smo = np.asarray(res.filtered), np.asarray(res.smoothed)
        t_len = filt.shape[0]
        frames.append(
            pd.DataFrame(
                {
                    "time": np.repeat(
                        np.arange(t_len) if res.times is None else np.asarray(res.times), n_states
                    ),
                    "sequence": lab,
                    "state": np.tile(np.asarray(states, dtype=object), t_len),
                    "filtered": filt.reshape(-1),
                    "smoothed": smo.reshape(-1),
                    "viterbi": np.repeat(np.asarray(res.viterbi), n_states),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def forecast_frames(
    result: ForecastResult, *, series_names: Sequence[str] | None = None, samples: bool = False
) -> pd.DataFrame | dict[str, pd.DataFrame]:
    """The cumulative-quantile table; with `samples=True` a dict `{"quantiles", "samples"}`."""
    cq = np.asarray(result.cum_quantiles)  # (h, Q, M)
    h, q, m = cq.shape
    series = _names(series_names, m, "y")
    quant = pd.DataFrame(
        {
            "horizon": np.repeat(np.arange(1, h + 1), q * m),
            "time": np.repeat(np.asarray(result.horizon_times), q * m),
            "series": np.tile(np.tile(np.asarray(series, dtype=object), q), h),
            "quantile": np.tile(np.repeat(np.asarray(result.quantile_levels, dtype=float), m), h),
            "value": cq.reshape(-1),
        }
    )
    if not samples:
        return quant
    sm = np.asarray(result.samples)  # (n_sim, h, M)
    n_sim = sm.shape[0]
    table = pd.DataFrame(
        {
            "sim": np.repeat(np.arange(n_sim), h * m),
            "horizon": np.tile(np.repeat(np.arange(1, h + 1), m), n_sim),
            "series": np.tile(np.asarray(series, dtype=object), n_sim * h),
            "value": sm.reshape(-1),
        }
    )
    return {"quantiles": quant, "samples": table}


def fit_frame(result: FitResult) -> pd.DataFrame:
    """The parameters of a fit in long format: `name, index, value, se`."""
    rows = []
    for name, value in result.params.items():
        arr = np.asarray(value, dtype=np.float64)
        se = (
            None
            if result.std_errors is None or name not in result.std_errors
            else np.asarray(result.std_errors[name])
        )
        flat = arr.reshape(-1)
        for i, v in enumerate(flat):
            idx = ",".join(str(int(j)) for j in np.unravel_index(i, arr.shape)) if arr.ndim else ""
            rows.append((name, idx, float(v), float("nan") if se is None else float(se.reshape(-1)[i])))
    return pd.DataFrame(rows, columns=["name", "index", "value", "se"])
