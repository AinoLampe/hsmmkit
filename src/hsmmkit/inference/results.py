"""`PosteriorResult` and `ForecastResult` (E1-T05): plain result containers, not pytrees.

Neither is jitted or traced directly (both are post-hoc, Python-level consumption/serialization
objects assembled once inference/forecasting has finished), so no pytree registration is needed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from hsmmkit.engine.base import Posterior
from hsmmkit.utils.typing import Array


@dataclass(frozen=True)
class PosteriorResult:
    """Decoded posterior: filtered/smoothed regime probabilities, Viterbi path, segments, IC."""

    times: np.ndarray
    filtered: Array  # (T, N)
    smoothed: Array  # (T, N)
    viterbi: np.ndarray  # (T,) regime path
    segments: list[tuple[int, int, int]]  # (start, end, regime), end inclusive
    augmented: Posterior
    loglik: float
    aic: float
    bic: float
    icl: float
    path_samples: np.ndarray | None = None  # (R, T) posterior regime paths (`decode(..., samples=R)`)
    boundary_prob: np.ndarray | None = None  # (T,) P(a new segment starts at t), from the path samples
    pruned_states: tuple[int, ...] = ()  # regimes a VB fit reports as unused (`FitResult.pruned_states`)

    def to_pandas(self, *, state_names: Sequence[str] | None = None) -> Any:  # noqa: ANN401
        """The long table `time, sequence, state, filtered, smoothed, viterbi` (E16-T02)."""
        from hsmmkit.interop.pandas import posterior_frame

        return posterior_frame(self, state_names=state_names)

    def to_xarray(self, *, state_names: Sequence[str] | None = None) -> Any:  # noqa: ANN401
        """A `Dataset` with a `sequence` dimension of length 1 (extra `xarray`; E16-T02)."""
        from hsmmkit.interop.xarray import posterior_to_dataset

        return posterior_to_dataset(self, state_names=state_names)

    @classmethod
    def from_xarray(cls, ds: Any) -> PosteriorResult:  # noqa: ANN401
        """The result of a one-sequence dataset (batches: `hsmmkit.interop.xarray.posterior_from_dataset`)."""
        from hsmmkit.interop.xarray import posterior_from_dataset

        results = posterior_from_dataset(ds)
        if len(results) != 1:
            raise ValueError(f"the dataset holds {len(results)} sequences: use posterior_from_dataset")
        return results[0]


@dataclass(frozen=True)
class ForecastResult:
    """A Monte Carlo forecast from a given origin: samples, cumulative quantiles, moments."""

    origin_time: np.datetime64
    horizon_times: np.ndarray  # (h,)
    regime_probs: Array  # (h, N)
    samples: Array  # (n_sim, h, M) per-step log-values
    cum_quantiles: Array  # (h, Q, M)
    mean: Array  # (h, M) of cumulative log-return
    var: Array  # (h, M) of cumulative log-return
    quantile_levels: tuple[float, ...]
    covariate_forecaster: str
    seed: int

    def to_pandas(self, *, series_names: Sequence[str] | None = None, samples: bool = False) -> Any:  # noqa: ANN401
        """The quantile table `horizon, time, series, quantile, value` (E16-T02).

        With `samples=True` a dict with the `sim, horizon, series, value` table too.
        """
        from hsmmkit.interop.pandas import forecast_frames

        return forecast_frames(self, series_names=series_names, samples=samples)

    def to_xarray(
        self, *, state_names: Sequence[str] | None = None, series_names: Sequence[str] | None = None
    ) -> Any:  # noqa: ANN401
        """A `Dataset` with `samples`, `regime_probs`, `cum_quantiles` (extra `xarray`; E16-T02)."""
        from hsmmkit.interop.xarray import forecast_to_dataset

        return forecast_to_dataset(self, state_names=state_names, series_names=series_names)

    @classmethod
    def from_xarray(cls, ds: Any) -> ForecastResult:  # noqa: ANN401
        """The result of a dataset written by `to_xarray` (bitwise)."""
        from hsmmkit.interop.xarray import forecast_from_dataset

        return forecast_from_dataset(ds)
