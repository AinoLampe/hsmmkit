"""xarray conversions of the result objects (E16-T02; extra `xarray`).

`posterior_to_dataset` / `posterior_from_dataset` and `forecast_to_dataset` /
`forecast_from_dataset` round-trip bitwise for one result or a batch (a leading `sequence` dimension;
sequences of different lengths are padded with `NaN` and trimmed by the `length` variable). The augmented
posterior (`PosteriorResult.augmented`) is not part of the dataset: a reconstructed result carries a
placeholder with an empty state axis.

Dimensions and names: posterior `filtered`, `smoothed` `(sequence, time, state)`, `viterbi`
`(sequence, time)`;
forecast `samples (sim, horizon, series)`, `regime_probs (horizon, state)`, `cum_quantiles (horizon, quantile,
series)`; fit one variable per parameter with the dimensions `state`, `series` (by size) or `<name>_<axis>`;
`metrics (fold, horizon, metric)` for backtests. State and series coordinates come from the arguments
(`state_names`, `series_names`; default `s0 ...`, `y0 ...`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

import jax.numpy as jnp
import numpy as np

from hsmmkit.utils.optional import optional_import

if TYPE_CHECKING:
    import xarray as xr

    from hsmmkit.estimation.results import FitResult
    from hsmmkit.inference.results import ForecastResult, PosteriorResult

__all__ = [
    "backtest_to_dataset",
    "fit_to_dataset",
    "forecast_from_dataset",
    "forecast_to_dataset",
    "posterior_from_dataset",
    "posterior_to_dataset",
]


def _xr() -> Any:  # noqa: ANN401
    return optional_import("xarray", extra="xarray")


def _names(given: Sequence[str] | None, n: int, prefix: str) -> list[str]:
    if given is None:
        return [f"{prefix}{i}" for i in range(n)]
    if len(given) != n:
        raise ValueError(f"expected {n} {prefix} names, got {len(given)}")
    return [str(g) for g in given]


def _times_array(times: Any, n: int) -> tuple[np.ndarray, str]:  # noqa: ANN401
    """`(times, kind)`: datetime64[ns] as is, integer step indices as int64, `None` as `arange(n)`."""
    if times is None:
        return np.arange(n, dtype=np.int64), "none"
    arr = np.asarray(times)
    if np.issubdtype(arr.dtype, np.datetime64):
        return arr.astype("datetime64[ns]"), "datetime"
    return arr.astype(np.int64), "int"


def _origin_to_attr(value: Any) -> Any:  # noqa: ANN401
    if isinstance(value, np.datetime64):
        return str(np.datetime_as_string(value.astype("datetime64[ns]"), unit="ns"))
    return int(value)


def _pad(arrays: list[np.ndarray], fill: Any = np.nan) -> np.ndarray:  # noqa: ANN401
    t_max = max(a.shape[0] for a in arrays)
    out = np.full((len(arrays), t_max, *arrays[0].shape[1:]), fill, dtype=arrays[0].dtype)
    for i, a in enumerate(arrays):
        out[i, : a.shape[0]] = a
    return out


def posterior_to_dataset(
    results: PosteriorResult | Sequence[PosteriorResult],
    *,
    ids: Sequence[str] | None = None,
    state_names: Sequence[str] | None = None,
) -> xr.Dataset:
    """One result or a batch as a `Dataset` with a `sequence` dimension (length 1 for one result)."""
    xrmod = _xr()
    seq = [results] if not isinstance(results, Sequence) else list(results)
    n_states = np.asarray(seq[0].filtered).shape[1]
    lengths = np.asarray([np.asarray(r.filtered).shape[0] for r in seq], dtype=np.int64)
    parsed = [_times_array(r.times, int(n)) for r, n in zip(seq, lengths, strict=True)]
    times_list, kind = [p[0] for p in parsed], parsed[0][1]
    labels = [str(i) for i in range(len(seq))] if ids is None else [str(i) for i in ids]
    data: dict[str, Any] = {
        "filtered": (("sequence", "time", "state"), _pad([np.asarray(r.filtered) for r in seq])),
        "smoothed": (("sequence", "time", "state"), _pad([np.asarray(r.smoothed) for r in seq])),
        "viterbi": (
            ("sequence", "time"),
            _pad([np.asarray(r.viterbi, dtype=np.float64) for r in seq]),
        ),
        "times": (
            ("sequence", "time"),
            _pad(times_list, np.datetime64("NaT") if kind == "datetime" else -1),
        ),
        "length": (("sequence",), lengths),
        "loglik": (("sequence",), np.asarray([r.loglik for r in seq], dtype=np.float64)),
        "aic": (("sequence",), np.asarray([r.aic for r in seq], dtype=np.float64)),
        "bic": (("sequence",), np.asarray([r.bic for r in seq], dtype=np.float64)),
        "icl": (("sequence",), np.asarray([r.icl for r in seq], dtype=np.float64)),
    }
    if any(r.path_samples is not None for r in seq):
        n_draw = max(np.asarray(r.path_samples).shape[0] for r in seq if r.path_samples is not None)
        padded = np.full((len(seq), n_draw, int(lengths.max())), np.nan)
        for i, r in enumerate(seq):
            if r.path_samples is not None:
                ps = np.asarray(r.path_samples, dtype=np.float64)
                padded[i, : ps.shape[0], : ps.shape[1]] = ps
        data["path_samples"] = (("sequence", "draw", "time"), padded)
    if any(r.boundary_prob is not None for r in seq):
        data["boundary_prob"] = (
            ("sequence", "time"),
            _pad(
                [
                    np.asarray(
                        r.boundary_prob
                        if r.boundary_prob is not None
                        else np.full(r.viterbi.shape[0], np.nan)
                    )
                    for r in seq
                ]
            ),
        )
    ds = xrmod.Dataset(
        data,
        coords={
            "sequence": labels,
            "state": _names(state_names, n_states, "s"),
            "time": np.arange(int(lengths.max())),
        },
    )
    ds.attrs["times_kind"] = kind
    pruned = np.zeros((len(seq), n_states), dtype=np.uint8)
    for i, r in enumerate(seq):
        pruned[i, list(r.pruned_states)] = 1
    ds["pruned"] = (("sequence", "state"), pruned)
    return cast("xr.Dataset", ds)


def posterior_from_dataset(ds: xr.Dataset) -> list[PosteriorResult]:
    """The results of a dataset written by `posterior_to_dataset` (bitwise; `augmented` is a placeholder)."""
    from hsmmkit.engine.base import Posterior
    from hsmmkit.engine.viterbi import segments
    from hsmmkit.inference.results import PosteriorResult

    out = []
    for i in range(ds.sizes["sequence"]):
        n = int(ds["length"].values[i])
        filt = ds["filtered"].values[i, :n]
        smo = ds["smoothed"].values[i, :n]
        path = ds["viterbi"].values[i, :n].astype(np.int64)
        extra: dict[str, Any] = {}
        if "path_samples" in ds:
            ps = ds["path_samples"].values[i]
            keep = ~np.all(np.isnan(ps), axis=1)
            extra["path_samples"] = ps[keep][:, :n].astype(np.int64) if keep.any() else None
        if "boundary_prob" in ds:
            bp = ds["boundary_prob"].values[i, :n]
            extra["boundary_prob"] = None if np.all(np.isnan(bp)) else bp
        placeholder = Posterior(
            log_alpha=jnp.zeros((n, 0)),
            log_beta=jnp.zeros((n, 0)),
            smoothed=jnp.zeros((n, 0)),
            loglik=jnp.asarray(float(ds["loglik"].values[i])),
            index=None,  # type: ignore[arg-type]
        )
        out.append(
            PosteriorResult(
                times=None if ds.attrs.get("times_kind") == "none" else ds["times"].values[i, :n],  # type: ignore[arg-type]
                filtered=jnp.asarray(filt),
                smoothed=jnp.asarray(smo),
                viterbi=path,
                segments=segments(path),
                augmented=placeholder,
                loglik=float(ds["loglik"].values[i]),
                aic=float(ds["aic"].values[i]),
                bic=float(ds["bic"].values[i]),
                icl=float(ds["icl"].values[i]),
                pruned_states=tuple(int(v) for v in np.flatnonzero(ds["pruned"].values[i])),
                **extra,
            )
        )
    return out


def forecast_to_dataset(
    result: ForecastResult,
    *,
    state_names: Sequence[str] | None = None,
    series_names: Sequence[str] | None = None,
) -> xr.Dataset:
    """A forecast as a `Dataset` (`samples`, `regime_probs`, `cum_quantiles`, `mean`, `var`)."""
    xrmod = _xr()
    samples = np.asarray(result.samples)
    n_sim, h, m = samples.shape
    n_states = np.asarray(result.regime_probs).shape[1]
    ds = xrmod.Dataset(
        {
            "samples": (("sim", "horizon", "series"), samples),
            "regime_probs": (("horizon", "state"), np.asarray(result.regime_probs)),
            "cum_quantiles": (("horizon", "quantile", "series"), np.asarray(result.cum_quantiles)),
            "mean": (("horizon", "series"), np.asarray(result.mean)),
            "var": (("horizon", "series"), np.asarray(result.var)),
            "horizon_times": (("horizon",), _times_array(result.horizon_times, h)[0]),
        },
        coords={
            "sim": np.arange(n_sim),
            "horizon": np.arange(1, h + 1),
            "series": _names(series_names, m, "y"),
            "state": _names(state_names, n_states, "s"),
            "quantile": np.asarray(result.quantile_levels, dtype=float),
        },
    )
    ds.attrs.update(
        origin_time=_origin_to_attr(result.origin_time),
        covariate_forecaster=result.covariate_forecaster,
        seed=int(result.seed),
    )
    return cast("xr.Dataset", ds)


def forecast_from_dataset(ds: xr.Dataset) -> ForecastResult:
    """The `ForecastResult` of a dataset written by `forecast_to_dataset` (bitwise)."""
    from hsmmkit.inference.results import ForecastResult

    return ForecastResult(
        origin_time=(
            np.datetime64(ds.attrs["origin_time"], "ns")
            if isinstance(ds.attrs["origin_time"], str)
            else int(ds.attrs["origin_time"])  # type: ignore[arg-type]
        ),
        horizon_times=ds["horizon_times"].values,
        regime_probs=jnp.asarray(ds["regime_probs"].values),
        samples=jnp.asarray(ds["samples"].values),
        cum_quantiles=jnp.asarray(ds["cum_quantiles"].values),
        mean=jnp.asarray(ds["mean"].values),
        var=jnp.asarray(ds["var"].values),
        quantile_levels=tuple(float(q) for q in ds["quantile"].values),
        covariate_forecaster=str(ds.attrs["covariate_forecaster"]),
        seed=int(ds.attrs["seed"]),
    )


def fit_to_dataset(
    result: FitResult,
    *,
    state_names: Sequence[str] | None = None,
    series_names: Sequence[str] | None = None,
) -> xr.Dataset:
    """A fit as a `Dataset`: one variable per parameter (and `<name>_se` where standard errors exist)."""
    xrmod = _xr()
    spec = result.spec
    states = _names(state_names, spec.n_states, "s")
    series = _names(series_names, spec.n_series, "y")
    variables: dict[str, Any] = {}
    coords: dict[str, Any] = {"state": states, "series": series}
    for name, value in result.params.items():
        arr = np.asarray(value, dtype=np.float64)
        dims: list[str] = []
        for axis, size in enumerate(arr.shape):
            if axis == 0 and size == spec.n_states:
                dims.append("state")
            elif axis == 1 and size == spec.n_series and "state" in dims:
                dims.append("series")
            else:
                dims.append(f"{name.replace('.', '_')}_{axis}")
        variables[name] = (tuple(dims), arr)
        if result.std_errors is not None and name in result.std_errors:
            variables[f"{name}.se"] = (tuple(dims), np.asarray(result.std_errors[name], dtype=np.float64))
    ds = xrmod.Dataset(
        variables, coords={k: v for k, v in coords.items() if any(k in d for d, _ in variables.values())}
    )
    ds.attrs.update(estimator=result.estimator, loglik=float(result.loglik), converged=bool(result.converged))
    return cast("xr.Dataset", ds)


def backtest_to_dataset(result: Any) -> xr.Dataset:  # noqa: ANN401
    """`metrics (fold, horizon, metric)` of a `BacktestResult` / `CVResult` (CV scores: `sequence` rows)."""
    xrmod = _xr()
    frame = result.metrics if hasattr(result, "metrics") else result.scores
    if "fold" not in frame or "metric" not in frame:
        raise ValueError("the result has no (fold, metric) table")
    index = [c for c in ("fold", "horizon", "metric") if c in frame.columns]
    other = [c for c in frame.columns if c not in (*index, "value")]
    if other:  # CV scores carry a sequence column: keep it as an extra dimension
        index = [*index[:1], *other, *index[1:]]
    series = frame.set_index(index)["value"]
    return cast("xr.Dataset", xrmod.Dataset({"metrics": series.to_xarray()}))
