"""E16-T02: pandas / xarray conversions of the result objects, schemas and bitwise round trips."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from hsmmkit.config.schema import EstimationSection, ForecastSection
from hsmmkit.engine.expanded_hmm import ExpandedHMMEngine
from hsmmkit.estimation import fit as run_fit
from hsmmkit.inference.decode import decode
from hsmmkit.inference.forecast import MonteCarloForecaster
from hsmmkit.interop.pandas import forecast_frames, posterior_frame
from hsmmkit.statespace.builders import build_expanded
from tests.helpers import em_models

_EST = EstimationSection.model_validate(
    {"method": "map", "restarts": 1, "init": ["rolling_kmeans"], "max_iter": 60}
)


@pytest.fixture(scope="module")
def fitted(tmp_path_factory: pytest.TempPathFactory) -> tuple[object, object, object]:
    """`(spec, data, fit)` of a 2-regime Gaussian / geometric model, T = 200."""
    spec, _ = em_models.build(tmp_path_factory.mktemp("conv"), "gaussian", "geometric")
    data = em_models.dataset("gaussian", 200, 1)
    return spec, data, run_fit(spec, data, _EST, 0)


def test_e16_t02_posterior_pandas_schema(fitted: tuple[object, object, object]) -> None:
    """AC2: `time, sequence, state, filtered, smoothed, viterbi`, one row per step and state, state names."""
    _, data, fit = fitted
    post = decode(fit, data)  # type: ignore[arg-type]
    frame = post.to_pandas(state_names=["calm", "wild"])
    assert list(frame.columns) == ["time", "sequence", "state", "filtered", "smoothed", "viterbi"]
    assert len(frame) == 400
    assert set(frame["state"]) == {"calm", "wild"}
    np.testing.assert_allclose(frame.groupby("time")["smoothed"].sum(), 1.0, atol=1e-9)
    batch = posterior_frame([post, post], ids=["a", "b"])
    assert set(batch["sequence"]) == {"a", "b"}
    assert len(batch) == 800


def test_e16_t02_fit_and_result_tables(fitted: tuple[object, object, object]) -> None:
    """`FitResult.to_pandas()` is `name, index, value, se`; backtest / CV results return their long tables."""
    _, _, fit = fitted
    table = fit.to_pandas()  # type: ignore[attr-defined]
    assert list(table.columns) == ["name", "index", "value", "se"]
    assert "emission.mean" in set(table["name"])
    assert table["value"].notna().all()
    from hsmmkit.evaluation.results import BacktestResult
    from hsmmkit.selection.cv import CVResult

    long = pd.DataFrame(
        {
            "fold": [0, 0, 1, 1],
            "horizon": [1, 1, 1, 1],
            "metric": ["a", "b", "a", "b"],
            "value": [1.0, 2.0, 3.0, 4.0],
        }
    )
    bt = BacktestResult(folds=pd.DataFrame(), metrics=long, summary=pd.DataFrame())
    assert bt.to_pandas() is long
    cv = CVResult(
        folds=pd.DataFrame(),
        scores=long.rename(columns={}).assign(sequence=["x", "y", "x", "y"]).drop(columns="horizon"),
        summary=pd.DataFrame(),
        extras={},
    )
    assert "value" in cv.to_pandas().columns


def test_e16_t02_forecast_pandas_schema(fitted: tuple[object, object, object]) -> None:
    """AC2: quantile table `horizon, time, series, quantile, value`, samples `sim, horizon, series, value`."""
    spec, data0, fit = fitted
    data = dataclasses.replace(data0, clock="steps")  # type: ignore[type-var]
    mc = MonteCarloForecaster(
        spec,
        build_expanded(spec),
        ExpandedHMMEngine(),
        None,
        ForecastSection(horizon=3, n_sim=20, quantiles=[0.1, 0.5, 0.9]),
        {},  # type: ignore[arg-type]
    )
    fc = mc.forecast(fit, data, 3, 20, 5)  # type: ignore[arg-type]
    q = fc.to_pandas(series_names=["ret"])
    assert list(q.columns) == ["horizon", "time", "series", "quantile", "value"]
    assert len(q) == 3 * 3 * 1
    both = forecast_frames(fc, samples=True)
    assert list(both["samples"].columns) == ["sim", "horizon", "series", "value"]  # type: ignore[index]
    assert len(both["samples"]) == 20 * 3  # type: ignore[index]


xr = pytest.importorskip("xarray")


@pytest.mark.xarray
def test_e16_t02_posterior_xarray_round_trip_is_bitwise_single_and_batched(
    fitted: tuple[object, object, object],
) -> None:
    """AC1: `from_xarray(to_xarray(x))` equals `x` bitwise, for one result and a batch of unequal lengths."""
    from hsmmkit.interop.xarray import posterior_from_dataset, posterior_to_dataset

    _, data, fit = fitted
    post = decode(fit, data, samples=5, seed=3)  # type: ignore[arg-type]
    ds = post.to_xarray(state_names=["calm", "wild"])
    assert dict(ds["filtered"].sizes) == {"sequence": 1, "time": 200, "state": 2}
    assert dict(ds["viterbi"].sizes) == {"sequence": 1, "time": 200}
    back = type(post).from_xarray(ds)
    for name in ("times", "viterbi", "path_samples"):
        np.testing.assert_array_equal(getattr(back, name), getattr(post, name))
    np.testing.assert_array_equal(np.asarray(back.filtered), np.asarray(post.filtered))
    np.testing.assert_array_equal(np.asarray(back.smoothed), np.asarray(post.smoothed))
    assert (back.loglik, back.aic, back.bic, back.icl) == (post.loglik, post.aic, post.bic, post.icl)
    assert back.segments == post.segments
    short = decode(fit, data.window(0, 150))  # type: ignore[attr-defined]
    ds2 = posterior_to_dataset([post, short], ids=["long", "short"])
    again = posterior_from_dataset(ds2)
    assert [len(r.viterbi) for r in again] == [200, 150]
    np.testing.assert_array_equal(np.asarray(again[1].smoothed), np.asarray(short.smoothed))
    np.testing.assert_array_equal(np.asarray(again[0].filtered), np.asarray(post.filtered))
    with pytest.raises(ValueError, match="posterior_from_dataset"):
        type(post).from_xarray(ds2)


@pytest.mark.xarray
def test_e16_t02_forecast_and_fit_xarray(fitted: tuple[object, object, object]) -> None:
    """Forecast round trip is bitwise; the fit dataset has a variable per parameter with named dimensions."""
    spec, data0, fit = fitted
    data = dataclasses.replace(data0, clock="steps")  # type: ignore[type-var]
    mc = MonteCarloForecaster(
        spec,
        build_expanded(spec),
        ExpandedHMMEngine(),
        None,
        ForecastSection(horizon=4, n_sim=15, quantiles=[0.1, 0.9]),
        {},  # type: ignore[arg-type]
    )
    fc = mc.forecast(fit, data, 4, 15, 2)  # type: ignore[arg-type]
    ds = fc.to_xarray()
    assert dict(ds["samples"].sizes) == {"sim": 15, "horizon": 4, "series": 1}
    assert dict(ds["regime_probs"].sizes) == {"horizon": 4, "state": 2}
    assert dict(ds["cum_quantiles"].sizes) == {"horizon": 4, "quantile": 2, "series": 1}
    back = type(fc).from_xarray(ds)
    np.testing.assert_array_equal(np.asarray(back.samples), np.asarray(fc.samples))
    np.testing.assert_array_equal(np.asarray(back.cum_quantiles), np.asarray(fc.cum_quantiles))
    np.testing.assert_array_equal(np.asarray(back.regime_probs), np.asarray(fc.regime_probs))
    np.testing.assert_array_equal(back.horizon_times, fc.horizon_times)
    assert back.origin_time == fc.origin_time
    assert (back.seed, back.covariate_forecaster, back.quantile_levels) == (
        fc.seed,
        fc.covariate_forecaster,
        fc.quantile_levels,
    )
    fds = fit.to_xarray(state_names=["calm", "wild"])  # type: ignore[attr-defined]
    assert fds["emission.mean"].dims[0] == "state"
    assert list(fds["state"].values) == ["calm", "wild"]


@pytest.mark.xarray
def test_e16_t02_integer_and_missing_times_pruned_states_and_boundary_probabilities_round_trip(
    fitted: tuple[object, object, object],
) -> None:
    """Step-index times stay integers, `times=None` becomes `None`, `pruned_states` is per sequence."""
    from hsmmkit.interop.xarray import posterior_from_dataset, posterior_to_dataset

    _, data, fit = fitted
    base = decode(fit, data, samples=4, seed=1)  # type: ignore[arg-type]
    steps = dataclasses.replace(
        base, times=np.arange(200), pruned_states=(1,), boundary_prob=np.linspace(0, 1, 200)
    )
    none = dataclasses.replace(base, times=None, pruned_states=(), path_samples=None, boundary_prob=None)  # type: ignore[arg-type]
    back = posterior_from_dataset(posterior_to_dataset(steps))[0]
    assert back.times.dtype == np.int64
    np.testing.assert_array_equal(back.times, steps.times)
    np.testing.assert_array_equal(back.boundary_prob, steps.boundary_prob)  # type: ignore[arg-type]
    assert back.pruned_states == (1,)
    again = posterior_from_dataset(posterior_to_dataset(none))[0]
    assert again.times is None
    assert again.boundary_prob is None
    assert again.path_samples is None
    mixed = posterior_from_dataset(
        posterior_to_dataset([steps, dataclasses.replace(steps, pruned_states=())])
    )
    assert [r.pruned_states for r in mixed] == [(1,), ()]
    frame = posterior_frame(none)
    assert list(frame["time"].iloc[::2][:3]) == [0, 1, 2]
