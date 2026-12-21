"""ST-71: the first forecast step uses the covariate row of step `o + 1`, known at the origin `o`.

Covariate row `t` is the lagged value usable at step `t` (CLAUDE.md §3.7). The likelihood uses row `t` for
`A_t`; forecasts and backtests used row `o` (one step stale) for step `o + 1`.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from hsmmkit.config.schema import DataSection, ForecastSection
from hsmmkit.data.contracts import PreparedDataset, PrepStats
from hsmmkit.data.prepare import Preparer
from hsmmkit.data.sources import load_data
from hsmmkit.engine.expanded_hmm import ExpandedHMMEngine
from hsmmkit.evaluation import backtest as bt
from hsmmkit.evaluation.metrics.predictive import one_step_mixture_weights, predictive_regime_probs
from hsmmkit.inference.forecast import MonteCarloForecaster
from hsmmkit.project import NEXT_COVARIATES_FILE, Project
from hsmmkit.testing.source_contract import FIXTURES
from hsmmkit.utils.errors import ConfigError
from tests.helpers.core_config import core_config
from tests.helpers.engine_fixtures import Scenario, fit_of, make_scenario

# --- data layer -------------------------------------------------------------------------------------


def _section(lag: int, time: bool) -> DataSection:
    source: dict[str, Any] = {
        "kind": "pandas",
        "observation_columns": ["y1", "y2"],
        "time_column": "t" if time else None,
        "covariate_columns": ["x"],
    }
    cov = [{"name": "x", "lag": lag, "use_in": ["transition", "emission"], "max_staleness": 2}]
    return DataSection.model_validate({"source": source, "clock": "steps", "covariates": cov})


def _frame(time: bool) -> pd.DataFrame:
    frame = pd.read_csv(FIXTURES / "gauss.csv")
    return frame if time else frame.drop(columns=["t"])


@pytest.mark.parametrize("time", [True, False])
@pytest.mark.parametrize("lag", [1, 2])
def test_st71_next_row_equals_the_full_data_row_and_has_no_lookahead(lag: int, time: bool) -> None:
    """The next row of a truncated window is the full window's row of that step; later data is unseen."""
    section = _section(lag, time)
    full_frame = _frame(time)
    cut = 25
    obs_full, covs_full = load_data(section, obj=full_frame)
    obs_cut, covs_cut = load_data(section, obj=full_frame.iloc[:cut])
    train_end = obs_cut.times[15] if time else 15
    prep = Preparer(section).fit(obs_cut, covs_cut, train_end)
    cut_data, next_row = prep.transform_with_next(obs_cut, covs_cut)
    full_data = prep.transform(obs_full, covs_full)
    assert next_row is not None
    t_cut = int(cut_data.observations.shape[0])
    np.testing.assert_array_equal(np.asarray(full_data.cov_transition)[: t_cut + 1, 0][-1], next_row[0])
    np.testing.assert_array_equal(np.asarray(full_data.cov_transition)[:t_cut], cut_data.cov_transition)

    # No look-ahead: changing every covariate print after the cut leaves the next row unchanged.
    perturbed = full_frame.copy()
    perturbed.loc[cut:, "x"] = perturbed.loc[cut:, "x"] + 1e3
    obs_p, covs_p = load_data(section, obj=perturbed)
    _, next_p = prep.transform_with_next(obs_p, covs_p)  # full length: its next row is after the end
    full_p = prep.transform(obs_p, covs_p)
    np.testing.assert_array_equal(np.asarray(full_p.cov_transition)[t_cut, 0], next_row[0])
    assert next_p is not None


def test_st71_without_covariates_there_is_no_next_row() -> None:
    """No covariates: `transform_with_next` returns `None` and the same dataset as `transform`."""
    section = DataSection.model_validate(
        {"source": {"kind": "pandas", "observation_columns": ["y1"], "time_column": "t"}, "clock": "steps"}
    )
    obs, covs = load_data(section, obj=_frame(True))
    prep = Preparer(section).fit(obs, covs, obs.times[20])
    data, nxt = prep.transform_with_next(obs, covs)
    assert nxt is None
    np.testing.assert_array_equal(
        np.asarray(data.observations), np.asarray(prep.transform(obs, covs).observations)
    )


# --- forecaster -------------------------------------------------------------------------------------


def _duration_covariate_scenario(t_len: int = 40) -> Scenario:
    """Two regimes, geometric sojourns whose rate depends strongly on one duration covariate (steps clock)."""
    sc = make_scenario(2, [1, 1], 1, t_len, n_cov_d=1, seed=5)
    theta = dict(sc.theta)
    theta["duration.rate"] = jnp.asarray([0.3, 0.3])
    theta["duration.c"] = jnp.asarray([[2.0], [-2.0]])
    theta["emission.scale"] = jnp.asarray([0.5, 0.6])
    z = np.zeros((t_len, 1))
    z[-1, 0], z[-2, 0] = -2.0, 2.0  # the last observed row and its predecessor differ strongly
    stats = PrepStats(
        cov_mean=np.zeros(1),
        cov_std=np.ones(1),
        train_window=("1970-01-01", "1970-02-09"),
        cov_names=("z",),
        transforms={"z": []},
        lags={"z": 1},
    )
    data = dataclasses.replace(
        sc.data,
        dt=jnp.ones(t_len),
        nominal_dt=1.0,
        clock="steps",
        cov_duration=jnp.asarray(z),
        cov_names={"transition": (), "duration": ("z",), "emission": ()},
        prep_stats=stats,
    )
    return Scenario(sc.spec, sc.space, theta, data)


def _mc(sc: Scenario) -> MonteCarloForecaster:
    cfg = ForecastSection(horizon=1, n_sim=20000, quantiles=[0.5])
    return MonteCarloForecaster(sc.spec, sc.space, ExpandedHMMEngine(), None, cfg, {})


def test_st71_forecast_uses_next_covariate_row() -> None:
    """One-step regime probabilities match the exact weights of `next_covariates`, not of the last row."""
    sc = _duration_covariate_scenario()
    log_alpha, _ = ExpandedHMMEngine().forward(sc.theta, sc.spec, sc.space, sc.data)
    z_next = jnp.asarray([3.0])
    exact = np.asarray(one_step_mixture_weights(log_alpha[-1], sc.theta, sc.space, 1.0, None, z_next))
    stale = np.asarray(
        one_step_mixture_weights(log_alpha[-1], sc.theta, sc.space, 1.0, None, sc.data.cov_duration[-1])
    )
    n_sim = 20000
    se = np.sqrt(0.25 / n_sim)
    assert np.max(np.abs(exact - stale)) > 20 * se  # the two rows are distinguishable
    res = _mc(sc).forecast(fit_of(sc), sc.data, 1, n_sim, 3, next_covariates=z_next)  # type: ignore[arg-type]
    np.testing.assert_allclose(np.asarray(res.regime_probs)[0], exact, atol=4 * se)


def test_st71_forecast_without_next_row_warns_and_uses_the_last_row() -> None:
    """The fallback keeps the old behaviour (bitwise) and says that the row is stale."""
    sc = _duration_covariate_scenario()
    mc = _mc(sc)
    with pytest.warns(UserWarning, match="one step stale"):
        old = mc.forecast(fit_of(sc), sc.data, 1, 500, 3)  # type: ignore[arg-type]
    explicit = mc.forecast(fit_of(sc), sc.data, 1, 500, 3, next_covariates=sc.data.cov_duration[-1])  # type: ignore[arg-type]
    np.testing.assert_array_equal(np.asarray(old.samples), np.asarray(explicit.samples))


def test_st71_malformed_next_row_is_refused() -> None:
    """A wrong shape or a non-finite value is a `ConfigError` on `next_covariates`."""
    sc = _duration_covariate_scenario()
    for bad in (jnp.asarray([1.0, 2.0]), jnp.asarray([jnp.nan])):
        with pytest.raises(ConfigError, match="next_covariates"):
            _mc(sc).forecast(fit_of(sc), sc.data, 1, 10, 0, next_covariates=bad)  # type: ignore[arg-type]


# --- backtest ---------------------------------------------------------------------------------------


class _Capture:
    """A stand-in `log_score_mixture` metric that records the context it is called with."""

    name = "log_score_mixture"

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **ctx: Any) -> float:  # noqa: ANN401
        self.calls.append(ctx)
        return 0.0


def test_st71_backtest_one_step_consistent_with_filter() -> None:
    """At origin `o` the backtest's one-step mixture equals the filter's predictive of step `o + 1`."""
    sc = _duration_covariate_scenario()
    z = np.random.default_rng(0).normal(size=(sc.data.observations.shape[0], 1)) * 2.0
    data: PreparedDataset = dataclasses.replace(sc.data, cov_duration=jnp.asarray(z))
    engine = ExpandedHMMEngine()
    capture = _Capture()
    origins = range(20, 30)
    bt._forecast_fold(
        fold_index=0,
        origins=origins,
        data=data,
        test_end=31,
        fitted=fit_of(sc),  # type: ignore[arg-type]
        mc=_mc(sc),
        engine=engine,
        space=sc.space,
        metrics=[capture],  # type: ignore[list-item]
        horizons=[1],
        n_sim=20,
        seed=0,
        clock_options={},
        hooks=[],
    )
    post = engine.forward_backward(sc.theta, sc.spec, sc.space, data)
    predictive = np.asarray(predictive_regime_probs(post, sc.theta, sc.spec, sc.space, data))
    assert len(capture.calls) == len(origins)
    for o, ctx in zip(origins, capture.calls, strict=True):
        np.testing.assert_allclose(np.asarray(ctx["mixture_weights"]), predictive[o + 1], atol=1e-10, rtol=0)


# --- project ----------------------------------------------------------------------------------------


def test_st71_project_reads_the_stored_next_row_for_its_dataset(tmp_path: Path) -> None:
    """`next_covariates.json` serves the dataset it was written for; another origin or names get `None`."""
    sc = _duration_covariate_scenario()
    project = Project(core_config(tmp_path), out_dir=tmp_path / "out")
    project.out_dir.mkdir(parents=True)
    origin = str(np.asarray(sc.data.times)[-1])
    path = project.out_dir / NEXT_COVARIATES_FILE
    path.write_text(json.dumps({"origin_time": origin, "names": ["z"], "values": [1.25]}), encoding="utf-8")
    np.testing.assert_array_equal(project._next_covariates_for(sc.data), [1.25])
    shorter = sc.data.window(0, 30)
    assert project._next_covariates_for(shorter) is None  # another origin
    path.write_text(json.dumps({"origin_time": origin, "names": ["w"], "values": [1.0]}), encoding="utf-8")
    assert project._next_covariates_for(sc.data) is None  # other covariates
    project.last_data, project.last_next_covariates = sc.data, np.asarray([0.5])
    np.testing.assert_array_equal(project._next_covariates_for(sc.data), [0.5])  # the in-memory row wins
