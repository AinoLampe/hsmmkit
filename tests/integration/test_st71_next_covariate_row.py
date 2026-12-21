"""ST-71: the first forecast step uses the covariate row of step `o + 1`, known at the origin `o`.

Covariate row `t` is the lagged value usable at step `t` (CLAUDE.md §3.7). The likelihood uses row `t` for
`A_t`; forecasts and backtests used row `o` (one step stale) for step `o + 1`.
"""

from __future__ import annotations

import dataclasses
import json
import warnings
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from hsmmkit.config.schema import DataSection, ForecastSection, parse_project_config
from hsmmkit.data.contracts import PreparedDataset, PrepStats
from hsmmkit.data.prepare import Preparer
from hsmmkit.data.sources import load_data
from hsmmkit.engine.expanded_hmm import ExpandedHMMEngine
from hsmmkit.engine.explicit_duration import ExplicitDurationEngine
from hsmmkit.evaluation import backtest as bt
from hsmmkit.evaluation.metrics.predictive import one_step_mixture_weights, predictive_regime_probs
from hsmmkit.inference.covariate_forecasters import ARForecaster, FreezeForecaster
from hsmmkit.inference.forecast import MonteCarloForecaster
from hsmmkit.persistence.results import read_prepared
from hsmmkit.project import NEXT_COVARIATES_FILE, Project
from hsmmkit.testing.source_contract import FIXTURES
from hsmmkit.utils.errors import ConfigError
from tests.helpers.core_config import core_raw
from tests.helpers.engine_fixtures import Scenario, fit_of, make_explicit_scenario, make_scenario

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


def _explicit_duration_covariate_scenario(t_len: int = 40) -> Scenario:
    """Explicit engine, gamma sojourns (mean 4 steps) whose scale depends on one entry-time covariate."""
    sc = make_explicit_scenario(2, 60, t_len, family="gamma", n_cov_d=1, seed=5)
    theta = {
        **sc.theta,
        "duration.shape": jnp.asarray([2.0, 2.0]),
        "duration.scale": jnp.asarray([2.0, 2.0]),
        "duration.c": jnp.asarray([[1.5], [1.5]]),
    }
    base = _duration_covariate_scenario(t_len).data
    data = dataclasses.replace(
        sc.data,
        dt=base.dt,
        nominal_dt=1.0,
        clock="steps",
        cov_duration=jnp.zeros((t_len, 1)),
        cov_names=base.cov_names,
        prep_stats=base.prep_stats,
    )
    return Scenario(sc.spec, sc.space, theta, data)


def test_st71_explicit_forecast_starts_new_segments_with_the_next_row() -> None:
    """Explicit engine: a segment entered at the first forecast step uses the next row's duration link.

    The origin segment keeps its entry-time pmf, so step 1 does not depend on the next row (bitwise, same
    random stream); steps 2..4 do (the new segments' sojourn scale is `2 exp(1.5 z)`).
    """
    sc = _explicit_duration_covariate_scenario()
    cfg = ForecastSection(horizon=4, n_sim=20000, quantiles=[0.5])
    mc = MonteCarloForecaster(sc.spec, sc.space, ExplicitDurationEngine(), FreezeForecaster(), cfg, {})
    n_sim = 20000
    probs = {
        z: np.asarray(
            mc.forecast(fit_of(sc), sc.data, 4, n_sim, 3, next_covariates=jnp.asarray([z])).regime_probs  # type: ignore[arg-type]
        )
        for z in (-2.0, 2.0)
    }
    np.testing.assert_array_equal(probs[-2.0][0], probs[2.0][0])
    se = np.sqrt(0.25 / n_sim)
    assert np.max(np.abs(probs[-2.0][1:] - probs[2.0][1:])) > 20 * se


def test_st71_ar_covariate_path_starts_from_the_next_row() -> None:
    """`ar` forecaster, `h = 3`: row 0 is the next row and row 1 continues the VAR(1) from it."""
    sc = _duration_covariate_scenario()
    rng = np.random.default_rng(1)
    z = np.zeros((40, 1))
    for t in range(1, 40):
        z[t, 0] = 0.6 * z[t - 1, 0] + rng.normal()
    data = dataclasses.replace(sc.data, cov_duration=jnp.asarray(z))
    cfg = ForecastSection(horizon=3, n_sim=4000, quantiles=[0.5])
    mc = MonteCarloForecaster(sc.spec, sc.space, ExpandedHMMEngine(), ARForecaster(), cfg, {})
    z_next = np.asarray([2.5])
    paths, _, kind = mc._cov_paths(data, 3, 4000, 0, next_covariates=z_next)
    assert kind == "ar"
    paths = np.asarray(paths)
    np.testing.assert_array_equal(paths[:, 0, :], np.broadcast_to(z_next, (4000, 1)))
    fitted = ARForecaster().fit(data)
    assert fitted.c is not None
    assert fitted.phi is not None
    assert fitted.chol_cov is not None
    expected = fitted.c + fitted.phi @ z_next
    se = float(fitted.chol_cov[0, 0]) / np.sqrt(4000)
    np.testing.assert_allclose(paths[:, 1, :].mean(axis=0), expected, atol=4 * se)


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


def _project(tmp_path: Path, time: bool) -> tuple[Project, pd.DataFrame]:
    """A one-series project with one lag-1 transition covariate, 120 rows (business days or step index)."""
    raw = core_raw(tmp_path)
    source: dict[str, Any] = {"kind": "pandas", "observation_columns": ["y"], "covariate_columns": ["x"]}
    if time:
        source["time_column"] = "t"
    raw["data"] = {
        "source": source,
        "clock": "steps",
        "covariates": [{"name": "x", "lag": 1, "use_in": ["transition"], "max_staleness": 2}],
    }
    raw["model"]["transition"]["covariates"] = ["x"]
    raw["estimation"]["max_iter"] = 5
    rng = np.random.default_rng(0)
    n = 120
    frame = pd.DataFrame({"y": rng.normal(0.0, 0.01, n), "x": rng.normal(size=n)})
    if time:
        frame["t"] = pd.bdate_range("2020-01-01", periods=n)
    return Project(parse_project_config(raw), out_dir=tmp_path / "out"), frame


@pytest.mark.parametrize("time", [True, False])
def test_st71_project_reads_the_stored_next_row_for_its_dataset(tmp_path: Path, time: bool) -> None:
    """`load_data(write=True)` -> `read_prepared` (as the CLI does): the stored row is found for that dataset.

    Step-index times come back from parquet as `datetime64[ns]`; the key is the same `int64` either way.
    """
    project, frame = _project(tmp_path, time)
    data = project.load_data(obj=frame, write=True)
    row = project.last_next_covariates
    assert row is not None
    back = read_prepared(project.out_dir / "prepared.parquet")
    np.testing.assert_array_equal(project._next_covariates_for(back), row)
    np.testing.assert_array_equal(project._next_covariates_for(data), row)  # in memory


def test_st71_project_refuses_a_row_of_other_units_or_snapshots(tmp_path: Path) -> None:
    """Same last time and names but other standardization or snapshots: the stored row is not used."""
    project, frame = _project(tmp_path, True)
    project.load_data(obj=frame, write=True)
    back = read_prepared(project.out_dir / "prepared.parquet")
    restat = dataclasses.replace(
        back, prep_stats=dataclasses.replace(back.prep_stats, cov_std=back.prep_stats.cov_std * 2.0)
    )
    assert project._next_covariates_for(restat) is None
    assert project._next_covariates_for(dataclasses.replace(back, snapshot_ids=("other",))) is None
    path = project.out_dir / NEXT_COVARIATES_FILE
    stored = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**stored, "names": ["w"]}), encoding="utf-8")
    assert project._next_covariates_for(back) is None  # other covariates


def test_st71_project_fit_on_a_window_does_not_reuse_the_row_of_the_full_data(tmp_path: Path) -> None:
    """`load_data` then `fit(full.window(0, 80))`: the row after the full data (39 steps ahead) is not used.

    The forecast from the window falls back to its last row with a warning (no silent look-ahead).
    """
    project, frame = _project(tmp_path, True)
    full = project.load_data(obj=frame)
    assert project._next_covariates_for(full) is not None
    short = full.window(0, 80)
    fit = project.fit(short)
    assert project.last_data is short
    assert project._next_covariates_for(short) is None
    with pytest.warns(UserWarning, match="next_covariates"):
        project.forecast(fit, short, horizon=2, n_sim=8)


def test_st71_project_forecast_uses_the_stored_row_without_a_warning(tmp_path: Path) -> None:
    """End to end on step-index data, as the CLI runs it: no warning from a fresh `Project`.

    `load_data(write=True)` runs in one `Project`; a fresh `Project` reads `prepared.parquet` and forecasts
    with the stored row.
    """
    project, frame = _project(tmp_path, False)
    project.load_data(obj=frame, write=True)
    fresh = Project(project.config, out_dir=project.out_dir)
    back = read_prepared(fresh.out_dir / "prepared.parquet")
    fit = fresh.fit(back)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*next_covariates.*")
        fresh.forecast(fit, back, horizon=2, n_sim=8)
