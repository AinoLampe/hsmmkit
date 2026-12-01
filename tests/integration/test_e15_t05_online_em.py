"""E15-T05: online EM in the streaming filter: exactness, tracking, step-change lag, bitwise streaming."""

from __future__ import annotations

import dataclasses
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from hsmmkit.config.schema import EstimationSection
from hsmmkit.data.batch import SequenceBatch
from hsmmkit.engine.estep import expanded_estep
from hsmmkit.engine.expanded_hmm import ExpandedHMMEngine
from hsmmkit.estimation import fit as run_fit
from hsmmkit.online.filter import ExpandedOnlineFilter
from hsmmkit.online.state import load_state, save_state
from hsmmkit.statespace.builders import build_expanded
from hsmmkit.utils.errors import ConfigError, PersistenceError
from tests.helpers import em_models
from tests.helpers.engine_fixtures import make_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "spikes"))
import online_em as drift

_EST = EstimationSection.model_validate(
    {"method": "map", "restarts": 2, "init": ["rolling_kmeans"], "max_iter": 100}
)


@pytest.fixture(scope="module")
def spec(tmp_path_factory: pytest.TempPathFactory) -> Any:  # noqa: ANN401
    """A 2-regime Gaussian / geometric model spec."""
    spec, _ = em_models.build(tmp_path_factory.mktemp("oem"), "gaussian", "geometric")
    return spec


def _fit_on(spec: Any, y: np.ndarray) -> Any:  # noqa: ANN401
    return run_fit(spec, make_dataset(y[:, None], np.ones(len(y))), _EST, 0)


def test_e15_t05_frozen_parameters_and_kappa_one_reproduce_the_offline_estep(spec: Any) -> None:  # noqa: ANN401
    """AC2: with `kappa = 1` and no M-step the running totals equal the offline E-step counts (1e-9)."""
    data = em_models.dataset("gaussian", 400, 3)
    fit = run_fit(spec, data, _EST, 0)
    f = ExpandedOnlineFilter(fit, nominal_dt=1.0, em={"enabled": True, "kappa": 1.0, "burn_in": 10**9})
    state, *_ = f.update_many(f.start(), np.asarray(data.observations), np.asarray(data.dt), None)
    assert f._em is not None
    parts = f._em.split(f._em.totals(state.em.rho, state.log_alpha, state.t))
    stats = expanded_estep(
        ExpandedHMMEngine(), fit.params, spec, build_expanded(spec), SequenceBatch.of(data).padded()
    )
    for name in ("stay", "advance", "occupancy", "jump"):
        want = np.asarray(getattr(stats, name))
        np.testing.assert_allclose(np.asarray(parts[name]), want, rtol=1e-9, atol=1e-9 * want.max())
    fam = f._em._unravel(parts["family"])
    gamma = np.asarray(stats.gamma_regime)[0, :400]
    np.testing.assert_allclose(np.asarray(fam["w"]), gamma.sum(axis=0), rtol=1e-9)
    np.testing.assert_allclose(
        np.asarray(fam["w_y"]), gamma.T @ np.asarray(data.observations)[:, 0], rtol=1e-9
    )
    assert int(state.em.n_updates) == 0


def test_e15_t05_disabled_online_em_is_bitwise_the_plain_filter(spec: Any) -> None:  # noqa: ANN401
    """AC3: `enabled: false` (or absent) gives the E15-T01 filter bit for bit and an `em`-free state."""
    data = em_models.dataset("gaussian", 300, 4)
    fit = run_fit(spec, data, _EST, 0)
    y, dt = np.asarray(data.observations), np.asarray(data.dt)
    plain = ExpandedOnlineFilter(fit, nominal_dt=1.0)
    off = ExpandedOnlineFilter(fit, nominal_dt=1.0, em={"enabled": False, "kappa": 0.6})
    a, fa, *_ = plain.update_many(plain.start(), y, dt, None)
    b, fb, *_ = off.update_many(off.start(), y, dt, None)
    assert a.em is None
    assert b.em is None
    np.testing.assert_array_equal(np.asarray(a.log_alpha), np.asarray(b.log_alpha))
    np.testing.assert_array_equal(np.asarray(fa), np.asarray(fb))
    np.testing.assert_array_equal(np.asarray(a.log_norm), np.asarray(b.log_norm))


def _stream(f: ExpandedOnlineFilter, y: np.ndarray, state: Any, one_by_one: bool) -> Any:  # noqa: ANN401
    dt = np.ones(len(y))
    if not one_by_one:
        return f.update_many(state, y[:, None], dt, None)[0]
    for v in y:
        state = f.update(state, np.array([v]), 1.0, None)[0]
    return state


def test_e15_t05_streaming_is_bitwise_reproducible_and_survives_a_save_load(
    spec: Any,  # noqa: ANN401
    tmp_path: Path,
) -> None:
    """One row at a time, `update_many` and a save / load in the middle give bitwise equal states."""
    y, _, _ = drift.simulate_drift(900, seed=2)
    fit = _fit_on(spec, y[:300])
    cfg = {"enabled": True, "kappa": 0.6, "burn_in": 50, "update_every": 3}
    f = ExpandedOnlineFilter(fit, nominal_dt=1.0, em=cfg)
    rest = y[300:]
    one = _stream(f, rest[:200], f.start(), True)
    many = _stream(f, rest[:200], f.start(), False)
    assert int(one.em.n_updates) > 10
    np.testing.assert_array_equal(np.asarray(one.em.rho), np.asarray(many.em.rho))
    for k in one.em.theta:
        np.testing.assert_array_equal(np.asarray(one.em.theta[k]), np.asarray(many.em.theta[k]))
    # a parameter really moved
    assert not np.array_equal(
        np.asarray(one.em.theta["emission.scale"]), np.asarray(fit.params["emission.scale"])
    )
    half = _stream(f, rest[:100], f.start(), False)
    save_state(half, tmp_path / "st")
    loaded = load_state(tmp_path / "st", fit)
    resumed = _stream(f, rest[100:200], loaded, False)
    direct = _stream(f, rest[100:200], half, False)
    for k in direct.em.theta:
        np.testing.assert_array_equal(np.asarray(resumed.em.theta[k]), np.asarray(direct.em.theta[k]))
    np.testing.assert_array_equal(np.asarray(resumed.log_alpha), np.asarray(direct.log_alpha))
    assert int(resumed.em.n_updates) == int(direct.em.n_updates)


def test_e15_t05_state_format_is_versioned_and_the_em_flag_must_match(spec: Any, tmp_path: Path) -> None:  # noqa: ANN401
    """A state of a newer format version is refused; a state with / without `em` needs the matching filter."""
    import json

    y, _, _ = drift.simulate_drift(400, seed=3)
    fit = _fit_on(spec, y[:300])
    f = ExpandedOnlineFilter(fit, nominal_dt=1.0, em={"enabled": True, "burn_in": 10})
    plain = ExpandedOnlineFilter(fit, nominal_dt=1.0)
    st = _stream(f, y[300:], f.start(), False)
    save_state(st, tmp_path / "s")
    meta = json.loads((tmp_path / "s" / "state.json").read_text(encoding="utf-8"))
    assert meta["state_version"] == 2
    assert meta["online_em"] is True
    with pytest.raises(ConfigError, match="online-EM"):
        plain.update(st, np.array([0.1]), 1.0)
    with pytest.raises(ConfigError, match="online-EM"):
        f.update(plain.start(), np.array([0.1]), 1.0)
    meta["state_version"] = 3
    (tmp_path / "s" / "state.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(PersistenceError, match="format version 3"):
        load_state(tmp_path / "s", fit)


def test_e15_t05_components_and_unsupported_families_stay_fixed(spec: Any) -> None:  # noqa: ANN401
    """`components: [emission]` leaves the duration and jump parameters at the fit's values."""
    y, _, _ = drift.simulate_drift(1200, seed=4)
    fit = _fit_on(spec, y[:300])
    f = ExpandedOnlineFilter(
        fit, nominal_dt=1.0, em={"enabled": True, "burn_in": 20, "components": ["emission"]}
    )
    st = _stream(f, y[300:], f.start(), False)
    assert not np.array_equal(
        np.asarray(st.em.theta["emission.scale"]), np.asarray(fit.params["emission.scale"])
    )
    for k in ("duration.rate", "transition.pi_rows"):
        np.testing.assert_array_equal(np.asarray(st.em.theta[k]), np.asarray(fit.params[k]))


def test_e15_t05_a_student_t_emission_is_kept_fixed_with_a_warning(tmp_path: Path) -> None:
    """No closed-form M-step: the component is dropped and listed in a warning; the rest is updated."""
    spec, _ = em_models.build(tmp_path, "student_t", "geometric")
    data = em_models.dataset("student_t", 400, 1)
    fit = run_fit(spec, data, _EST, 0)
    with pytest.warns(UserWarning, match="emission"):
        f = ExpandedOnlineFilter(fit, nominal_dt=1.0, em={"enabled": True, "burn_in": 30})
    assert f._em is not None
    assert "emission" not in f._em.active
    st = _stream(f, np.asarray(data.observations)[:, 0], f.start(), False)
    np.testing.assert_array_equal(np.asarray(st.em.theta["emission.s"]), np.asarray(fit.params["emission.s"]))


def _sigma_path(f: ExpandedOnlineFilter, y: np.ndarray, block: int) -> tuple[np.ndarray, np.ndarray]:
    state, path, idx = f.start(), [], []
    for s in range(0, len(y), block):
        e = min(s + block, len(y))
        state = f.update_many(state, y[s:e, None], np.ones(e - s), None)[0]
        path.append(np.max(np.asarray(state.em.theta["emission.scale"]).ravel()))
        idx.append(e)
    return np.asarray(idx), np.asarray(path)


def test_e15_t05_it_tracks_a_linear_drift_of_one_scale(spec: Any) -> None:  # noqa: ANN401
    """AC1: sigma of regime 1 drifts +50 % over 20 000 steps: mean absolute error after burn-in < 10 %."""
    y, _, sigma1 = drift.simulate_drift(20_000, seed=0)
    fit = _fit_on(spec, y[:1000])
    f = ExpandedOnlineFilter(fit, nominal_dt=1.0, em={"enabled": True})  # the defaults: kappa 0.6
    state = f.start(make_dataset(y[:1000, None], np.ones(1000)))
    idx, path = [], []
    for s in range(1000, 20_000, 50):
        e = min(s + 50, 20_000)
        state = f.update_many(state, y[s:e, None], np.ones(e - s), None)[0]
        path.append(np.max(np.asarray(state.em.theta["emission.scale"]).ravel()))
        idx.append(e - 1)
    idx_a, path_a = np.asarray(idx), np.asarray(path)
    keep = idx_a >= 2000
    err = np.abs(path_a[keep] - sigma1[idx_a[keep]]) / sigma1[idx_a[keep]]
    assert err.mean() < 0.10


def _step_series(t_len: int, t0: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z, state = np.zeros(t_len, dtype=int), 0
    for t in range(t_len):
        z[t] = state
        if rng.random() < 1 / 25:
            state = 1 - state
    sig = np.where(np.arange(t_len) < t0, 1.2, 1.8)
    return rng.normal(np.where(z == 0, 0.0, 1.5), np.where(z == 0, 0.5, sig))


def test_e15_t05_a_step_change_of_a_scale_is_followed_within_500_steps(spec: Any) -> None:  # noqa: ANN401
    """AC1: time to 90 % of a `1.2 -> 1.8` scale step at t = 2000 is below 500 steps (3 seeds, kappa 0.6)."""
    for seed in range(3):
        y = _step_series(5000, 2000, seed)
        fit = _fit_on(spec, y[:1000])
        f = ExpandedOnlineFilter(fit, nominal_dt=1.0, em={"enabled": True})
        state = f.start(make_dataset(y[:1000, None], np.ones(1000)))
        reached = None
        for s in range(1000, 5000, 25):
            state = f.update_many(state, y[s : s + 25, None], np.ones(25), None)[0]
            if s + 25 > 2000 and np.max(np.asarray(state.em.theta["emission.scale"])) >= 1.2 + 0.9 * 0.6:
                reached = s + 25 - 2000
                break
        assert reached is not None, f"seed {seed}: the 90 % level was never reached"
        assert reached < 500, f"seed {seed}: lag {reached}"


def test_e15_t05_snapshot_fit_carries_the_current_parameters(spec: Any, tmp_path: Path) -> None:  # noqa: ANN401
    """`OnlineSession.snapshot_fit()` returns a `FitResult` with the current online parameters."""
    from hsmmkit.config.schema import parse_project_config
    from hsmmkit.online.session import OnlineSession
    from tests.helpers.core_config import core_raw

    y, _, _ = drift.simulate_drift(900, seed=5)
    fit = _fit_on(spec, y[:300])
    raw = core_raw(tmp_path)
    raw["online"] = {"em": {"enabled": True, "burn_in": 30}}
    cfg = parse_project_config(raw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        session = OnlineSession(fit, cfg, nominal_dt=1.0)
    session.emit_params = True
    result = {}
    for v in y[300:]:
        result = session.push({"x": float(v)})
    assert "params" in result
    snap = session.snapshot_fit()
    assert not np.array_equal(
        np.asarray(snap.params["emission.scale"]), np.asarray(fit.params["emission.scale"])
    )
    np.testing.assert_array_equal(
        np.asarray(snap.params["emission.scale"]), np.asarray(session.state.em.theta["emission.scale"])
    )
    plain = OnlineSession(fit, parse_project_config(core_raw(tmp_path)), nominal_dt=1.0)
    with pytest.raises(ConfigError, match="online EM"):
        plain.snapshot_fit()
    assert dataclasses.is_dataclass(snap)


def test_e15_t05_stream_cli_emits_the_parameters(tmp_path: Path) -> None:
    """`OnlineSession.snapshot_fit()` returns a `FitResult` with the current online parameters."""
    import json

    import pandas as pd
    from ruamel.yaml import YAML
    from typer.testing import CliRunner

    from hsmmkit.cli.app import app
    from tests.helpers.core_config import core_raw

    y, _, _ = drift.simulate_drift(700, seed=6)
    pd.DataFrame({"t": pd.bdate_range("2020-01-01", periods=700).strftime("%Y-%m-%d"), "x": y}).to_csv(
        tmp_path / "data.csv", index=False
    )
    raw = core_raw(tmp_path)
    raw["data"]["source"] = {
        "kind": "csv",
        "path": str(tmp_path / "data.csv"),
        "observation_columns": ["x"],
        "time_column": "t",
    }
    raw["project"]["output_dir"] = str(tmp_path / "runs")
    raw["estimation"].update(restarts=1, max_iter=60)
    raw["online"] = {"em": {"enabled": True, "burn_in": 20}}
    config = tmp_path / "config.yaml"
    with config.open("w", encoding="utf-8") as fh:
        YAML(typ="safe").dump(raw, fh)
    runner, out = CliRunner(), tmp_path / "out"
    assert runner.invoke(app, ["--out", str(out), "fit", str(config)]).exit_code == 0
    rows = pd.read_csv(tmp_path / "data.csv").iloc[300:]
    feed = tmp_path / "feed.csv"
    rows.to_csv(feed, index=False)
    result = runner.invoke(
        app,
        [
            "--out",
            str(out),
            "stream",
            str(config),
            "--model",
            str(out / "core_demo.hsmm"),
            "--input",
            str(feed),
            "--emit",
            "filtered,params",
            "--state",
            str(tmp_path / "state"),
            "--every",
            "50",
        ],
    )
    assert result.exit_code == 0, result.output
    lines = [json.loads(line) for line in result.output.splitlines() if line.startswith("{")]
    assert lines
    assert all("params" in line and "emission.scale" in line["params"] for line in lines)
    first, last = lines[0]["params"]["emission.scale"], lines[-1]["params"]["emission.scale"]
    assert first != last  # the parameters moved
    meta = json.loads((tmp_path / "state" / "state.json").read_text(encoding="utf-8"))
    assert meta["online_em"] is True


def test_e15_t05_totals_match_the_offline_estep_for_negative_binomial_durations_and_masked_steps(
    tmp_path: Path,
) -> None:
    """Multi-phase (NB `r = 2, 3`) durations and unobserved steps: totals still equal the offline counts."""
    nb_spec, _ = em_models.build(tmp_path, "gaussian", "negbin")
    data = em_models.dataset("gaussian", 300, 5)
    mask = np.ones((300, 1), dtype=bool)
    mask[40:47] = False
    mask[200] = False
    masked = dataclasses.replace(data, mask=mask)
    fit = run_fit(nb_spec, masked, _EST, 0)
    f = ExpandedOnlineFilter(fit, nominal_dt=1.0, em={"enabled": True, "kappa": 1.0, "burn_in": 10**9})
    ys = np.where(mask, np.asarray(masked.observations), np.nan)
    state = f.update_many(f.start(), ys, np.asarray(masked.dt), None)[0]
    assert f._em is not None
    parts = f._em.split(f._em.totals(state.em.rho, state.log_alpha, state.t))
    stats = expanded_estep(
        ExpandedHMMEngine(), fit.params, nb_spec, build_expanded(nb_spec), SequenceBatch.of(masked).padded()
    )
    for name in ("stay", "advance", "occupancy", "jump"):
        want = np.asarray(getattr(stats, name))
        np.testing.assert_allclose(np.asarray(parts[name]), want, rtol=1e-8, atol=1e-8 * max(want.max(), 1.0))
    fam = f._em._unravel(parts["family"])
    gamma = np.asarray(stats.gamma_regime)[0, :300]
    np.testing.assert_allclose(np.asarray(fam["w"]), (gamma * mask).sum(axis=0), rtol=1e-8)


def test_e15_t05_a_warm_start_streams_the_history_through_the_recursion(spec: Any) -> None:  # noqa: ANN401
    """`start(initial)` with online EM: `t` and the statistics cover the history; filtering continues."""
    y, _, _ = drift.simulate_drift(700, seed=7)
    initial = make_dataset(y[:400, None], np.ones(400))
    fit = run_fit(spec, initial, _EST, 0)
    f = ExpandedOnlineFilter(fit, em={"enabled": True, "burn_in": 50})
    state = f.start(initial)
    assert int(state.t) == 400
    assert state.em is not None
    assert int(state.em.n_updates) > 300
    assert float(np.abs(np.asarray(state.em.rho)).sum()) > 0
    after = f.update_many(state, y[400:, None], np.ones(300), None)[0]
    assert int(after.t) == 700


def test_e15_t05_a_non_finite_m_step_entry_keeps_its_previous_value(spec: Any) -> None:  # noqa: ANN401
    """A regime whose statistics vanish (0/0) must not turn a parameter into NaN."""
    import jax.numpy as jnp

    y, _, _ = drift.simulate_drift(400, seed=8)
    fit = _fit_on(spec, y[:300])
    f = ExpandedOnlineFilter(fit, nominal_dt=1.0, em={"enabled": True, "burn_in": 10})
    assert f._em is not None
    totals = jnp.zeros(f._em.k_total)  # no mass anywhere
    out = f._em._mstep(dict(fit.params), totals, jnp.asarray(1.0))
    for k, v in out.items():
        assert np.all(np.isfinite(np.asarray(v))), k
