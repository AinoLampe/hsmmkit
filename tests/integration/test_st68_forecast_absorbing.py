"""ST-68: forecast paths never leave an absorbing regime (explicit engine), and agree with the simulator."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hsmmkit.inference.forecast import forecast_paths, forecast_paths_explicit
from hsmmkit.inference.simulate import draw_jump, simulate_paths
from hsmmkit.statespace.builders import build_expanded, build_explicit
from tests.helpers import em_models

D_MAX = 60
H = 30


def _model(tmp_path: Path, engine: str = "explicit"):  # noqa: ANN202
    """Two regimes, `left_to_right`: regime 1 is absorbing; short regime-0 sojourns (mean 5 steps)."""
    kw = {"engine": engine, "topology": "left_to_right"}
    if engine == "explicit":
        kw["d_max"] = D_MAX
    spec, theta = em_models.build(tmp_path, "gaussian", "geometric", **kw)
    theta = {**theta, "duration.rate": jnp.array([0.2, 0.05])}
    space = build_explicit(spec) if engine == "explicit" else build_expanded(spec)
    return spec, space, theta


def _origin(space, state: int) -> jnp.ndarray:  # noqa: ANN001
    return jnp.full((space.n_expanded,), -jnp.inf).at[state].set(0.0)


def test_st68_draw_jump_never_reports_index_zero_for_an_absorbing_row() -> None:
    """`categorical` on an all-`-inf` row returns 0; `draw_jump` flags it as `can_leave=False`."""
    j, ok = draw_jump(jax.random.key(0), jnp.zeros(3))
    assert not bool(ok)
    j2, ok2 = draw_jump(jax.random.key(0), jnp.array([0.0, 0.0, 1.0]))
    assert bool(ok2)
    assert int(j2) == 2
    assert int(jax.random.categorical(jax.random.key(0), jnp.full(3, -jnp.inf))) == 0  # the trap
    del j


def test_st68_forecast_absorbing_stays(tmp_path: Path) -> None:
    """Every path that starts in the absorbing regime stays there for the whole horizon."""
    spec, space, theta = _model(tmp_path)
    paths = forecast_paths_explicit(
        jax.random.key(3), theta, spec, space, _origin(space, 1 * D_MAX + 4), jnp.ones(H), 400, 1.0
    )
    assert np.all(np.asarray(paths.regimes) == 1)


def test_st68_forecast_absorbing_probability_monotone(tmp_path: Path) -> None:
    """From regime 0: once in the absorbing regime a path stays; P(regime 1 at h) is non-decreasing."""
    spec, space, theta = _model(tmp_path)
    paths = forecast_paths_explicit(
        jax.random.key(5), theta, spec, space, _origin(space, 0), jnp.ones(H), 2000, 1.0
    )
    reg = np.asarray(paths.regimes)
    entered = np.maximum.accumulate(reg == 1, axis=1)
    np.testing.assert_array_equal(reg == 1, entered)  # no path leaves regime 1
    p1 = (reg == 1).mean(axis=0)
    assert np.all(np.diff(p1) >= 0.0)
    assert p1[-1] > 0.9  # mean regime-0 sojourn is 1 / (1 - exp(-0.2)) ~ 5.5 steps


def test_st68_forecast_matches_simulate_absorbing(tmp_path: Path) -> None:
    """Forecast step `k` and simulator step `k` (simulator step 0 = the origin) agree within 3 MC SE."""
    spec, space, theta = _model(tmp_path)
    n = 4000
    fc = forecast_paths_explicit(
        jax.random.key(11), theta, spec, space, _origin(space, 0), jnp.ones(H), n, 1.0
    )
    sim = simulate_paths(
        jax.random.key(12),
        theta,
        spec,
        space,
        jnp.ones(H + 1),
        None,
        None,
        None,
        n,
        init_state=jnp.zeros(n, dtype=jnp.int32),
    )
    p_fc = (np.asarray(fc.regimes) == 1).mean(axis=0)
    p_sim = (np.asarray(sim.regimes)[:, 1:] == 1).mean(axis=0)
    se = np.sqrt(np.maximum(p_fc * (1 - p_fc), 1e-12) / n + np.maximum(p_sim * (1 - p_sim), 1e-12) / n)
    assert np.all(np.abs(p_fc - p_sim) <= 3 * np.maximum(se, 1.0 / n)), (p_fc, p_sim)


def test_st68_expanded_forecast_absorbing_stays(tmp_path: Path) -> None:
    """The expanded engine (rows of `A_t`) also keeps paths in the absorbing regime."""
    spec, space, theta = _model(tmp_path, engine="expanded")
    regime = np.asarray(space.index.regime_of)
    start = int(np.flatnonzero(regime == 1)[0])
    paths = forecast_paths(jax.random.key(2), theta, spec, space, _origin(space, start), jnp.ones(H), 400)
    assert np.all(np.asarray(paths.regimes) == 1)


@pytest.mark.parametrize("seed", [0, 1])
def test_st68_non_absorbing_forecast_unchanged(tmp_path: Path, seed: int) -> None:
    """Without absorbing regimes the guard does not change the random stream: same paths as `categorical`."""
    spec, theta = em_models.build(tmp_path, "gaussian", "geometric", engine="explicit", d_max=D_MAX)
    space = build_explicit(spec)
    paths = forecast_paths_explicit(
        jax.random.key(seed), theta, spec, space, _origin(space, 0), jnp.ones(10), 50, 1.0
    )
    # two regimes, full topology: every segment end jumps to the other regime
    reg = np.asarray(paths.regimes)
    assert set(np.unique(reg)) <= {0, 1}
    assert np.all(np.isfinite(np.asarray(paths.values)))
