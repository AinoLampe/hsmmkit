"""ST-67: exact stationary distributions (linear solve instead of a fixed number of power iterations)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from hsmmkit.config.yaml_io import parse_project_config
from hsmmkit.data.contracts import ObservationSet
from hsmmkit.data.prepare import Preparer
from hsmmkit.engine.explicit_duration import _stationary_jump
from hsmmkit.model.build import build_model_spec
from hsmmkit.model.duration.geometric import GeometricDuration
from hsmmkit.model.duration.negbin import NegBinDuration
from hsmmkit.model.emission.gaussian import GaussianFamily
from hsmmkit.model.spec import ModelSpec
from hsmmkit.model.transition import JumpTransition
from hsmmkit.statespace.builders import build_expanded, initial_log_rho, stationary_distribution
from hsmmkit.utils.errors import ConfigError
from tests.helpers.core_config import core_raw


def test_st67_stationary_exact_two_state() -> None:
    """A persistent two-state chain (mean sojourns 500 and 2000 steps): `[0.2, 0.8]` to 1e-12."""
    a = jnp.array([[1 - 0.002, 0.002], [0.0005, 1 - 0.0005]])
    pi = np.asarray(stationary_distribution(a))
    np.testing.assert_allclose(pi, [0.2, 0.8], atol=1e-12)


@pytest.mark.parametrize(
    ("p", "expected"),
    [
        ([[0.0, 1.0], [1.0, 0.0]], [0.5, 0.5]),
        ([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], [1 / 3, 1 / 3, 1 / 3]),
        # periodic with a non-uniform answer: a uniform start is not a fixed point (old code: 1/3 each)
        ([[0.0, 1.0, 0.0], [0.5, 0.0, 0.5], [0.0, 1.0, 0.0]], [0.25, 0.5, 0.25]),
    ],
)
def test_st67_stationary_periodic(p: list[list[float]], expected: list[float]) -> None:
    """Periodic chains (plain power iteration oscillates) have their exact stationary distribution."""
    np.testing.assert_allclose(np.asarray(stationary_distribution(jnp.array(p))), expected, atol=1e-14)
    np.testing.assert_allclose(np.asarray(_stationary_jump(jnp.array(p))), expected, atol=1e-14)


def test_st67_stationary_jump_persistent() -> None:
    """Explicit-engine jump-chain helper, a slowly mixing chain (the lazy iteration under-converged)."""
    a = jnp.array([[1 - 0.002, 0.002], [0.0005, 1 - 0.0005]])
    np.testing.assert_allclose(np.asarray(_stationary_jump(a)), [0.2, 0.8], atol=1e-12)


def test_st67_transient_state_zero_mass_and_finite_gradient() -> None:
    """One transient state: zero mass; `_safe_log` keeps exact zeros at `-inf` without NaN gradients."""
    from hsmmkit.statespace.builders import _safe_log

    def chain(x: jax.Array) -> jax.Array:
        return jnp.array([[1.0 - x, x, 0.0], [0.0, 0.9, 0.1], [0.0, 0.2, 0.8]])

    pi = np.asarray(stationary_distribution(chain(jnp.asarray(0.3))))
    np.testing.assert_allclose(pi, [0.0, 2 / 3, 1 / 3], atol=1e-12)

    def f(x: jax.Array) -> jax.Array:
        return jax.nn.logsumexp(_safe_log(stationary_distribution(chain(x))) + jnp.array([0.5, 1.0, -1.0]))

    assert np.isfinite(float(jax.grad(f)(jnp.asarray(0.3))))

    exact = jnp.array([0.0, 2 / 3, 1 / 3])
    assert float(_safe_log(exact)[0]) == -np.inf
    grad = np.asarray(jax.grad(lambda p: jax.nn.logsumexp(_safe_log(p) + jnp.array([0.5, 1.0, -1.0])))(exact))
    assert np.all(np.isfinite(grad))
    assert grad[0] == 0.0


@settings(max_examples=60)
@given(
    n=st.integers(min_value=2, max_value=7),
    stay=st.sampled_from([0.0, 0.5, 0.99, 0.999]),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_st67_stationary_property(n: int, stay: float, seed: int) -> None:
    """Random irreducible stochastic matrices (diagonals up to 0.999): `pi P = pi`, `sum pi = 1`, `pi > 0`."""
    rng = np.random.default_rng(seed)
    off = rng.dirichlet(np.ones(n - 1), size=n)
    p = np.zeros((n, n))
    for i in range(n):
        p[i, np.arange(n) != i] = (1.0 - stay) * off[i]
        p[i, i] = stay
    pi = np.asarray(stationary_distribution(jnp.asarray(p)))
    np.testing.assert_allclose(pi @ p, pi, atol=1e-10)
    assert abs(pi.sum() - 1.0) <= 1e-12
    assert np.all(pi > 0)


def test_st67_stationary_gradient_matches_finite_differences() -> None:
    """`jax.grad` through the solve vs central differences (step 1e-6): rel <= 1e-5 (Appendix D)."""

    def f(x: jax.Array) -> jax.Array:
        a = jnp.array([[1 - x[0], x[0], 0.0], [0.0, 1 - x[1], x[1]], [x[2], 0.0, 1 - x[2]]])
        w = jnp.array([1.0, -2.0, 3.0])
        return jnp.sum(w * stationary_distribution(a))

    x0 = jnp.array([0.002, 0.01, 0.0007])
    g = np.asarray(jax.grad(f)(x0))
    h = 1e-6
    fd = np.array([(float(f(x0.at[k].add(h))) - float(f(x0.at[k].add(-h)))) / (2 * h) for k in range(3)])
    np.testing.assert_allclose(g, fd, rtol=1e-5)


def _spec(duration: object) -> ModelSpec:
    return ModelSpec(
        n_states=2,
        n_series=1,
        emission=GaussianFamily(),
        duration=duration,  # type: ignore[arg-type]
        transition=JumpTransition(),
        order=1,
        duration_conditioning="current",
        engine="expanded",
        d_max=10,
        initial="stationary",
        param_specs=(),
    )


@pytest.mark.parametrize(
    ("duration", "rate"),
    [(GeometricDuration(), [1 / 500.0, 1 / 2000.0]), (NegBinDuration(r=(3, 2)), [3 / 600.0, 2 / 900.0])],
)
def test_st67_initial_stationary_persistent_expanded_chain(duration: object, rate: list[float]) -> None:
    """`initial: stationary` of a persistent expanded chain satisfies `rho A_bar = rho` to 1e-10.

    With mean sojourns of 500-2000 steps the 500 power iterations used before left errors of ~40 %.
    """
    spec = _spec(duration)
    space = build_expanded(spec)
    theta = {"duration.rate": jnp.asarray(rate), "transition.pi_rows": jnp.array([[1.0], [1.0]])}
    rho = np.exp(np.asarray(initial_log_rho(spec, space, theta, nominal_dt=1.0)))
    a_bar, _ = space.transition_fn(theta, None, None, jnp.asarray(1.0))
    np.testing.assert_allclose(rho @ np.asarray(a_bar), rho, atol=1e-10)
    assert abs(rho.sum() - 1.0) <= 1e-12
    # regime occupancy = mean sojourn share (alternating two-state jump chain)
    regime = np.asarray(space.index.regime_of)
    occ = np.array([rho[regime == i].sum() for i in range(2)])
    means = np.asarray(spec.duration.mean_sojourn(theta, 1.0))
    assert means.min() > 400.0
    np.testing.assert_allclose(occ, means / means.sum(), atol=1e-10)


def _build(tmp_path: Path, topology: Any, **model: Any) -> Any:  # noqa: ANN401
    raw = core_raw(tmp_path)
    m = raw["model"]
    m["n_states"] = 3
    m["topology"] = topology
    m["emission"]["params"] = {
        "mean": {"mode": "free", "init": [0.0, 0.2, 0.4]},
        "scale": {"mode": "free", "init": [0.5, 0.8, 1.1]},
    }
    m["duration"]["params"]["rate"]["init_mean_sojourn_steps"] = [10.0] * 3
    m.update(model)
    cfg = parse_project_config(raw)
    t = 40
    y = np.random.default_rng(0).normal(size=t)
    times = pd.bdate_range("2020-01-01", periods=t).to_numpy().astype("datetime64[ns]")
    obs = ObservationSet(("x",), times, y.reshape(-1, 1), "memory", "s")
    data = Preparer(cfg.data).fit(obs, [], train_end=times[-1]).transform(obs, [])
    return build_model_spec(cfg, data)


def test_st67_stationary_initial_refused_without_unique_stationary(tmp_path: Path) -> None:
    """Absorbing / one-way topologies are not irreducible (zero or ambiguous mass): `ConfigError` at build."""
    with pytest.raises(ConfigError) as err:
        _build(tmp_path, "left_to_right", initial_state="stationary")
    assert err.value.path == "model.initial_state"
    with pytest.raises(ConfigError) as err2, pytest.warns(UserWarning, match="implies initial_state"):
        _build(tmp_path, "left_to_right", left_censored=True)
    assert err2.value.path == "model.left_censored"
    spec = _build(tmp_path, "cyclic", initial_state="stationary")  # strongly connected: fine
    assert spec.initial == "stationary"
