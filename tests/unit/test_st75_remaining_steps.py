"""ST-75: expected remaining steps -- one definition (current step included), absorbing regimes `+inf`."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hsmmkit.engine.augmented import _residual_steps, expected_remaining_steps, phase_steps_row
from hsmmkit.engine.base import Posterior
from hsmmkit.engine.expanded_hmm import ExpandedHMMEngine
from hsmmkit.engine.explicit_duration import ExplicitDurationEngine
from hsmmkit.model.params.manager import ParamManager
from hsmmkit.model.spec import ModelSpec
from hsmmkit.online.filter import _remaining_steps
from hsmmkit.statespace.builders import build_expanded, build_explicit
from hsmmkit.statespace.transitions import state_advance_prob
from tests.golden.test_e4_t06b_equivalence import paired_scenarios
from tests.golden.test_e12_t03_absorbing import _model
from tests.helpers.engine_fixtures import DT, make_scenario


def _replace(spec: ModelSpec, **changes: object) -> ModelSpec:
    return ModelSpec(**{**{f.name: getattr(spec, f.name) for f in fields(spec)}, **changes})


def _filtered(post: Posterior) -> Posterior:
    """A posterior whose `smoothed` holds the filtered probabilities `softmax(log_alpha)`."""
    probs = jax.nn.softmax(post.log_alpha, axis=-1)
    return Posterior(post.log_alpha, post.log_beta, probs, post.loglik, post.index, engine=post.engine)


def _mc_steps_to_exit(a_mat: np.ndarray, regime_of: np.ndarray, start: int, n_paths: int) -> np.ndarray:
    """Monte Carlo on the engine's own `A`: steps in the regime from `start`, the current step included."""
    rng = np.random.default_rng(75)
    cum = np.cumsum(a_mat, axis=1)
    state = np.full(n_paths, start)
    count = np.ones(n_paths)
    alive = np.ones(n_paths, dtype=bool)
    regime = regime_of[start]
    for _ in range(5000):
        u = rng.random(n_paths)
        nxt = np.minimum((u[:, None] > cum[state]).sum(axis=1), a_mat.shape[0] - 1)
        stays = alive & (regime_of[nxt] == regime)
        count += stays
        alive = stays
        state = np.where(alive, nxt, state)
        if not alive.any():
            break
    assert not alive.any()
    return count


@pytest.mark.parametrize(("r", "phase", "expected"), [((1, 1), 1, 10.0), ((3, 2), 2, 20.0)])
def test_st75_remaining_geometric(r: tuple[int, int], phase: int, expected: float) -> None:
    """Geometric `a = 0.1` gives `1 / a = 10` (NB `r = 3`, phase 2: `2 / a = 20`); Monte Carlo within 3 SE."""
    sc = make_scenario(2, list(r), 1, 20, seed=1)
    a = 0.1
    theta = {**sc.theta, "duration.rate": jnp.full((2,), -np.log1p(-a) / DT)}
    index = sc.space.index
    regime_of, phase_of = np.asarray(index.regime_of), np.asarray(index.phase_of)
    start = int(np.flatnonzero((regime_of == 0) & (phase_of == phase))[0])
    probs = jnp.zeros(sc.space.n_expanded).at[start].set(1.0)
    got = phase_steps_row(probs, sc.spec, sc.space, theta, jnp.asarray(DT), None)
    assert float(got[0]) == pytest.approx(expected, rel=1e-12)

    a_mat = np.asarray(sc.space.transition_fn(theta, None, None, jnp.asarray(DT))[0])
    draws = _mc_steps_to_exit(a_mat, regime_of, start, 40_000)
    se = draws.std(ddof=1) / np.sqrt(draws.size)
    assert abs(draws.mean() - expected) <= 3.0 * se
    assert abs(draws.mean() - (expected - 1.0)) > 3.0 * se  # not the "future steps only" count


def test_st75_remaining_absorbing_is_inf(tmp_path: Path) -> None:
    """`left_to_right`: the last regime is absorbing; its expected remaining steps are `+inf`, online too."""
    _, data, spec = _model(tmp_path, topology="left_to_right")
    assert data.cov_duration is None
    assert spec.transition.topology.absorbing == (2,)
    space = build_expanded(spec)
    mgr = ParamManager(spec.param_specs)
    theta = mgr.unflatten(mgr.init_u())
    a_state = np.asarray(state_advance_prob(spec, space, theta, data.dt[0], None))
    assert np.all(a_state[np.asarray(space.index.regime_of) == 2] == 0.0)
    assert np.all(a_state[np.asarray(space.index.regime_of) != 2] > 0.0)

    post = ExpandedHMMEngine().forward_backward(theta, spec, space, data)
    rem = np.asarray(expected_remaining_steps(post, spec, theta, data.dt))
    assert np.all(np.isposinf(rem[:, 2]))  # with and without posterior mass
    assert np.all(np.isfinite(rem[:, :2]))
    online = _remaining_steps(theta, spec, space, post.log_alpha[-1], data.dt[-1], jnp.zeros((0,)))
    assert np.isposinf(float(online[2]))

    # gradients through the finite regimes stay finite (double where)
    def total(th: dict[str, jnp.ndarray]) -> jnp.ndarray:
        out = expected_remaining_steps(post, spec, th, data.dt)
        return jnp.sum(out[:, :2])

    grads = jax.grad(total)(theta)
    assert all(np.all(np.isfinite(np.asarray(g))) for g in jax.tree_util.tree_leaves(grads))


@pytest.mark.parametrize("seed", range(3))
def test_st75_remaining_expanded_equals_explicit(seed: int) -> None:
    """Shifted NB, filtered probabilities: phase-based and elapsed-based expectations agree (<= 1e-6)."""
    sc, spec_x, theta = paired_scenarios(seed)
    expanded = _filtered(ExpandedHMMEngine().forward_backward(theta, sc.spec, sc.space, sc.data))
    explicit = _filtered(
        ExplicitDurationEngine().forward_backward(theta, spec_x, build_explicit(spec_x), sc.data)
    )
    assert explicit.engine == "explicit"
    rem_e = np.asarray(expected_remaining_steps(expanded, sc.spec, theta, sc.data.dt))
    rem_x = np.asarray(
        expected_remaining_steps(explicit, spec_x, theta, sc.data.dt, nominal_dt=sc.data.nominal_dt)
    )
    mass = np.asarray(expanded.smoothed @ sc.space.index.collapse)
    ok = mass > 1e-6  # the conditional expectation is only defined where the regime has mass
    np.testing.assert_allclose(rem_x[ok], rem_e[ok], rtol=1e-6)
    # at a regime's entry (elapsed 1) the value is the mean sojourn
    log_pmf = spec_x.duration.log_pmf(theta, spec_x.d_max, sc.data.nominal_dt, None)
    mean = np.sum(np.exp(np.asarray(log_pmf)) * np.arange(1, spec_x.d_max + 1), axis=-1)
    np.testing.assert_allclose(np.asarray(_residual_steps(jnp.asarray(log_pmf)))[:, 0], mean, rtol=1e-12)


def test_st75_explicit_duration_covariates_use_the_segment_start() -> None:
    """With duration covariates the elapsed-`e` table comes from the pmf at the segment start `t - e + 1`."""
    sc = make_scenario(2, [2, 3], 1, 30, n_cov_d=1, seed=4)
    spec_x = ModelSpec(
        **{**{f.name: getattr(sc.spec, f.name) for f in fields(sc.spec)}, "engine": "explicit"}
    )
    n, d_max = spec_x.n_states, spec_x.d_max
    z_d = jnp.asarray(np.linspace(-1.5, 1.5, 30)[:, None])
    t, i, e = 17, 1, 4
    smoothed = jnp.zeros((30, n * d_max)).at[t, i * d_max + e - 1].set(1.0)
    post = Posterior(
        smoothed, smoothed, smoothed, jnp.zeros(()), build_explicit(spec_x).index, engine="explicit"
    )
    rem = expected_remaining_steps(post, spec_x, sc.theta, sc.data.dt, z_d, nominal_dt=DT)
    table = _residual_steps(spec_x.duration.log_pmf(sc.theta, d_max, DT, z_d[t - e + 1]))
    assert float(rem[t, i]) == pytest.approx(float(table[i, e - 1]), rel=1e-12)
    assert float(rem[t, 1 - i]) == 0.0  # no posterior mass


def test_st75_online_matches_offline_remaining() -> None:
    """The online filter's value is the augmented-posterior helper on the same filtered row (bitwise)."""
    sc = make_scenario(3, [3, 4, 2], 1, 60, n_cov_pi=2, n_cov_d=2, seed=11)
    d = sc.data
    log_alpha, _ = ExpandedHMMEngine().forward(sc.theta, sc.spec, sc.space, d)
    post = _filtered(
        Posterior(log_alpha, jnp.zeros_like(log_alpha), log_alpha, jnp.zeros(()), sc.space.index)
    )
    ref = np.asarray(expected_remaining_steps(post, sc.spec, sc.theta, d.dt, d.cov_duration))
    for t in (0, 7, 33, 59):
        got = _remaining_steps(sc.theta, sc.spec, sc.space, log_alpha[t], d.dt[t], d.cov_duration[t])
        np.testing.assert_array_equal(np.asarray(got), ref[t])


@pytest.mark.parametrize("seed", range(2))
def test_st75_left_censored_explicit_equals_expanded_stationary(seed: int) -> None:
    """Left-censored explicit vs expanded `initial: stationary`, filtered, at every step (<= 1e-6).

    The engines' likelihoods agree (E12-T04); the explicit first segment uses the residual-life pmf.
    """
    sc, spec_x, theta = paired_scenarios(seed)
    spec_e = _replace(sc.spec, initial="stationary")
    spec_x = _replace(spec_x, left_censored=True)
    expanded = _filtered(ExpandedHMMEngine().forward_backward(theta, spec_e, build_expanded(spec_e), sc.data))
    explicit = _filtered(
        ExplicitDurationEngine().forward_backward(theta, spec_x, build_explicit(spec_x), sc.data)
    )
    rem_e = np.asarray(expected_remaining_steps(expanded, spec_e, theta, sc.data.dt))
    rem_x = np.asarray(
        expected_remaining_steps(explicit, spec_x, theta, sc.data.dt, nominal_dt=sc.data.nominal_dt)
    )
    mass = np.asarray(expanded.smoothed @ sc.space.index.collapse)
    ok = mass > 1e-6
    assert ok[0].all()  # the first steps, where the residual-life pmf matters, are compared
    np.testing.assert_allclose(rem_x[ok], rem_e[ok], rtol=1e-6)


def test_st75_explicit_gradient_is_finite_for_shifted_negbin() -> None:
    """NB `r >= 3` has two zero pmf cells: the elapsed table's gradient stays finite (no cumlogsumexp)."""
    sc, spec_x, theta = paired_scenarios(1)
    assert max(spec_x.duration.r) >= 3
    post = ExplicitDurationEngine().forward_backward(theta, spec_x, build_explicit(spec_x), sc.data)

    def total(th: dict[str, jnp.ndarray]) -> jnp.ndarray:
        rem = expected_remaining_steps(post, spec_x, th, sc.data.dt, nominal_dt=sc.data.nominal_dt)
        return jnp.sum(rem)

    grads = jax.grad(total)(theta)
    assert all(np.all(np.isfinite(np.asarray(g))) for g in jax.tree_util.tree_leaves(grads))
    assert float(jnp.abs(grads["duration.rate"]).sum()) > 0.0


@pytest.mark.parametrize("n_states", [2, 3])
def test_st75_pair_conditioning_uses_the_pair_rate(n_states: int) -> None:
    """Order 2, `pair` conditioning: state `s` uses its (previous, current) pair's rate `a[rate_index_of[s]]`.

    Before ST-75 the regime's column was used: wrong values for N = 2, a shape error for N = 3.
    """
    sc = make_scenario(n_states, [2] * n_states, 2, 10, seed=3)
    spec = _replace(sc.spec, duration_conditioning="pair")
    space = build_expanded(spec)
    rates = np.linspace(2.0, 9.0, space.n_rates)
    theta = {**sc.theta, "duration.rate": jnp.asarray(rates)}
    n_rows = min(space.n_expanded, 10)
    smoothed = jnp.eye(space.n_expanded)[:n_rows]
    post = Posterior(smoothed, smoothed, smoothed, jnp.zeros(()), space.index)
    got = np.asarray(expected_remaining_steps(post, spec, theta, jnp.full((n_rows,), DT)))
    a = -np.expm1(-rates * DT)
    rate_of = np.asarray(space.rate_index_of)
    phase_of, regime_of = np.asarray(space.index.phase_of), np.asarray(space.index.regime_of)
    for s in range(n_rows):
        expected = (2 - phase_of[s] + 1) / a[rate_of[s]]
        assert got[s, regime_of[s]] == pytest.approx(expected, rel=1e-12)
    assert space.n_rates == n_states * (n_states - 1)  # one rate per (previous, current) pair
