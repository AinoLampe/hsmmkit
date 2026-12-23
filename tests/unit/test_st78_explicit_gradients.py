"""ST-78: finite, correct gradients of the explicit-duration engine for pmfs with zero cells."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hsmmkit.data.contracts import BoundaryConstraints
from hsmmkit.engine.expanded_hmm import ExpandedHMMEngine
from hsmmkit.engine.explicit_duration import ExplicitDurationEngine
from hsmmkit.estimation.map import fit
from hsmmkit.model.duration.negbin import NegBinDuration
from hsmmkit.plugins import REGISTRY
from hsmmkit.statespace.builders import build_explicit
from hsmmkit.utils.logspace import reverse_log_cumsum
from tests.golden.test_e4_t06b_equivalence import paired_scenarios
from tests.helpers.engine_fixtures import make_explicit_scenario
from tests.helpers.gem_models import build, dataset

_NINF = -np.inf


def _assert_finite(tree: Any) -> None:  # noqa: ANN401
    for leaf in jax.tree.leaves(tree):
        assert np.all(np.isfinite(np.asarray(leaf))), tree


def _check_fd(fn: Any, theta: dict[str, jax.Array], step: float = 1e-6, rel: float = 1e-5) -> None:  # noqa: ANN401
    """`grad(fn)` against central differences (Part I Appendix D), every entry of every leaf."""
    grad = jax.grad(fn)(theta)
    _assert_finite(grad)
    for name, value in theta.items():
        base = np.asarray(value, dtype=float)
        fd = np.zeros_like(base)
        for idx in np.ndindex(base.shape):
            up, down = base.copy(), base.copy()
            up[idx] += step
            down[idx] -= step
            fd[idx] = (
                float(fn({**theta, name: jnp.asarray(up)})) - float(fn({**theta, name: jnp.asarray(down)}))
            ) / (2 * step)
        scale = np.maximum(np.abs(fd), 1.0)
        assert np.max(np.abs(np.asarray(grad[name]) - fd) / scale) <= rel, (name, grad[name], fd)


# --- the helper ---------------------------------------------------------------------------------


@pytest.mark.parametrize("axis", [0, 1, -1])
def test_st78_reverse_log_cumsum_matches_cumlogsumexp(axis: int) -> None:
    """Forward values bitwise equal to `cumlogsumexp`, with `-inf` runs at both ends and inside."""
    x = np.random.default_rng(0).normal(scale=30.0, size=(5, 7, 9))
    x[0, :, :4] = _NINF
    x[1, 2, :] = _NINF
    x[:, 3, 5:] = _NINF
    x[2, :3, 2:4] = _NINF
    xj = jnp.asarray(x)
    want = jax.lax.cumlogsumexp(xj, axis=axis % 3, reverse=True)
    assert np.array_equal(np.asarray(reverse_log_cumsum(xj, axis=axis)), np.asarray(want))


def test_st78_reverse_log_cumsum_gradient_is_autodiff_on_finite_input() -> None:
    """Both derivative modes equal autodiff of `cumlogsumexp` where the input is finite."""
    x = jnp.asarray(np.random.default_rng(1).normal(scale=3.0, size=(4, 6)))
    w = jnp.asarray(np.random.default_rng(2).normal(size=(4, 6)))
    new = jax.grad(lambda v: jnp.sum(w * reverse_log_cumsum(v, axis=1)))(x)
    ref = jax.grad(lambda v: jnp.sum(w * jax.lax.cumlogsumexp(v, axis=1, reverse=True)))(x)
    np.testing.assert_allclose(np.asarray(new), np.asarray(ref), rtol=1e-10, atol=1e-12)
    _, d_new = jax.jvp(lambda v: reverse_log_cumsum(v, axis=1), (x,), (w,))
    _, d_ref = jax.jvp(lambda v: jax.lax.cumlogsumexp(v, axis=1, reverse=True), (x,), (w,))
    np.testing.assert_allclose(np.asarray(d_new), np.asarray(d_ref), rtol=1e-10, atol=1e-12)


def test_st78_reverse_log_cumsum_gradient_with_neg_inf_runs() -> None:
    """The ticket's case, an all-`-inf` row and a deep tail: the exact finite gradient, also second order."""
    x = jnp.array([_NINF, _NINF, -1.0, -2.0])
    grad = jax.grad(lambda v: jnp.sum(reverse_log_cumsum(v, axis=0)[2:]))(x)
    share = np.exp(-1.0) / (np.exp(-1.0) + np.exp(-2.0))
    np.testing.assert_allclose(np.asarray(grad), [0.0, 0.0, share, 2.0 - share], rtol=1e-12)

    empty = jax.grad(lambda v: jnp.sum(jnp.where(jnp.isfinite(v), 1.0, 0.0) * reverse_log_cumsum(v, 0)))
    assert np.array_equal(np.asarray(empty(jnp.full((4,), _NINF))), np.zeros(4))

    deep = jnp.array([0.0, -2000.0, -2001.0, _NINF, _NINF])  # exp underflows on a common scale
    grad = jax.grad(lambda v: reverse_log_cumsum(v, axis=0)[1])(deep)
    np.testing.assert_allclose(np.asarray(grad), [0.0, share, 1.0 - share, 0.0, 0.0], rtol=1e-12)

    hess = jax.hessian(lambda v: reverse_log_cumsum(v, axis=0)[0])(x)
    _assert_finite(hess)


# --- the explicit engine ------------------------------------------------------------------------


def test_st78_explicit_grad_finite_negbin_r3() -> None:
    """NB `r = (2, 3)`: finite gradients, equal to the expanded engine's (rel <= 1e-6)."""
    sc, spec_x, theta = paired_scenarios(1)
    space_x = build_explicit(spec_x)
    explicit = jax.grad(lambda th: ExplicitDurationEngine().loglik(th, spec_x, space_x, sc.data))(theta)
    expanded = jax.grad(lambda th: ExpandedHMMEngine().loglik(th, sc.spec, sc.space, sc.data))(theta)
    _assert_finite(explicit)
    for name in theta:
        np.testing.assert_allclose(np.asarray(explicit[name]), np.asarray(expanded[name]), rtol=1e-6)


def test_st78_explicit_posterior_derivatives_are_finite() -> None:
    """Forward, forward-backward (smoothed and segment weights) differentiate without NaN."""
    sc = _negbin(3)
    eng = ExplicitDurationEngine()
    weights = jnp.asarray(np.random.default_rng(5).normal(size=(30, 2 * 12)))

    def smoothed(th: dict[str, jax.Array]) -> jax.Array:
        post = eng.forward_backward(th, sc.spec, sc.space, sc.data)
        return jnp.sum(weights * post.smoothed) + post.loglik

    def filtered(th: dict[str, jax.Array]) -> jax.Array:
        log_alpha, loglik = eng.forward(th, sc.spec, sc.space, sc.data)
        ok = jnp.isfinite(log_alpha)
        return jnp.sum(jnp.where(ok, jnp.where(ok, log_alpha, 0.0), 0.0)) + loglik

    _check_fd(smoothed, sc.theta)
    _assert_finite(jax.grad(filtered)(sc.theta))


def _negbin(r: int) -> Any:  # noqa: ANN401
    sc = make_explicit_scenario(2, 12, 30, family="negbin", seed=1)
    return replace(sc, spec=replace(sc.spec, duration=NegBinDuration(r=(r, r), cov_idx=())))


def _scenario_check(sc: Any) -> None:  # noqa: ANN401
    _check_fd(lambda th: ExplicitDurationEngine().loglik(th, sc.spec, sc.space, sc.data), sc.theta)


@pytest.mark.parametrize("r", [1, 2, 3, 5])
def test_st78_explicit_grad_vs_finite_differences_negbin(r: int) -> None:
    """Shifted NB with `r` phases: `p(d) = 0` for `d < r`."""
    _scenario_check(_negbin(r))


def test_st78_explicit_grad_vs_finite_differences_left_censored() -> None:
    """The first segment uses the residual-life pmf (`residual_log_pmf`)."""
    sc = _negbin(3)
    _scenario_check(replace(sc, spec=replace(sc.spec, left_censored=True)))


def test_st78_explicit_grad_vs_finite_differences_labels_and_boundaries() -> None:
    """Label and boundary masks put zero cells into the per-start pmf and survival tables."""
    sc = _negbin(3)
    allowed = np.ones((30, 2), dtype=bool)
    allowed[3:8, 1] = False
    allowed[20:25, 0] = False
    data = replace(sc.data, labels=jnp.asarray(allowed), boundaries=BoundaryConstraints((14,), (27,)))
    _scenario_check(replace(sc, data=data))


def _theta_from(spec: Any) -> dict[str, jax.Array]:  # noqa: ANN401
    from hsmmkit.model.params.manager import ParamManager

    manager = ParamManager(spec.param_specs)
    return dict(manager.unflatten(manager.init_u()))


def _config_check(spec: Any, theta: dict[str, jax.Array], t_len: int = 30) -> None:  # noqa: ANN401
    data = dataset(np.random.default_rng(4).normal(size=(t_len, 1)))
    space = build_explicit(spec)
    _check_fd(lambda th: ExplicitDurationEngine().loglik(th, spec, space, data), theta)


def test_st78_explicit_grad_vs_finite_differences_absorbing(tmp_path: Path) -> None:
    """`left_to_right`: the absorbing row of the pmf table is `delta_{D_max}` (all other cells `-inf`)."""
    spec = build(tmp_path, 3, 12, duration="negbin", topology="left_to_right")
    assert spec.transition.topology.absorbing
    _config_check(spec, _theta_from(spec))


def test_st78_explicit_grad_vs_finite_differences_nonparametric_zeros(tmp_path: Path) -> None:
    """A nonparametric pmf with zero cells (floored at `1e-12` by the family)."""
    spec = build(tmp_path, 2, 10)
    theta = _theta_from(spec)
    pmf = np.random.default_rng(6).dirichlet(np.ones(10), size=2)
    pmf[:, :2] = 0.0
    pmf[1, 7:] = 0.0
    theta["duration.logits"] = jnp.asarray(pmf / pmf.sum(axis=1, keepdims=True))
    data = dataset(np.random.default_rng(4).normal(size=(30, 1)))
    space = build_explicit(spec)
    grad = jax.grad(lambda th: ExplicitDurationEngine().loglik(th, spec, space, data))(theta)
    _assert_finite(grad)
    rest = {k: v for k, v in theta.items() if k != "duration.logits"}
    _check_fd(
        lambda th: ExplicitDurationEngine().loglik({**theta, **th}, spec, space, data),
        rest,
    )


def test_st78_explicit_grad_vs_finite_differences_duration_dependent_jumps(tmp_path: Path) -> None:
    """The dense `(regime, elapsed)` transition takes its hazards from the survival function."""
    cfg_extra = {
        "family": "negbin",
        "r": [3, 3, 3],
        "params": {"rate": {"mode": "free", "init_mean_sojourn_steps": [6.0, 6.0, 6.0]}},
        "duration_dependent_jumps": True,
    }
    spec = build(tmp_path, 3, 10, duration_cfg=cfg_extra)
    theta = _theta_from(spec)
    assert spec.duration_dependent_jumps
    _config_check(spec, theta, t_len=20)


# --- MAP fit ------------------------------------------------------------------------------------


def test_st78_explicit_map_fit_negbin_r3(tmp_path: Path) -> None:
    """A MAP fit of an explicit NB `r = 3` model converges and agrees with the expanded-engine fit."""
    y = np.random.default_rng(8).normal(size=(300, 1))
    y[60:130] = 2.5 + 0.7 * y[60:130]
    y[200:260] = 2.5 + 0.7 * y[200:260]
    data = dataset(y)
    results = {}
    for engine in ("explicit", "expanded"):
        duration = {
            "family": "negbin",
            "r": [3, 3],
            "params": {"rate": {"mode": "free", "init_mean_sojourn_steps": [40.0, 40.0]}},
        }
        cfg, spec = build(
            tmp_path,
            2,
            400,
            duration_cfg=duration,
            engine=engine,
            means=[0.0, 2.0],
            scales=[1.0, 1.0],
            return_cfg=True,
        )
        results[engine] = fit(spec, data, cfg.estimation, seed=2)
    explicit, expanded = results["explicit"], results["expanded"]
    assert explicit.converged
    assert np.isfinite(explicit.objective)
    assert np.all(np.isfinite(np.asarray(explicit.uparams)))
    assert explicit.loglik == pytest.approx(expanded.loglik, rel=1e-6)


def test_st78_explicit_gem_fit_negbin_r3_reaches_the_map_optimum(tmp_path: Path) -> None:
    """The GEM duration M-step is differentiated too: with NaN gradients it stalled below the optimum."""
    y = np.random.default_rng(8).normal(size=(300, 1))
    y[60:130] = 2.5 + 0.7 * y[60:130]
    y[200:260] = 2.5 + 0.7 * y[200:260]
    data = dataset(y)
    duration = {
        "family": "negbin",
        "r": [3, 3],
        "params": {"rate": {"mode": "free", "init_mean_sojourn_steps": [40.0, 40.0]}},
    }
    cfg, spec = build(
        tmp_path, 2, 400, duration_cfg=duration, means=[0.0, 2.0], scales=[1.0, 1.0], return_cfg=True
    )
    by_map = fit(spec, data, cfg.estimation, seed=2)
    gem_cfg = cfg.estimation.model_copy(update={"method": "gem", "max_iter": 200})
    by_gem = REGISTRY.get("estimator", "gem").fit(spec, data, gem_cfg, seed=2)
    assert by_gem.loglik == pytest.approx(by_map.loglik, rel=1e-5)
