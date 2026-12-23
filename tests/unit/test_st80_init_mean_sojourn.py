"""ST-80: `init_from_mean_sojourn` of the phase families hits the discrete mean sojourn exactly."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from hsmmkit.config.schema import parse_project_config
from hsmmkit.estimation.init import _reachable
from hsmmkit.model.build import BuildInputs, build_model_spec_from
from hsmmkit.model.duration.geometric import GeometricDuration
from hsmmkit.model.duration.negbin import NegBinDuration
from hsmmkit.model.duration.poisson import PoissonDuration
from hsmmkit.model.emission.gaussian import GaussianFamily
from hsmmkit.model.params.manager import ParamManager
from hsmmkit.model.spec import ModelSpec
from hsmmkit.model.transition import JumpTransition
from hsmmkit.statespace.builders import build_expanded
from hsmmkit.statespace.transitions import state_advance_prob
from tests.helpers.core_config import core_raw
from tests.helpers.engine_fixtures import DT

_DTS = [1.0, DT]


def _discrete_mean(family: Any, theta: Any, r: np.ndarray, dt: float) -> np.ndarray:  # noqa: ANN401
    """`r / a` with `a` from `state_advance_prob`, the probability the engines' `A_t` uses."""
    spec = _spec_around(family, len(r))
    space = build_expanded(spec)
    a_state = np.asarray(state_advance_prob(spec, space, theta, jnp.asarray(dt)))
    first = np.asarray(space.phase1_idx)
    return r / a_state[first]


def _spec_around(family: Any, n: int) -> Any:  # noqa: ANN401
    """A minimal expanded `ModelSpec` around `family`."""
    return ModelSpec(
        n_states=n,
        n_series=1,
        emission=GaussianFamily(),
        duration=family,
        transition=JumpTransition(),
        order=1,
        duration_conditioning="current",
        engine="expanded",
        d_max=10,
        initial="uniform",
        param_specs=(),
    )


@pytest.mark.parametrize("dt", _DTS)
def test_st80_geometric_init_hits_mean(dt: float) -> None:
    """`1 / a` equals the requested mean, under the `steps` clock and a year-fraction step."""
    family = GeometricDuration()
    mean = np.array([2.0, 3.0, 10.0, 25.0, 200.0])
    theta = family.init_from_mean_sojourn(jnp.asarray(mean), dt)
    np.testing.assert_allclose(np.asarray(family.mean_sojourn(theta, dt)) / dt, mean, rtol=1e-12)
    got = _discrete_mean(family, theta, np.ones(len(mean)), dt)
    np.testing.assert_allclose(got, mean, rtol=1e-12)


@pytest.mark.parametrize("dt", _DTS)
@pytest.mark.parametrize("r", [1, 2, 3, 5])
def test_st80_negbin_init_hits_mean(r: int, dt: float) -> None:
    """`r / a` equals the requested mean, down to just above the minimum of `r` steps."""
    mean = np.array([m for m in (2.0, 3.0, 10.0, 25.0, 200.0) if m > r] + [r + 0.5])
    family = NegBinDuration(r=(r,) * len(mean))
    theta = family.init_from_mean_sojourn(jnp.asarray(mean), dt)
    np.testing.assert_allclose(np.asarray(family.mean_sojourn(theta, dt)) / dt, mean, rtol=1e-12)
    got = _discrete_mean(family, theta, np.full(len(mean), float(r)), dt)
    np.testing.assert_allclose(got, mean, rtol=1e-12)


def test_st80_poisson_init_hits_mean() -> None:
    """The shifted Poisson (`d = 1 + Poisson`) was already exact."""
    family = PoissonDuration()
    mean = np.array([1.5, 3.0, 25.0])
    theta = family.init_from_mean_sojourn(jnp.asarray(mean), DT)
    got = family.mean_sojourn_steps_truncated(theta, 200, DT)
    np.testing.assert_allclose(np.asarray(got), mean, rtol=1e-10)


@pytest.mark.parametrize(
    ("duration", "means"), [("geometric", [1.0, 30.0]), ("negbin", [2.0, 30.0]), ("negbin", [15.0, 2.5])]
)
def test_st80_negbin_init_infeasible_mean(tmp_path: Path, duration: str, means: list[float]) -> None:
    """A mean of at most `r` steps warns with the config path and starts finite."""
    block: dict[str, Any] = {
        "family": duration,
        "params": {"rate": {"mode": "free", "init_mean_sojourn_steps": means}},
    }
    if duration == "negbin":
        block["r"] = [2, 3]
    with pytest.warns(UserWarning, match=r"model\.duration\.params\.rate\.init_mean_sojourn_steps"):
        _, _, theta = _build(tmp_path, block)
    assert np.all(np.isfinite(np.asarray(theta["duration.rate"])))


def _build(tmp_path: Path, block: dict[str, Any]) -> tuple[Any, Any, Any]:
    raw = core_raw(tmp_path)
    raw["model"]["duration"] = block
    cfg = parse_project_config(raw)
    spec = build_model_spec_from(cfg, BuildInputs(n_series=1, cov_names={}, clock="steps", nominal_dt=1.0))
    manager = ParamManager(spec.param_specs)
    return cfg, spec, manager.unflatten(manager.init_u())


def test_st80_feasible_means_do_not_warn(tmp_path: Path) -> None:
    """No warning for reachable targets."""
    block = {
        "family": "negbin",
        "r": [2, 3],
        "params": {"rate": {"mode": "free", "init_mean_sojourn_steps": [3.0, 25.0]}},
    }
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="model.duration")
        _build(tmp_path, block)


def test_st80_init_consistent_across_engines(tmp_path: Path) -> None:
    """One config: the expanded and explicit NB models start with the same mean sojourn."""
    block = {
        "family": "negbin",
        "r": [2, 3],
        "params": {"rate": {"mode": "free", "init_mean_sojourn_steps": [3.0, 25.0]}},
    }
    means = []
    for engine in ("expanded", "explicit"):
        raw = core_raw(tmp_path)
        raw["model"]["duration"] = block
        raw["model"]["engine"] = engine
        raw["model"]["d_max"] = 600
        cfg = parse_project_config(raw)
        spec = build_model_spec_from(
            cfg, BuildInputs(n_series=1, cov_names={}, clock="steps", nominal_dt=1.0)
        )
        manager = ParamManager(spec.param_specs)
        theta = manager.unflatten(manager.init_u())
        if engine == "expanded":
            means.append(np.asarray(spec.duration.mean_sojourn(theta, 1.0)))
        else:
            pmf = np.exp(np.asarray(spec.duration.log_pmf(theta, 600, 1.0, None)))
            means.append(pmf @ np.arange(1, 601))
    np.testing.assert_allclose(means[0], [3.0, 25.0], rtol=1e-10)
    np.testing.assert_allclose(means[1], means[0], rtol=1e-10)


def test_st80_data_driven_means_stay_above_the_minimum(tmp_path: Path) -> None:
    """Short data runs must not start at the clamped (flat) rate."""
    block = {"family": "negbin", "r": [2, 3], "params": {"rate": {"mode": "free"}}}
    _, spec, _ = _build(tmp_path, block)
    got = _reachable(spec, np.array([1.0, 30.0]))
    np.testing.assert_allclose(np.asarray(got), [2.5, 30.0])


def test_st80_clamped_state_does_not_move_the_prior_center(tmp_path: Path) -> None:
    """The lognormal prior is centred on reachable rates."""
    rate = {"mode": "free", "init_mean_sojourn_steps": [2.0, 30.0], "prior": {"type": "lognormal"}}
    with pytest.warns(UserWarning, match="model.duration"):
        _, spec, _ = _build(tmp_path, {"family": "negbin", "r": [2, 3], "params": {"rate": rate}})
    prior = next(p.prior for p in spec.param_specs if p.name == "duration.rate")
    expected = np.mean(np.log(-np.log1p(-np.array([2.0 / 2.5, 3.0 / 30.0]))))
    assert prior.mean_log == pytest.approx(expected)
