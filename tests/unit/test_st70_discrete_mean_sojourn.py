"""ST-70: the mean sojourn of the continuous explicit families is the mean of the discretized sojourn."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hsmmkit.model.duration.gamma import GammaDuration
from hsmmkit.model.duration.geometric import GeometricDuration
from hsmmkit.model.duration.lognormal import LogNormalDuration
from hsmmkit.model.duration.negbin import NegBinDuration
from hsmmkit.model.duration.nonparametric import NonparametricDuration
from hsmmkit.model.duration.poisson import PoissonDuration
from hsmmkit.model.duration.weibull import WeibullDuration

CONTINUOUS = {"gamma": GammaDuration, "weibull": WeibullDuration, "lognormal": LogNormalDuration}
ALL = {
    **CONTINUOUS,
    "geometric": GeometricDuration,
    "negbin": lambda: NegBinDuration(r=(2, 3, 2, 3)),
    "poisson": PoissonDuration,
    "nonparametric": lambda: NonparametricDuration(d_max=3000),
}
D_MAX = 3000


def _pmf_mean(fam, theta, dt: float) -> np.ndarray:  # noqa: ANN001
    lp = np.asarray(fam.log_pmf(theta, D_MAX, dt, None))
    return (np.exp(lp) * np.arange(1, D_MAX + 1)).sum(axis=-1)


@pytest.mark.parametrize("name", sorted(ALL))
@pytest.mark.parametrize("dt", [1.0, 1.0 / 52.0])
def test_st70_mean_sojourn_matches_pmf_mean(name: str, dt: float) -> None:
    """Every family: `mean_sojourn / dt` equals `sum_d d p(d)` of the pmf the engine uses (<= 1e-8 rel)."""
    fam = ALL[name]()
    theta = fam.init_from_mean_sojourn(jnp.array([2.0, 3.0, 10.0, 50.0]), dt)
    analytic = np.asarray(fam.mean_sojourn(theta, dt)) / dt
    np.testing.assert_allclose(analytic, _pmf_mean(fam, theta, dt), rtol=1e-8)


@pytest.mark.parametrize("name", sorted(CONTINUOUS))
@pytest.mark.parametrize("dt", [1.0, 1.0 / 252.0])
def test_st70_init_from_mean_sojourn_roundtrip(name: str, dt: float) -> None:
    """`mean_sojourn(init_from_mean_sojourn(m)) == m` (1e-6 rel) for 2, 3, 10, 50 and 5000 steps.

    A consistency check of the inversion (it also held before ST-70, when both sides were continuous); the
    match with the engine's pmf is `test_st70_mean_sojourn_matches_pmf_mean`.
    """
    fam = CONTINUOUS[name]()
    m = jnp.array([2.0, 3.0, 10.0, 50.0, 5000.0])
    theta = fam.init_from_mean_sojourn(m, dt)
    np.testing.assert_allclose(np.asarray(fam.mean_sojourn(theta, dt)) / dt, np.asarray(m), rtol=1e-6)


@pytest.mark.parametrize("name", sorted(CONTINUOUS))
def test_st70_discretized_mean_is_half_a_step_above_the_continuous_mean(name: str) -> None:
    """For smooth laws with mean >> 1 step, `E[d] - E[x]/dt ~ 1/2` (the bias the old code had)."""
    fam = CONTINUOUS[name]()
    theta = fam.init_from_mean_sojourn(jnp.array([40.0, 200.0]), 1.0)
    shape_like = dict(theta)
    if name == "gamma":
        cont_mean = shape_like["duration.shape"] * shape_like["duration.scale"]
    elif name == "weibull":
        cont_mean = shape_like["duration.scale"] * jnp.exp(
            jax.scipy.special.gammaln(1.0 + 1.0 / shape_like["duration.shape"])
        )
    else:
        cont_mean = jnp.exp(shape_like["duration.mu_log"] + 0.5 * shape_like["duration.sd_log"] ** 2)
    np.testing.assert_allclose(np.asarray(fam.mean_sojourn(theta, 1.0) - cont_mean), 0.5, atol=2e-3)


def test_st70_mean_sojourn_beyond_the_summed_terms() -> None:
    """Means far beyond the 2048 summed terms use the closed-form remainder (pmf with D_max 150000)."""
    fam = GammaDuration()
    theta = fam.init_from_mean_sojourn(jnp.array([4000.0, 9000.0]), 1.0)
    lp = np.asarray(fam.log_pmf(theta, 150_000, 1.0, None))
    pmf_mean = (np.exp(lp) * np.arange(1, 150_001)).sum(axis=-1)
    np.testing.assert_allclose(np.asarray(fam.mean_sojourn(theta, 1.0)), pmf_mean, rtol=1e-8)


def test_st70_small_means_are_raised_to_one_step() -> None:
    """A requested mean below one step (impossible for `d >= 1`) gives the smallest supported mean, finite."""
    fam = GammaDuration()
    theta = fam.init_from_mean_sojourn(jnp.array([0.5, 1.0]), 1.0)
    got = np.asarray(fam.mean_sojourn(theta, 1.0))
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, 1.05, rtol=1e-6)


@pytest.mark.parametrize("name", sorted(CONTINUOUS))
@pytest.mark.parametrize("dt", [1.0, 1.0 / 252.0])
def test_st70_mean_sojourn_gradient_is_finite(name: str, dt: float) -> None:
    """`jax.grad` of `mean_sojourn` is finite, eagerly and under `jit` (the lognormal `log 0` at `k = 0`)."""
    fam = CONTINUOUS[name]()
    theta = fam.init_from_mean_sojourn(jnp.array([3.0, 40.0]), dt)

    def total(th: dict[str, jax.Array]) -> jax.Array:
        return jnp.sum(fam.mean_sojourn(th, dt))

    for grad in (jax.grad(total)(theta), jax.jit(jax.grad(total))(theta)):
        for key, g in grad.items():
            assert np.all(np.isfinite(np.asarray(g))), key
            assert np.any(np.asarray(g) != 0.0), key
