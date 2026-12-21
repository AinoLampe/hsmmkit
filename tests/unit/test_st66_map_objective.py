"""ST-66 / ADR-0028: the MAP objective has no change-of-variables term.

* MAP without priors is the MLE (same value and gradient at every `u`);
* the MAP optimum in `theta` does not depend on the bijector (`softplus` or `exp` for positive parameters);
* only the density of `u` (`log_det_jacobian=True`, MCMC) contains `log|det dtheta/du|`.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.optimize import minimize

from hsmmkit.estimation import objective as obj_mod
from hsmmkit.estimation.mcmc import _potential_fn
from hsmmkit.estimation.objective import make_objective
from hsmmkit.model.params import ParamManager
from hsmmkit.model.params import manager as manager_mod
from hsmmkit.model.params.bijectors import PositiveBijector
from tests.helpers.engine_fixtures import DT
from tests.helpers.objective_fixtures import Case, make_case


def _objective(case: Case, use_priors: bool, manager: ParamManager | None = None, log_det: bool = False):  # noqa: ANN202
    return make_objective(
        case.spec,
        case.space,
        case.engine,
        manager or case.manager,
        case.data,
        use_priors,
        log_det_jacobian=log_det,
    )


@pytest.mark.parametrize(("emission", "duration", "order"), [("gbm", "negbin", 1), ("gbm", "gamma", 1)])
def test_st66_map_without_priors_equals_mle(emission: str, duration: str, order: int) -> None:
    """`use_priors=True` with no prior configured gives exactly the MLE objective (value and gradient)."""
    case = make_case(emission, duration, order, priors=False, seed=2)
    assert float(case.manager.log_det_jac(case.u0)) != 0.0  # the old objective would have differed
    v_map, g_map = _objective(case, True).value_and_grad(case.u0)
    v_mle, g_mle = _objective(case, False).value_and_grad(case.u0)
    assert float(v_map) == float(v_mle)
    np.testing.assert_array_equal(np.asarray(g_map), np.asarray(g_mle))


def _map_theta(case: Case, manager: ParamManager) -> dict[str, np.ndarray]:
    """Minimize the MAP objective from `theta(u0)` and return the constrained optimum.

    The un-jitted `_objective` is closed over, because `ParamManager` equality (a static jit key) only looks
    at the specs: the cached `Objective.value` of the `softplus` manager would serve the `exp` one.
    """
    u0 = manager.flatten(case.manager.unflatten(case.u0))

    def fun(u: jnp.ndarray) -> jnp.ndarray:
        return obj_mod._objective(u, case.space, case.data, case.spec, case.engine, manager, True)

    res = minimize(fun, u0, method="BFGS", options={"maxiter": 500, "gtol": 1e-9})
    assert float(jnp.linalg.norm(jax.grad(fun)(res.x))) < 1e-6  # a stationary point, whatever `status` says
    theta = manager.unflatten(res.x)
    return {k: np.asarray(v) for k, v in theta.items()}


def test_st66_map_optimum_invariant_to_bijector(monkeypatch: pytest.MonkeyPatch) -> None:
    """The MAP optimum in `theta` is the same with `softplus` and with `exp` for the positive parameters."""
    case = make_case("gbm", "geometric", 1, priors=True, seed=4, t_len=240)
    rng = np.random.default_rng(11)
    sd = np.repeat(np.tile([0.1, 0.5], 8), 15) * np.sqrt(DT)  # two well-separated regimes, 16 blocks of 15
    y = rng.normal(0.0, sd)[:, None]
    case = dataclasses.replace(case, data=dataclasses.replace(case.data, observations=jnp.asarray(y)))
    soft = _map_theta(case, case.manager)

    original = manager_mod._base_bijector

    def exp_variant(spec):  # noqa: ANN001, ANN202
        bij = original(spec)
        return PositiveBijector(variant="exp") if isinstance(bij, PositiveBijector) else bij

    monkeypatch.setattr(manager_mod, "_base_bijector", exp_variant)
    manager_exp = ParamManager(case.spec.param_specs)
    assert any(
        isinstance(c.bijector, PositiveBijector) and c.bijector.variant == "exp"
        for c in manager_exp._coord_order
    )
    expv = _map_theta(case, manager_exp)
    for name in ("emission.scale", "duration.rate"):
        np.testing.assert_allclose(expv[name], soft[name], rtol=1e-5, err_msg=name)


def test_st66_jump_row_has_no_implicit_dirichlet() -> None:
    """Along a jump-row coordinate the MAP objective moves exactly as the log-likelihood (no hidden term)."""
    case = make_case("gbm", "geometric", 1, priors=False, seed=7, t_len=60, n_states=3)
    objective = _objective(case, True)
    names = case.manager.names()
    k = next(i for i, n in enumerate(names) if n.startswith("transition."))
    u1 = case.u0.at[k].add(2.5)
    d_obj = float(objective.value(u1) - objective.value(case.u0))
    d_ll = float(objective.loglik(u1) - objective.loglik(case.u0))
    assert d_obj == pytest.approx(-d_ll, abs=1e-10)


def test_st66_density_of_u_keeps_the_log_det_term() -> None:
    """MCMC's target is the density of `u`: `-loglik - log p - log|J|`; it needs priors."""
    case = make_case("gbm", "negbin", 1, priors=True, seed=1)
    theta = case.manager.unflatten(case.u0)
    loglik = float(case.engine.loglik(theta, case.spec, case.space, case.data))
    lp = float(case.manager.log_prior(theta)) + float(
        case.spec.transition.log_prior_extra(theta, case.space.layout)  # type: ignore[attr-defined]
    )
    ld = float(case.manager.log_det_jac(case.u0))
    dens = _objective(case, True, log_det=True)
    assert float(dens.value(case.u0)) == pytest.approx(-loglik - lp - ld, abs=1e-10)
    _, g = dens.value_and_grad(case.u0)
    g_ref = (
        jax.grad(lambda u: -case.manager.log_det_jac(u))(case.u0)
        + _objective(case, True).value_and_grad(case.u0)[1]
    )
    np.testing.assert_allclose(np.asarray(g), np.asarray(g_ref), atol=1e-9)
    with pytest.raises(ValueError, match="use_priors"):
        _objective(case, False, log_det=True)
    assert jnp.isfinite(dens.value(case.u0))


def test_st66_mcmc_potential_is_the_negative_log_density_of_u() -> None:
    """The NUTS potential keeps `-log|det dtheta/du|` (it samples `u`), unlike the MAP objective."""
    case = make_case("gbm", "negbin", 1, priors=True, seed=3)
    theta = case.manager.unflatten(case.u0)
    loglik = float(case.engine.loglik(theta, case.spec, case.space, case.data))
    lp = float(case.manager.log_prior(theta)) + float(
        case.spec.transition.log_prior_extra(theta, case.space.layout)  # type: ignore[attr-defined]
    )
    ld = float(case.manager.log_det_jac(case.u0))
    potential = _potential_fn(case.spec, case.space, case.engine, case.manager, case.data)  # type: ignore[arg-type]
    assert ld != 0.0
    assert float(potential(case.u0)) == pytest.approx(-loglik - lp - ld, abs=1e-10)
