"""ST-72: MAP-EM honours every configured prior and monitors the log-posterior.

* a block with a prior its closed form does not honour is updated by ECM on `Q + log p` (`block_plan`);
* the closed forms add the Dirichlet pseudo-counts of the jump rows and of the initial distribution;
* convergence, monotonicity and the restart ranking use `loglik + log p`; `FitResult.objective` is the MAP
  objective, so EM and MAP with the same priors reach the same optimum and report the same objective.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from hsmmkit.config.schema import EstimationSection
from hsmmkit.data.batch import SequenceBatch
from hsmmkit.engine.expanded_hmm import ExpandedHMMEngine
from hsmmkit.estimation.em import EMEstimator, _final_loglik, log_prior_of, run_em
from hsmmkit.estimation.map import fit as map_fit
from hsmmkit.estimation.mstep import block_plan, initial_mstep
from hsmmkit.estimation.objective import make_objective
from hsmmkit.model.params import ParamManager
from hsmmkit.model.params.priors import DirichletPrior, LogNormalPrior, NormalPrior
from hsmmkit.model.spec import ModelSpec
from hsmmkit.statespace.builders import build_expanded
from hsmmkit.utils.errors import ConfigError
from tests.helpers import em_models
from tests.helpers.parity import _worst_rel

_T = 1200


def _with_priors(spec: ModelSpec, priors: dict[str, object]) -> ModelSpec:
    specs = tuple(
        dataclasses.replace(s, mode="prior", prior=priors[s.name]) if s.name in priors else s
        for s in spec.param_specs
    )
    return dataclasses.replace(spec, param_specs=specs)


def _gaussian(tmp_path: Path, sd: float = 0.3) -> tuple[ModelSpec, dict[str, jnp.ndarray]]:
    spec, theta0 = em_models.build(tmp_path, "gaussian")
    priors = {
        "emission.mean": NormalPrior(mean=0.5, sd=sd),
        "emission.scale": LogNormalPrior(mean_log=float(np.log(0.8)), sd=sd),
    }
    return _with_priors(spec, priors), theta0


def test_st72_nonconjugate_prior_routed_to_ecm(tmp_path: Path) -> None:
    """A LogNormal / Normal emission prior sends the emission block to ECM under MAP-EM only."""
    spec, theta0 = _gaussian(tmp_path)
    data = em_models.dataset("gaussian", _T, 4)
    pb = SequenceBatch.of(data).padded()
    assert dict(block_plan(spec, pb, False))["emission"] == "closed-form"
    assert dict(block_plan(spec, pb, True))["emission"] == "ecm"
    start = ParamManager(spec.param_specs).flatten(theta0)
    cfg = EstimationSection(restarts=0, max_iter=400, tol_f=1e-12)
    with_prior = EMEstimator().fit(spec, data, cfg, 0, warm_start=start)
    without = EMEstimator().fit(spec, data, cfg.model_copy(update={"use_priors": False}), 0, warm_start=start)
    assert with_prior.diagnostics["em"]["emission"] == "ecm"
    assert without.diagnostics["em"]["emission"] == "closed-form"
    assert _worst_rel(with_prior.params, without.params, 1e-6) > 1e-3  # the prior is not ignored


def test_st72_em_map_parity_with_priors(tmp_path: Path) -> None:
    """Same priors and start: EM (ECM blocks) and MAP agree, params rel <= 1e-4, objective rel <= 1e-6."""
    spec, theta0 = _gaussian(tmp_path)
    data = em_models.dataset("gaussian", _T, 4)
    start = ParamManager(spec.param_specs).flatten(theta0)
    em = EMEstimator().fit(
        spec, data, EstimationSection(restarts=0, max_iter=30000, tol_f=1e-15), 0, warm_start=start
    )
    mp = map_fit(
        spec, data, EstimationSection(restarts=0, max_iter=4000, tol_f=1e-15, tol_g=1e-9), 0, warm_start=start
    )
    assert _worst_rel(em.params, mp.params, 1e-6) <= 1e-4
    assert abs(em.objective - mp.objective) / abs(mp.objective) <= 1e-6
    assert em.loglik != pytest.approx(-em.objective, rel=1e-9)  # the objective carries the prior


def test_st72_em_objective_is_the_map_objective(tmp_path: Path) -> None:
    """`FitResult.objective` of EM is `-(loglik + log p)`, the MAP objective at the same parameters."""
    spec, theta0 = _gaussian(tmp_path)
    data = em_models.dataset("gaussian", 400, 2)
    manager = ParamManager(spec.param_specs)
    res = EMEstimator().fit(
        spec, data, EstimationSection(restarts=0, max_iter=50), 0, warm_start=manager.flatten(theta0)
    )
    space = build_expanded(spec)
    objective = make_objective(spec, space, ExpandedHMMEngine(), manager, data, use_priors=True)
    assert res.objective == pytest.approx(float(objective.value(res.uparams)), rel=1e-10)


def test_st72_em_log_posterior_monotone(tmp_path: Path) -> None:
    """With strong priors the log-posterior never decreases (debug check), and the fit shrinks the loglik."""
    spec, theta0 = _gaussian(tmp_path, sd=0.02)
    data = em_models.dataset("gaussian", _T, 4)
    space = build_expanded(spec)
    pb = SequenceBatch.of(data).padded()
    cfg = EstimationSection(restarts=0, max_iter=200, tol_f=1e-14)
    _, trace, _, n_iter = run_em(theta0, spec, space, pb, cfg, debug=True)  # raises on a decrease
    assert n_iter > 5
    posts = []
    th = dict(theta0)
    for _ in range(40):  # replay: the log-posterior of every iterate is non-decreasing
        nxt, _, _, _ = run_em(th, spec, space, pb, cfg.model_copy(update={"max_iter": 1}))
        posts.append(_final_loglik(th, spec, space, pb) + log_prior_of(th, spec, space, True))
        th = nxt
    assert np.all(np.diff(posts) >= -(1e-10 + 1e-13 * np.abs(np.asarray(posts[:-1]))))
    free = EMEstimator().fit(
        spec,
        data,
        cfg.model_copy(update={"use_priors": False}),
        0,
        warm_start=ParamManager(spec.param_specs).flatten(theta0),
    )
    assert trace[-1] < free.loglik  # strong shrinkage costs likelihood; EM still converged on log_post


def test_st72_initial_dirichlet_pseudo_counts(tmp_path: Path) -> None:
    """`initial_state: free` with a Dirichlet prior adds `alpha - 1` to the first-step counts under MAP-EM."""
    spec, _ = em_models.build(tmp_path, "gaussian", initial_state="free")
    spec = _with_priors(spec, {"initial.logits": DirichletPrior(alpha=3.0)})
    space = build_expanded(spec)
    theta = dict(ParamManager(spec.param_specs).unflatten(ParamManager(spec.param_specs).init_u()))
    gamma1 = np.zeros((1, space.n_expanded))
    gamma1[0, np.asarray(space.phase1_idx)[0]] = 1.0
    stats = type("S", (), {"gamma1": jnp.asarray(gamma1)})()
    ml = np.asarray(initial_mstep(spec, space, theta, stats, False)["initial.logits"]).ravel()  # type: ignore[arg-type]
    mp = np.asarray(initial_mstep(spec, space, theta, stats, True)["initial.logits"]).ravel()  # type: ignore[arg-type]
    np.testing.assert_allclose(ml, [1.0, 0.0])
    np.testing.assert_allclose(mp, [3.0 / 5.0, 2.0 / 5.0])


def test_st72_non_dirichlet_initial_prior_is_refused(tmp_path: Path) -> None:
    """A prior on the initial distribution that is not a Dirichlet cannot be honoured: `ConfigError`."""
    spec, _ = em_models.build(tmp_path, "gaussian", initial_state="free")
    spec = _with_priors(spec, {"initial.logits": NormalPrior(mean=0.5, sd=1.0)})
    pb = SequenceBatch.of(em_models.dataset("gaussian", 50, 0)).padded()
    with pytest.raises(ConfigError, match="initial"):
        block_plan(spec, pb, True)
    assert dict(block_plan(spec, pb, False))["initial"] == "closed-form"
