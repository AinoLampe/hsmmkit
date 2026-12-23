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

from hsmmkit.config.schema import EstimationSection, parse_project_config
from hsmmkit.data.batch import SequenceBatch
from hsmmkit.engine.expanded_hmm import ExpandedHMMEngine
from hsmmkit.estimation.em import EMEstimator, _final_loglik, log_prior_of, run_em
from hsmmkit.estimation.gem import GEMEstimator
from hsmmkit.estimation.map import fit as map_fit
from hsmmkit.estimation.mstep import block_plan, initial_mstep
from hsmmkit.estimation.objective import make_objective
from hsmmkit.model.build import BuildInputs, build_model_spec_from
from hsmmkit.model.params import ParamManager
from hsmmkit.model.params.priors import DirichletPrior, LogNormalPrior, NormalPrior
from hsmmkit.model.spec import ModelSpec
from hsmmkit.statespace.builders import build_expanded
from hsmmkit.utils.errors import ConfigError
from tests.helpers import em_models, gem_models
from tests.helpers.core_config import core_raw
from tests.helpers.engine_fixtures import make_dataset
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
    assert abs(em.loglik - mp.loglik) / abs(mp.loglik) <= 1e-6  # Appendix G: loglik rel <= 1e-6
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


def _cyclic_three_states(tmp_path: Path, alpha: float) -> tuple[ModelSpec, object]:
    """3 regimes visited 0 -> 1 -> 2 -> 0 (the jumps 0 -> 2 etc. are never taken), `pi_rows` Dirichlet."""
    raw = core_raw(tmp_path)
    raw["model"]["n_states"] = 3
    raw["model"]["emission"] = {
        "family": "gaussian",
        "scale_by_dt": False,
        "ito_correction": False,
        "params": {
            "mean": {"mode": "free", "init": [-1.0, 0.5, 2.5]},
            "scale": {"mode": "free", "init": [0.5, 0.5, 0.5]},
        },
    }
    raw["model"]["duration"] = {
        "family": "geometric",
        "params": {"rate": {"mode": "free", "init_mean_sojourn_steps": [20.0, 20.0, 20.0]}},
    }
    raw["model"]["transition"] = {
        "mode": "jump",
        "order": 1,
        "covariates": [],
        "prior": {"type": "dirichlet", "alpha": alpha},
    }
    spec = build_model_spec_from(
        parse_project_config(raw), BuildInputs(n_series=1, cov_names={}, clock="steps", nominal_dt=1.0)
    )
    rng = np.random.default_rng(0)
    n, z, state = 1500, np.empty(1500, int), 0
    for t in range(n):
        z[t] = state
        if rng.random() < 1 / 25:
            state = (state + 1) % 3
    y = rng.normal(np.array([-1.0, 0.5, 2.5])[z], 0.5)[:, None]
    return spec, make_dataset(y, np.ones(n))


def test_st72_em_map_parity_with_a_dirichlet_on_three_jump_rows(tmp_path: Path) -> None:
    """3 regimes, Dirichlet(2) on `pi_rows` (closed-form pseudo-counts): EM and MAP agree (Appendix G)."""
    spec, data = _cyclic_three_states(tmp_path, 2.0)
    start = ParamManager(spec.param_specs).init_u()
    em = EMEstimator().fit(
        spec, data, EstimationSection(restarts=0, max_iter=5000, tol_f=1e-15), 0, warm_start=start
    )
    assert em.diagnostics["em"]["transition"] == "closed-form"
    mp = map_fit(
        spec, data, EstimationSection(restarts=0, max_iter=4000, tol_f=1e-15, tol_g=1e-9), 0, warm_start=start
    )
    assert _worst_rel(em.params, mp.params, 1e-6) <= 1e-4
    assert abs(em.objective - mp.objective) / abs(mp.objective) <= 1e-6
    assert abs(em.loglik - mp.loglik) / abs(mp.loglik) <= 1e-6
    # the never-taken jumps keep the prior's pseudo-count: (0 + 1) / (n + 2), not 0
    assert float(np.min(np.asarray(em.params["transition.pi_rows"]))) > 1e-3


def test_st72_dirichlet_alpha_below_one_is_refused(tmp_path: Path) -> None:
    """A Dirichlet `alpha < 1` has no MAP: MAP-EM refuses it (`ConfigError`), ML-EM is unaffected."""
    spec, data = _cyclic_three_states(tmp_path, 0.5)
    pb = SequenceBatch.of(data).padded()
    with pytest.raises(ConfigError, match="alpha >= 1") as err:
        block_plan(spec, pb, True)
    assert err.value.path.startswith("model.transition")
    assert dict(block_plan(spec, pb, False))["transition"] == "closed-form"


def test_st72_flat_dirichlet_with_a_zero_entry_is_finite(tmp_path: Path) -> None:
    """Dirichlet(1) on a row with an exact zero: log-density = the constant, zero gradient (no NaN)."""
    import jax

    prior = DirichletPrior(alpha=1.0)
    row = jnp.asarray([0.0, 0.25, 0.75])
    assert float(prior.log_prob(row)) == pytest.approx(float(np.log(2.0)))  # log Gamma(3) - 3 log Gamma(1)
    np.testing.assert_array_equal(np.asarray(jax.grad(prior.log_prob)(row)), 0.0)
    spec, data = _cyclic_three_states(tmp_path, 1.0)
    start = ParamManager(spec.param_specs).init_u()
    res = EMEstimator().fit(spec, data, EstimationSection(restarts=0, max_iter=300), 0, warm_start=start)
    assert np.isfinite(res.objective)  # the never-taken jumps reach 0 exactly (no pseudo-count at alpha = 1)


def test_st72_em_duration_prior_routed_to_ecm(tmp_path: Path) -> None:
    """A LogNormal prior on the geometric rate sends the duration block to ECM; the prior moves the fit."""
    spec, theta0 = em_models.build(tmp_path, "gaussian")
    spec = _with_priors(spec, {"duration.rate": LogNormalPrior(mean_log=float(np.log(0.02)), sd=0.05)})
    data = em_models.dataset("gaussian", _T, 4)
    pb = SequenceBatch.of(data).padded()
    assert dict(block_plan(spec, pb, False))["duration"] == "closed-form"
    assert dict(block_plan(spec, pb, True))["duration"] == "ecm"
    start = ParamManager(spec.param_specs).flatten(theta0)
    cfg = EstimationSection(restarts=0, max_iter=3000, tol_f=1e-15)
    em = EMEstimator().fit(spec, data, cfg, 0, warm_start=start)
    mp = map_fit(spec, data, cfg.model_copy(update={"tol_g": 1e-9}), 0, warm_start=start)
    assert em.diagnostics["em"]["duration"] == "ecm"
    assert abs(em.objective - mp.objective) / abs(mp.objective) <= 1e-6
    assert _worst_rel(em.params, mp.params, 1e-6) <= 1e-4


def _gem_with_priors(tmp_path: Path, priors: dict[str, object], duration: str) -> ModelSpec:
    spec = gem_models.build(
        tmp_path,
        2,
        80 if duration == "geometric" else 40,
        duration=duration,
        means=[0.3, 1.0],
        scales=[0.7, 1.0],
        mean_sojourn=15.0 if duration == "geometric" else 10.0,
        initial_state="uniform",
    )
    return _with_priors(spec, priors)


def test_st72_gem_map_parity_with_priors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """GEM with emission priors and a prior on the geometric rate (Newton) reaches the MAP optimum.

    `HSMMKIT_DEBUG=1` checks that the log-posterior never decreases.
    """
    monkeypatch.setenv("HSMMKIT_DEBUG", "1")
    priors = {
        "emission.mean": NormalPrior(mean=0.5, sd=0.3),
        "emission.scale": LogNormalPrior(mean_log=float(np.log(0.8)), sd=0.3),
        "duration.rate": LogNormalPrior(mean_log=float(np.log(0.05)), sd=0.3),
    }
    spec = _gem_with_priors(tmp_path, priors, "geometric")
    data = em_models.dataset("gaussian", _T, 4)
    start = ParamManager(spec.param_specs).init_u()
    gem = GEMEstimator().fit(
        spec, data, EstimationSection(restarts=0, max_iter=5000, tol_f=1e-15), 0, warm_start=start
    )
    assert gem.diagnostics["gem"]["duration"] == "newton"
    mp = map_fit(
        spec, data, EstimationSection(restarts=0, max_iter=4000, tol_f=1e-15, tol_g=1e-9), 0, warm_start=start
    )
    assert abs(gem.objective - mp.objective) / abs(mp.objective) <= 1e-6
    assert abs(gem.loglik - mp.loglik) / abs(mp.loglik) <= 1e-6
    assert _worst_rel(gem.params, mp.params, 1e-6) <= 1e-4


def test_st72_gem_refuses_a_prior_its_closed_forms_would_drop(tmp_path: Path) -> None:
    """A Normal prior on nonparametric duration logits: `ConfigError` under MAP-GEM (was silently dropped)."""
    spec = _gem_with_priors(tmp_path, {"duration.logits": NormalPrior(mean=0.0, sd=0.05)}, "nonparametric")
    data = em_models.dataset("gaussian", 200, 4)
    start = ParamManager(spec.param_specs).init_u()
    cfg = EstimationSection(restarts=0, max_iter=20)
    with pytest.raises(ConfigError, match="nonparametric") as err:
        GEMEstimator().fit(spec, data, cfg, 0, warm_start=start)
    assert err.value.path == "model.duration.prior"
    GEMEstimator().fit(spec, data, cfg.model_copy(update={"use_priors": False}), 0, warm_start=start)
