"""ST-79: `initial_state: free` estimates a normalized initial law and round-trips it."""

from __future__ import annotations

import json
import warnings
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from hsmmkit.data.batch import SequenceBatch
from hsmmkit.engine.expanded_hmm import ExpandedHMMEngine
from hsmmkit.engine.explicit_duration import ExplicitDurationEngine
from hsmmkit.estimation.map import fit
from hsmmkit.model.params.manager import ParamManager
from hsmmkit.persistence.store import ModelStore
from hsmmkit.plugins import REGISTRY
from hsmmkit.statespace.builders import build_expanded, build_explicit, initial_log_rho
from hsmmkit.utils.errors import NumericalError
from tests.helpers import em_models, gem_models

LAW = np.array([0.8, 0.2])


def _build(tmp_path: Path, initial: str, engine: str = "expanded", **model: Any) -> tuple[Any, Any, Any]:  # noqa: ANN401
    duration = "negbin" if engine == "expanded" else "geometric"
    extra = {} if engine == "expanded" else {"engine": "explicit", "d_max": 100}
    return em_models.build_with_cfg(tmp_path, "gaussian", duration, initial_state=initial, **extra, **model)


def _many_short(n_seq: int = 400, t_len: int = 6, seed: int = 0) -> SequenceBatch:
    """Short sequences of two well separated regimes; the first regime has the law `LAW`."""
    rng = np.random.default_rng(seed)
    parts = []
    for _ in range(n_seq):
        z = int(rng.random() >= LAW[0])
        y = np.empty((t_len, 1))
        for t in range(t_len):
            y[t, 0] = rng.normal((-3.0, 3.0)[z], 0.5)
            if rng.random() < 0.05:
                z = 1 - z
        parts.append(gem_models.dataset(y))
    return SequenceBatch(tuple(parts))


def _estimation(cfg: Any, method: str) -> Any:  # noqa: ANN401
    return cfg.estimation.model_copy(
        update={"method": method, "restarts": 3, "max_iter": 80, "init": ["lattice_jitter"]}
    )


@pytest.mark.parametrize("engine", ["expanded", "explicit"])
def test_st79_initial_free_has_n1_minus_1_free_params(tmp_path: Path, engine: str) -> None:
    """One simplex row: `n1 - 1` more free coordinates than `uniform`."""
    _, free, _ = _build(tmp_path, "free", engine)
    _, uniform, _ = _build(tmp_path, "uniform", engine)
    space = build_expanded(free) if engine == "expanded" else build_explicit(free)
    n1 = int(space.phase1_idx.shape[0])
    managers = [ParamManager(s.param_specs) for s in (free, uniform)]
    assert managers[0].n_free - managers[1].n_free == n1 - 1
    assert [n for n in managers[0].names() if n.startswith("initial.")] == ["initial.logits[0]"]


@pytest.mark.parametrize("engine", ["expanded", "explicit"])
def test_st79_initial_free_law_is_normalized(tmp_path: Path, engine: str) -> None:
    """At the starting value and after a MAP fit."""
    cfg, spec, theta = _build(tmp_path, "free", engine)
    space = build_expanded(spec) if engine == "expanded" else build_explicit(spec)
    data = em_models.dataset("gaussian", 120, seed=1)
    res = fit(spec, data, _estimation(cfg, "map"), seed=1)
    for params in (theta, res.params):
        assert float(np.sum(np.asarray(params["initial.logits"]))) == pytest.approx(1.0, abs=1e-10)
        if engine == "expanded":
            rho = np.exp(np.asarray(initial_log_rho(spec, space, params)))
            assert rho.sum() == pytest.approx(1.0, abs=1e-10)


@pytest.mark.parametrize("engine", ["expanded", "explicit"])
def test_st79_unnormalized_initial_law_is_rejected(tmp_path: Path, engine: str) -> None:
    """The former `[1, ..., 1]` no longer passes silently."""
    _, spec, theta = _build(tmp_path, "free", engine)
    bad = {**theta, "initial.logits": jnp.ones((2,))}
    data = em_models.dataset("gaussian", 40, seed=1)
    space = build_expanded(spec) if engine == "expanded" else build_explicit(spec)
    call = (
        partial(initial_log_rho, spec, space, bad)
        if engine == "expanded"
        else partial(ExplicitDurationEngine().loglik, bad, spec, space, data)
    )
    with pytest.raises(NumericalError, match="initial law"):
        call()


@pytest.mark.parametrize("engine", ["expanded", "explicit"])
def test_st79_initial_free_uniform_start_matches_uniform_loglik(tmp_path: Path, engine: str) -> None:
    """At the uniform starting value the models are the same."""
    _, free, theta_free = _build(tmp_path, "free", engine)
    _, uniform, theta_uni = _build(tmp_path, "uniform", engine)
    data = em_models.dataset("gaussian", 120, seed=2)
    impl = ExpandedHMMEngine() if engine == "expanded" else ExplicitDurationEngine()
    build = build_expanded if engine == "expanded" else build_explicit
    a = float(impl.loglik(theta_free, free, build(free), data))
    b = float(impl.loglik(theta_uni, uniform, build(uniform), data))
    assert a == pytest.approx(b, rel=1e-12)


@pytest.mark.parametrize("method", ["map", "em", "vb"])
def test_st79_initial_free_recovers_initial_law(tmp_path: Path, method: str) -> None:
    """Many short sequences with a known non-uniform initial law: recovered within 3 SE."""
    cfg, spec, _ = em_models.build_with_cfg(tmp_path, "gaussian", initial_state="free")
    batch = _many_short()
    estimation = _estimation(cfg, method)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        if method == "map":
            res = fit(spec, batch, estimation, seed=3)
        else:
            res = REGISTRY.get("estimator", method).fit(spec, batch, estimation, seed=3)
    law = np.asarray(res.params["initial.logits"])
    order = np.argsort(np.asarray(res.params["emission.mean"]).reshape(-1))
    se = np.sqrt(LAW * (1.0 - LAW) / 400)
    assert np.all(np.abs(law[order] - LAW) <= 3 * se), law
    assert law.sum() == pytest.approx(1.0, abs=1e-10)
    if method == "vb":
        assert np.all(np.asarray(res.std_errors["initial.logits"]) > 0)
        trace = res.diagnostics["vb"]["elbo_trace"]
        assert np.all(np.diff(trace) >= -1e-8)


def test_st79_initial_free_em_uses_every_group_for_a_shared_law(tmp_path: Path) -> None:
    """A shared law over data with several groups counts the first step of every sequence."""
    cfg, spec, _ = em_models.build_with_cfg(tmp_path, "gaussian", initial_state="free")
    batch = _many_short()
    grouped = SequenceBatch(
        tuple(replace(s, group="a" if i % 2 else "b") for i, s in enumerate(batch.sequences))
    )
    estimator = REGISTRY.get("estimator", "em")
    a = estimator.fit(spec, batch, _estimation(cfg, "em"), seed=3)
    b = estimator.fit(spec, grouped, _estimation(cfg, "em"), seed=3)
    np.testing.assert_allclose(
        np.asarray(a.params["initial.logits"]), np.asarray(b.params["initial.logits"]), rtol=1e-8
    )


def test_st79_initial_free_exact_zero_has_finite_coordinates(tmp_path: Path) -> None:
    """An estimate on the boundary of the simplex stays representable."""
    _, spec, theta = em_models.build_with_cfg(tmp_path, "gaussian", initial_state="free")
    manager = ParamManager(spec.param_specs)
    for law in ([1.0, 0.0], [0.0, 1.0]):
        u = manager.flatten({**theta, "initial.logits": jnp.asarray(law)})
        assert np.all(np.isfinite(np.asarray(u)))
        np.testing.assert_allclose(np.asarray(manager.unflatten(u)["initial.logits"]), law, atol=1e-12)


def test_st79_initial_free_em_value_roundtrips(tmp_path: Path) -> None:
    """The EM law survives `uparams -> unflatten` and a bundle save/load bitwise."""
    cfg, spec, _ = em_models.build_with_cfg(tmp_path, "gaussian", initial_state="free")
    data = em_models.dataset("gaussian", 200, seed=4)
    res = REGISTRY.get("estimator", "em").fit(spec, data, _estimation(cfg, "em"), seed=4)
    law = np.asarray(res.params["initial.logits"])
    back = ParamManager(spec.param_specs).unflatten(res.uparams)["initial.logits"]
    np.testing.assert_allclose(np.asarray(back), law, rtol=0, atol=1e-12)
    path = ModelStore.save(res, tmp_path / "m.hsmm", cfg, data)
    loaded = ModelStore.load(path)
    assert np.array_equal(np.asarray(loaded.params["initial.logits"]), law)
    assert np.array_equal(np.asarray(loaded.uparams), np.asarray(res.uparams))


def test_st79_old_bundle_loads_with_the_uniform_law(tmp_path: Path) -> None:
    """A bundle of before the fix (`[1, 1]`, no coordinates) loads as uniform, with a warning."""
    cfg, spec, _ = em_models.build_with_cfg(tmp_path, "gaussian", initial_state="free")
    data = em_models.dataset("gaussian", 100, seed=5)
    res = fit(spec, data, _estimation(cfg, "map"), seed=5)
    path = ModelStore.save(res, tmp_path / "old.hsmm", cfg, data)
    arrays = load_file(str(path / "params.safetensors"))
    arrays["initial.logits"] = np.ones(2)
    arrays["__u__"] = arrays["__u__"][:-1]
    save_file(arrays, str(path / "params.safetensors"))
    spec_json = json.loads((path / "spec.json").read_text())
    spec_json["n_free"] -= 1
    (path / "spec.json").write_text(json.dumps(spec_json))
    with pytest.warns(UserWarning, match="uniform law"):
        loaded = ModelStore.load(path)
    np.testing.assert_array_equal(np.asarray(loaded.params["initial.logits"]), [0.5, 0.5])
    assert loaded.uparams.shape == res.uparams.shape
    assert float(loaded.uparams[-1]) == 0.0


@pytest.mark.parametrize("method", ["forward", "forward_backward", "viterbi"])
def test_st79_jitted_expanded_engine_rejects_an_unnormalized_law(tmp_path: Path, method: str) -> None:
    """The guard fires at the public engine methods, not only in eager helpers."""
    _, spec, theta = _build(tmp_path, "free")
    bad = {**theta, "initial.logits": jnp.ones((2,))}
    data = em_models.dataset("gaussian", 40, seed=1)
    with pytest.raises(NumericalError, match="sums to"):
        getattr(ExpandedHMMEngine(), method)(bad, spec, build_expanded(spec), data)


@pytest.mark.parametrize("engine", ["expanded", "explicit"])
def test_st79_underflowing_initial_law_has_finite_gradient(tmp_path: Path, engine: str) -> None:
    """A softmax entry that underflows to 0 must not give a NaN gradient."""
    _, spec, theta = _build(tmp_path, "free", engine)
    space = build_expanded(spec) if engine == "expanded" else build_explicit(spec)
    impl = ExpandedHMMEngine() if engine == "expanded" else ExplicitDurationEngine()
    data = em_models.dataset("gaussian", 40, seed=1)

    def loglik(u: Any) -> Any:  # noqa: ANN401
        return impl.loglik({**theta, "initial.logits": jax.nn.softmax(u)}, spec, space, data)

    grad = jax.grad(loglik)(jnp.array([0.0, -800.0]))
    assert np.all(np.isfinite(np.asarray(grad)))
