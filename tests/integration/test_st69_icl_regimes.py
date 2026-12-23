"""ST-69: the ICL entropy is the entropy of the regime posterior (not of phases or elapsed times)."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from hsmmkit.data.batch import SequenceBatch
from hsmmkit.estimation.results import FitResult
from hsmmkit.inference.decode import decode
from hsmmkit.model.params import ParamManager
from tests.helpers import em_models


def _fit(spec: Any, theta: dict[str, Any], data: Any) -> FitResult:  # noqa: ANN401
    mgr = ParamManager(spec.param_specs)
    return FitResult(
        estimator="map",
        params=theta,
        uparams=mgr.flatten(theta),
        objective=0.0,
        loglik=0.0,
        restarts=pd.DataFrame(),
        converged=True,
        n_iter=0,
        std_errors=None,
        diagnostics={},
        spec=spec,
        prep_stats=data.prep_stats,
        config_resolved={},
    )


def _regime_entropy(smoothed: np.ndarray) -> float:
    p = np.asarray(smoothed)
    return float(-np.sum(np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0)))


@pytest.fixture(scope="module")
def data() -> Any:  # noqa: ANN401
    """A 200-step two-regime Gaussian series on the `steps` clock."""
    return dataclasses.replace(em_models.dataset("gaussian", 200, 3), clock="steps")


def test_st69_icl_expanded_equals_explicit(tmp_path: Path, data: Any) -> None:  # noqa: ANN401
    """Geometric sojourns (mean 5 / 8 steps, `D_max` 400: lost mass < 1e-20): same ICL in both engines."""
    spec_x, theta = em_models.build(tmp_path, "gaussian", "geometric")
    spec_e, _ = em_models.build(tmp_path, "gaussian", "geometric", engine="explicit", d_max=400)
    theta = {**theta, "duration.rate": jnp.array([0.2, 0.125])}
    px = decode(_fit(spec_x, theta, data), data)
    pe = decode(_fit(spec_e, theta, data), data)
    assert abs(px.loglik - pe.loglik) <= 1e-6 * abs(px.loglik)
    assert abs(px.icl - pe.icl) <= 1e-6 * abs(px.icl)
    # before ST-69 the explicit entropy counted the elapsed time: many nats more than the regime entropy
    ent = _regime_entropy(pe.smoothed)
    assert px.icl - px.bic == pytest.approx(2.0 * ent, rel=1e-6)


@pytest.fixture(scope="module")
def separated() -> Any:  # noqa: ANN401
    """Ten 20-step sojourns at -50 / +50 with unit noise: the regime of every step is certain."""
    from tests.helpers.engine_fixtures import make_dataset

    rng = np.random.default_rng(0)
    z = np.repeat(np.tile([0, 1], 5), 20)
    y = np.where(z == 0, -50.0, 50.0) + rng.normal(size=z.size)
    return dataclasses.replace(make_dataset(y[:, None], np.ones(z.size)), clock="steps")


def _separated_theta(theta: dict[str, Any]) -> dict[str, Any]:
    return {
        **theta,
        "emission.mean": jnp.array([[-50.0], [50.0]]),
        "emission.scale": jnp.array([[1.0], [1.0]]),
    }


def test_st69_icl_invariant_to_phase_count(tmp_path: Path, separated: Any) -> None:  # noqa: ANN401
    """Same (certain) regime posterior, `r = 1` (geometric) versus `r = 3` (NB): the same ICL - BIC.

    Before ST-69 the NB entropy term also counted the phase entropy (more than 20 nats here).
    """
    spec_g, theta_g = em_models.build(tmp_path, "gaussian", "geometric")
    spec_nb, theta_nb = em_models.build(tmp_path, "gaussian", "negbin")
    post_g = decode(_fit(spec_g, _separated_theta(theta_g), separated), separated)
    post_nb = decode(_fit(spec_nb, _separated_theta(theta_nb), separated), separated)
    np.testing.assert_allclose(post_g.smoothed, post_nb.smoothed, atol=1e-10)
    assert abs((post_g.icl - post_g.bic) - (post_nb.icl - post_nb.bic)) < 1e-6
    assert post_nb.icl - post_nb.bic < 1e-6  # regime entropy ~ 0: ICL ~ BIC even with NB phases
    assert _regime_entropy(np.asarray(post_nb.augmented.smoothed)) > 10.0  # phases stay uncertain


def test_st69_icl_term_is_twice_the_regime_entropy(tmp_path: Path, data: Any) -> None:  # noqa: ANN401
    """NB `r = 3` on overlapping regimes: the entropy term equals `2 H(regime posterior) <= 2 T log N`."""
    spec_nb, theta_nb = em_models.build(tmp_path, "gaussian", "negbin")
    post = decode(_fit(spec_nb, theta_nb, data), data)
    ent = _regime_entropy(post.smoothed)
    t = data.observations.shape[0]
    assert post.icl - post.bic == pytest.approx(2.0 * ent, rel=1e-9)
    assert 0.0 <= ent <= t * math.log(2)
    phase_ent = _regime_entropy(np.asarray(post.augmented.smoothed))
    assert phase_ent > ent  # the representation entropy that is no longer counted


@pytest.mark.parametrize("engine", ["expanded", "explicit"])
def test_st69_batched_decode_uses_regime_entropy(tmp_path: Path, data: Any, engine: str) -> None:  # noqa: ANN401
    """`B = 2` with unequal lengths (padding): each batched ICL equals the single-sequence ICL."""
    kw: dict[str, Any] = {} if engine == "expanded" else {"engine": "explicit", "d_max": 120}
    spec, theta = em_models.build(tmp_path, "gaussian", "negbin", **kw)
    fit = _fit(spec, theta, data)
    short = dataclasses.replace(em_models.dataset("gaussian", 90, 5), clock="steps")
    batched = decode(fit, SequenceBatch((data, short)))
    for res, ds in zip(batched, (data, short), strict=True):
        single = decode(fit, ds)
        assert res.icl == pytest.approx(single.icl, rel=1e-10)
        assert single.icl - single.bic == pytest.approx(2.0 * _regime_entropy(single.smoothed), rel=1e-9)
