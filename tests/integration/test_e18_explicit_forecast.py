"""Forecasting from the explicit-duration engine (`forecast_paths_explicit`): shapes, determinism, agreement.

Restores coverage of `inference/forecast.py` that the finance-coupled forecast scenarios used to provide
(spec/STATUS.md, coverage gate): the explicit origin `(regime, elapsed)`, sojourn draws and aggregation.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from hsmmkit.config.schema import EstimationSection, ForecastSection
from hsmmkit.engine.expanded_hmm import ExpandedHMMEngine
from hsmmkit.engine.explicit_duration import ExplicitDurationEngine
from hsmmkit.estimation import fit as run_fit
from hsmmkit.inference.forecast import MonteCarloForecaster
from hsmmkit.statespace.builders import build_expanded, build_explicit
from hsmmkit.utils.errors import ConfigError
from tests.helpers import em_models

_EST = EstimationSection.model_validate(
    {"method": "map", "restarts": 1, "init": ["rolling_kmeans"], "max_iter": 60}
)
_FC = ForecastSection(horizon=5, n_sim=2000, quantiles=[0.1, 0.5, 0.9])


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    """A geometric model fitted on the explicit engine, and the expanded twin with the same parameters."""
    tmp = tmp_path_factory.mktemp("explicit_fc")
    spec_e, _ = em_models.build(tmp, "gaussian", "geometric", engine="explicit", d_max=200)
    spec_x, _ = em_models.build(tmp, "gaussian", "geometric")
    data = dataclasses.replace(em_models.dataset("gaussian", 300, 4), clock="steps")
    fit_e = run_fit(spec_e, data, _EST, 0)
    fit_x = dataclasses.replace(fit_e, spec=spec_x)  # same parameters, expanded engine
    return {"spec_e": spec_e, "spec_x": spec_x, "data": data, "fit_e": fit_e, "fit_x": fit_x}


def _forecaster(spec: object, explicit: bool) -> MonteCarloForecaster:
    space = build_explicit(spec) if explicit else build_expanded(spec)  # type: ignore[arg-type]
    engine = ExplicitDurationEngine() if explicit else ExpandedHMMEngine()
    return MonteCarloForecaster(spec, space, engine, None, _FC, {})  # type: ignore[arg-type]


def test_e18_explicit_forecast_has_the_documented_shapes_and_is_deterministic(
    world: dict[str, object],
) -> None:
    """Sample and quantile shapes, ordered quantiles, regime probabilities sum to one, seeded bitwise."""
    mc = _forecaster(world["spec_e"], explicit=True)
    a = mc.forecast(world["fit_e"], world["data"], 5, 2000, 3)  # type: ignore[arg-type]
    b = mc.forecast(world["fit_e"], world["data"], 5, 2000, 3)  # type: ignore[arg-type]
    assert np.asarray(a.samples).shape == (2000, 5, 1)
    assert np.asarray(a.cum_quantiles).shape == (5, 3, 1)
    q = np.asarray(a.cum_quantiles)[:, :, 0]
    assert np.all(np.diff(q, axis=1) >= 0.0), "quantiles are ordered"
    np.testing.assert_allclose(np.asarray(a.regime_probs).sum(axis=1), 1.0, atol=1e-9)
    np.testing.assert_array_equal(np.asarray(a.samples), np.asarray(b.samples))
    c = mc.forecast(world["fit_e"], world["data"], 5, 2000, 4)  # type: ignore[arg-type]
    assert not np.array_equal(np.asarray(a.samples), np.asarray(c.samples)), "another seed, other paths"
    assert np.all(np.isfinite(np.asarray(a.mean)))


def test_e18_explicit_forecast_agrees_with_the_expanded_engine_for_geometric_sojourns(
    world: dict[str, object],
) -> None:
    """Geometric sojourns are one law in both engines: regime probabilities and means agree within 5 SE."""
    n_sim = 4000
    ex = _forecaster(world["spec_e"], explicit=True).forecast(world["fit_e"], world["data"], 5, n_sim, 7)  # type: ignore[arg-type]
    xp = _forecaster(world["spec_x"], explicit=False).forecast(world["fit_x"], world["data"], 5, n_sim, 8)  # type: ignore[arg-type]
    pe, px = np.asarray(ex.regime_probs), np.asarray(xp.regime_probs)
    se = np.sqrt(0.25 / n_sim) * np.sqrt(2.0)  # the largest SE of a difference of two frequencies
    assert np.max(np.abs(pe - px)) < 5 * se, (pe, px)
    se_mean = np.sqrt((np.var(np.asarray(ex.samples)) + np.var(np.asarray(xp.samples))) / n_sim)
    assert np.max(np.abs(np.asarray(ex.mean) - np.asarray(xp.mean))) < 5 * np.sqrt(5) * se_mean


def test_e18_explicit_forecast_refuses_a_chunked_posterior(world: dict[str, object]) -> None:
    """A chunked explicit posterior is collapsed over elapsed time: no origin law (`ConfigError`)."""
    spec = world["spec_e"]
    mc = MonteCarloForecaster(
        spec, build_explicit(spec), ExplicitDurationEngine(chunk_size=50), None, _FC, {}
    )  # type: ignore[arg-type]
    posterior = ExplicitDurationEngine(chunk_size=50).forward_backward(
        world["fit_e"].params,  # type: ignore[attr-defined]
        spec,  # type: ignore[arg-type]
        build_explicit(spec),  # type: ignore[arg-type]
        world["data"],  # type: ignore[arg-type]
    )
    with pytest.raises(ConfigError, match="chunked"):
        mc.forecast(world["fit_e"], world["data"], 3, 100, 1, posterior=posterior)  # type: ignore[arg-type,call-arg]


def test_e18_explicit_forecast_needs_the_explicit_space(world: dict[str, object]) -> None:
    """`forecast_paths_explicit` on an expanded spec is a `ConfigError` naming the engine."""
    import jax
    import jax.numpy as jnp

    from hsmmkit.inference.forecast import forecast_paths_explicit

    spec_x = world["spec_x"]
    space = build_expanded(spec_x)  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="explicit"):
        forecast_paths_explicit(
            jax.random.key(0),
            world["fit_x"].params,  # type: ignore[attr-defined]
            spec_x,  # type: ignore[arg-type]
            space,
            jnp.zeros(space.n_expanded),
            jnp.ones(3),
            10,
            1.0,
        )
