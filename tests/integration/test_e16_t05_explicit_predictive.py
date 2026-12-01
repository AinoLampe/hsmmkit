"""E16-T05: the one-step predictive regime distribution of the explicit engine (PIT, pseudo-residuals)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from hsmmkit.engine.expanded_hmm import ExpandedHMMEngine
from hsmmkit.engine.explicit_duration import ExplicitDurationEngine
from hsmmkit.evaluation.metrics.predictive import predictive_regime_probs
from hsmmkit.statespace.builders import build_expanded, build_explicit
from hsmmkit.utils.errors import ConfigError
from tests.helpers import em_models


def test_e16_t05_explicit_predictive_equals_the_expanded_one_for_geometric_sojourns(tmp_path: Path) -> None:
    """A geometric sojourn is the same law in both engines: the predictive regime probabilities agree."""
    spec_x, theta = em_models.build(tmp_path, "gaussian", "geometric")
    spec_e, _ = em_models.build(tmp_path, "gaussian", "geometric", engine="explicit", d_max=500)
    data = dataclasses.replace(em_models.dataset("gaussian", 80, 2), clock="steps")
    post_x = ExpandedHMMEngine().forward_backward(theta, spec_x, build_expanded(spec_x), data)
    post_e = ExplicitDurationEngine().forward_backward(theta, spec_e, build_explicit(spec_e), data)
    px = np.asarray(predictive_regime_probs(post_x, theta, spec_x, build_expanded(spec_x), data))
    pe = np.asarray(predictive_regime_probs(post_e, theta, spec_e, build_explicit(spec_e), data))
    assert pe.shape == px.shape == (80, 2)
    np.testing.assert_allclose(pe.sum(axis=1), 1.0, atol=1e-10)
    np.testing.assert_allclose(pe, px, atol=1e-6)


def test_e16_t05_explicit_predictive_refuses_a_chunked_posterior(tmp_path: Path) -> None:
    """A chunked posterior is collapsed over elapsed time: a `ConfigError` names `chunk_size`."""
    spec_e, theta = em_models.build(tmp_path, "gaussian", "geometric", engine="explicit", d_max=50)
    data = dataclasses.replace(em_models.dataset("gaussian", 40, 3), clock="steps")
    post = ExplicitDurationEngine(chunk_size=20).forward_backward(theta, spec_e, build_explicit(spec_e), data)
    with pytest.raises(ConfigError, match="chunk"):
        predictive_regime_probs(post, theta, spec_e, build_explicit(spec_e), data)


def test_e16_t05_explicit_predictive_refuses_a_left_censored_model(tmp_path: Path) -> None:
    """The first segment's residual-life law is not modelled here: a `ConfigError` names `left_censored`."""
    spec_e, theta = em_models.build(
        tmp_path, "gaussian", "geometric", engine="explicit", d_max=50, left_censored=True
    )
    data = dataclasses.replace(em_models.dataset("gaussian", 40, 3), clock="steps")
    post = ExplicitDurationEngine().forward_backward(theta, spec_e, build_explicit(spec_e), data)
    with pytest.raises(ConfigError, match="left-censored"):
        predictive_regime_probs(post, theta, spec_e, build_explicit(spec_e), data)
