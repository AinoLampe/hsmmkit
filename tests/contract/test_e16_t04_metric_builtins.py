"""E16-T04 AC5: every built-in metric passes the metric contract suite."""

from __future__ import annotations

import dataclasses
import tempfile
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from hsmmkit.config.schema import EstimationSection, ForecastSection
from hsmmkit.engine.expanded_hmm import ExpandedHMMEngine
from hsmmkit.estimation import fit as run_fit
from hsmmkit.evaluation.metrics.registry import _load_builtin
from hsmmkit.inference.decode import decode
from hsmmkit.inference.forecast import MonteCarloForecaster
from hsmmkit.plugins import REGISTRY
from hsmmkit.statespace.builders import build_expanded
from hsmmkit.testing import metric_contract
from hsmmkit.testing.metric_contract import (  # noqa: F401
    MetricCase,
    pytest_generate_tests,
    test_metric_contract,
)
from tests.helpers import em_models


@cache
def _context() -> dict[str, Any]:
    """Posterior, labels, forecast, fit and realized values of a small 2-regime Gaussian model."""
    with tempfile.TemporaryDirectory() as tmp:
        spec, _ = em_models.build(Path(tmp), "gaussian", "geometric")
    data = dataclasses.replace(em_models.dataset("gaussian", 200, 1), clock="steps")
    est = EstimationSection.model_validate(
        {"method": "map", "restarts": 1, "init": ["rolling_kmeans"], "max_iter": 60}
    )
    fit = run_fit(spec, data, est, 0)
    post = decode(fit, data)
    mc = MonteCarloForecaster(
        spec,
        build_expanded(spec),
        ExpandedHMMEngine(),
        None,
        ForecastSection(horizon=1, n_sim=100, quantiles=[0.05, 0.5, 0.95]),
        {},  # type: ignore[arg-type]
    )
    fc = mc.forecast(fit, data, 1, 100, 5)
    labels = em_models.regimes(200, 1)
    return {
        "posterior": post,
        "labels": labels,
        "forecast": fc,
        "fit": fit,
        "realized": np.array([[0.1]]),
        "horizon": 1,
        "dt_next": 1.0,
    }


_load_builtin()
for _entry in REGISTRY.entries("metric"):
    metric_contract.register_case(MetricCase(name=_entry.name, metric=_entry.obj, ctx_factory=_context))
