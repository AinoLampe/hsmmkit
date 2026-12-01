"""E14-T06 (`-m slow`, nightly): extended recovery scenarios R7-R11, five seeds each, >= 4 pass per category."""

from __future__ import annotations

import pytest

from hsmmkit.estimation.recovery_ext import EXT_SCENARIOS, run_ext_suite

pytestmark = pytest.mark.slow

CASES = [(name, est) for name, sc in EXT_SCENARIOS.items() for est in sc.estimators]


@pytest.mark.parametrize(("scenario", "estimator"), CASES, ids=[f"{s}-{e}" for s, e in CASES])
def test_e14_t06_extended_recovery(scenario: str, estimator: str) -> None:
    """AC1: every gating tolerance category of the scenario holds in at least 4 of 5 seeds."""
    suite = run_ext_suite(scenario, estimator)
    assert all(r.finite for r in suite.reports), suite.summary()
    assert suite.passed, suite.summary()
