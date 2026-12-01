"""Metric contract suite (E16-T04): the checks every registered metric must pass.

A metric is a named callable over a context (`**ctx`) that declares what it `needs`. Usage::

    from hsmmkit.testing import metric_contract
    from hsmmkit.testing.metric_contract import MetricCase, pytest_generate_tests, test_metric_contract

    metric_contract.register_case(MetricCase(name="my-metric", metric=my_metric, ctx_factory=make_ctx))

Checks (`CHECKS`):

1. `declared`: `name` is a non-empty string, `needs` a frozenset of strings, `aggregate` is `"mean"`
   or `"rms"`.
2. `deterministic`: two calls on the same context return the same value (bitwise).
3. `nan_inputs`: with NaN written into every floating array of the context the metric returns a float (or a
   dict of floats, NaN allowed) or raises `ValueError` / `HsmmkitError` -- it never raises any other exception
   and never returns a non-numeric object. (Metrics document whether they ignore NaN entries or
   propagate them.)

Semver-stable public API from 0.3.0 (NFR-14).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from hsmmkit.utils.errors import HsmmkitError

__all__ = [
    "CASES",
    "CHECKS",
    "MetricCase",
    "check_metric",
    "pytest_generate_tests",
    "register_case",
    "test_metric_contract",
]


@dataclass(frozen=True)
class MetricCase:
    """One metric under test.

    Attributes:
        name: id of the case in the test names.
        metric: the metric object (`name`, `needs`, `aggregate`, `__call__(**ctx)`).
        ctx_factory: `() -> ctx`, a context holding every entry in `metric.needs`.
    """

    name: str
    metric: Any
    ctx_factory: Callable[[], dict[str, Any]]


CASES: dict[str, MetricCase] = {}


def register_case(case: MetricCase) -> MetricCase:
    """Add `case` to the suite (names are unique)."""
    if case.name in CASES:
        raise ValueError(f"metric case '{case.name}' is already registered")
    CASES[case.name] = case
    return case


def _is_number(x: object) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool)


def _numeric(value: object) -> bool:
    if isinstance(value, dict):
        return all(_is_number(v) for v in value.values())
    return _is_number(value)


def _same(a: object, b: object) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    fa, fb = float(a), float(b)  # type: ignore[arg-type]
    return fa == fb or (math.isnan(fa) and math.isnan(fb))


def check_declared(case: MetricCase) -> None:
    """1. `name`, `needs` and `aggregate` are declared with the right types."""
    m = case.metric
    assert isinstance(m.name, str), f"{case.name}: name must be a string"
    assert m.name, f"{case.name}: empty name"
    assert isinstance(m.needs, frozenset), f"{case.name}: `needs` must be a frozenset"
    assert all(isinstance(n, str) for n in m.needs), f"{case.name}: `needs` must hold strings"
    assert m.aggregate in ("mean", "rms"), f"{case.name}: aggregate {m.aggregate!r} is not 'mean' or 'rms'"
    ctx = case.ctx_factory()
    missing = sorted(set(m.needs) - set(ctx))
    assert not missing, f"{case.name}: the case's context lacks the needed entries {missing}"


def check_deterministic(case: MetricCase) -> None:
    """2. Two evaluations on the same context agree bitwise."""
    ctx = case.ctx_factory()
    first, second = case.metric(**ctx), case.metric(**ctx)
    assert _numeric(first), (
        f"{case.name}: returned {type(first).__name__}, expected a float or dict of floats"
    )
    assert _same(first, second), f"{case.name}: not deterministic ({first} vs {second})"


def _poison(value: object) -> object:
    """A copy with NaN in every floating array (NumPy or JAX); other entries unchanged."""
    if isinstance(value, np.ndarray) and value.dtype.kind == "f":
        return np.full_like(value, np.nan)
    if hasattr(value, "dtype") and hasattr(value, "shape") and getattr(value.dtype, "kind", "") == "f":
        return np.full(value.shape, np.nan)
    return value


def check_nan_inputs(case: MetricCase) -> None:
    """3. NaN-filled arrays give a number (NaN allowed) or a `ValueError` / `HsmmkitError`, nothing else."""
    ctx = case.ctx_factory()
    poisoned = {k: (_poison(v) if k in ("realized", "labels") else v) for k, v in ctx.items()}
    try:
        out = case.metric(**poisoned)
    except (ValueError, HsmmkitError):
        return
    assert _numeric(out), f"{case.name}: NaN input produced {type(out).__name__}, expected a number"


CHECKS: dict[str, Callable[[MetricCase], None]] = {
    "declared": check_declared,
    "deterministic": check_deterministic,
    "nan_inputs": check_nan_inputs,
}


def check_metric(case: MetricCase, check: str | None = None) -> None:
    """Run one check (or all) on `case`; raises `AssertionError` with a readable message on failure."""
    for name, fn in CHECKS.items():
        if check in (None, name):
            fn(case)


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """Parametrize `test_metric_contract` over every registered case and check (`<case>-<check>`)."""
    if "metric_case" in metafunc.fixturenames and "metric_check" in metafunc.fixturenames:
        params = [(c, k) for c in CASES.values() for k in CHECKS]
        metafunc.parametrize(
            ("metric_case", "metric_check"), params, ids=[f"{c.name}-{k}" for c, k in params]
        )


def test_metric_contract(metric_case: MetricCase, metric_check: str) -> None:
    """One check of the contract on one metric case."""
    CHECKS[metric_check](metric_case)
