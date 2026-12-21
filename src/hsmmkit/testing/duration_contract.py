"""Duration-family contract suite (E16-T04): the checks every duration family must pass.

Usage from any package (built-in or external)::

    from hsmmkit.testing import duration_contract
    from hsmmkit.testing.duration_contract import (
        DurationCase, pytest_generate_tests, test_duration_contract,
    )

    duration_contract.register_case(DurationCase(name="my-duration", factory=MyDuration))

Checks (`CHECKS`; plain functions raising `AssertionError`):

1. `pmf_normalized`: `exp(log_pmf)` is non-negative and sums to 1 over `1..d_max` (within `MASS_ATOL`).
2. `mean_sojourn`: the pmf mean in steps agrees with the analytic `mean_sojourn / nominal_dt` (`MEAN_RTOL`).
3. `hazard_consistency`: the hazard lies in `[0, 1]` and rebuilds the pmf, `p(d) = h(d) prod_{u<d}(1 - h(u))`.
4. `censoring_survival`: for a family with `tail_mass`, the survival beyond `d` is within `[0, 1]`,
   non-increasing in `d`, and vanishes for a large `d`.
5. `phase_explicit_agreement`: for a phase family that `supports_explicit`, `log_pmf` equals the pmf of the
   phase chain built from `advance_prob` (convolution of `r_i` geometric stages), `PHASE_ATOL`.

Semver-stable public API from 0.3.0 (NFR-14).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from hsmmkit.model.duration.hazard import hazard

__all__ = [
    "CASES",
    "CHECKS",
    "DurationCase",
    "check_duration",
    "pytest_generate_tests",
    "register_case",
    "test_duration_contract",
]

MASS_ATOL = 1e-9
MEAN_RTOL = 1e-4  # was 3 %, which hid the half-step bias of continuous families (ST-70)
HAZARD_ATOL = 1e-9
PHASE_ATOL = 1e-9
N_STATES = 2
MEAN_STEPS = (20.0, 40.0)


@dataclass(frozen=True)
class DurationCase:
    """One duration family under test.

    Attributes:
        name: id of the case in the test names.
        factory: `() -> family` (covariate-free, two regimes).
        theta_factory: `(family, nominal_dt) -> theta`; default `family.init_from_mean_sojourn` for mean
            sojourns of `MEAN_STEPS` steps.
        d_max: support length `D_max` of the pmf (default 600: > 10 x the largest mean).
        nominal_dt: clock length of one step.
        tolerance: overrides `{"mass": ..., "mean": ..., "hazard": ..., "phase": ...}`, with a justification.
        skip: check names that do not apply, with the reason as the value.
    """

    name: str
    factory: Callable[[], Any]
    theta_factory: Callable[[Any, float], dict[str, Any]] | None = None
    d_max: int = 600
    nominal_dt: float = 1.0
    tolerance: dict[str, float] = field(default_factory=dict)
    skip: dict[str, str] = field(default_factory=dict)


CASES: dict[str, DurationCase] = {}


def register_case(case: DurationCase) -> DurationCase:
    """Add `case` to the suite (names are unique)."""
    if case.name in CASES:
        raise ValueError(f"duration case '{case.name}' is already registered")
    CASES[case.name] = case
    return case


def _setup(case: DurationCase) -> tuple[Any, dict[str, Any]]:
    fam = case.factory()
    if case.theta_factory is not None:
        theta = case.theta_factory(fam, case.nominal_dt)
    else:
        theta = fam.init_from_mean_sojourn(jnp.asarray(MEAN_STEPS), case.nominal_dt)
    return fam, theta


def _pmf(case: DurationCase) -> tuple[Any, dict[str, Any], np.ndarray]:
    fam, theta = _setup(case)
    lp = np.asarray(fam.log_pmf(theta, case.d_max, case.nominal_dt, None))
    assert lp.shape == (N_STATES, case.d_max), f"{case.name}: log_pmf shape {lp.shape}, expected (N, D_max)"
    return fam, theta, lp


def check_pmf_normalized(case: DurationCase) -> None:
    """1. The pmf is non-negative, finite where positive, and sums to 1."""
    _, _, lp = _pmf(case)
    assert not np.any(np.isnan(lp)), f"{case.name}: log_pmf contains NaN"
    p = np.exp(lp)
    assert np.all(p >= 0.0), f"{case.name}: negative probabilities"
    atol = case.tolerance.get("mass", MASS_ATOL)
    worst = float(np.max(np.abs(p.sum(axis=-1) - 1.0)))
    assert worst <= atol, f"{case.name}: pmf mass differs from 1 by {worst:.3e} (> {atol:.0e})"


def check_mean_sojourn(case: DurationCase) -> None:
    """2. The pmf mean in steps matches `mean_sojourn / nominal_dt` (relative `MEAN_RTOL`)."""
    fam, theta, lp = _pmf(case)
    d = np.arange(1, case.d_max + 1)
    empirical = (np.exp(lp) * d).sum(axis=-1)
    analytic = np.asarray(fam.mean_sojourn(theta, case.nominal_dt)) / case.nominal_dt
    rtol = case.tolerance.get("mean", MEAN_RTOL)
    rel = float(np.max(np.abs(empirical - analytic) / analytic))
    assert rel <= rtol, f"{case.name}: pmf mean {empirical} vs analytic {analytic} (rel {rel:.3e} > {rtol})"


def check_hazard_consistency(case: DurationCase) -> None:
    """3. `0 <= h <= 1` and the hazard reproduces the pmf."""
    _, _, lp = _pmf(case)
    h = np.asarray(hazard(jnp.asarray(lp)))
    assert np.all(np.isfinite(h)), f"{case.name}: hazard is not finite"
    assert np.all((h >= 0.0) & (h <= 1.0)), f"{case.name}: hazard outside [0, 1]"
    survive = np.concatenate([np.ones((N_STATES, 1)), np.cumprod(1.0 - h, axis=-1)[:, :-1]], axis=-1)
    atol = case.tolerance.get("hazard", HAZARD_ATOL)
    worst = float(np.max(np.abs(h * survive - np.exp(lp))))
    assert worst <= atol, f"{case.name}: hazard does not rebuild the pmf (max error {worst:.3e} > {atol:.0e})"


def check_censoring_survival(case: DurationCase) -> None:
    """4. `tail_mass(d)` (survival beyond `d`) is in [0, 1], non-increasing in `d`, and ~0 for a large `d`."""
    fam, theta = _setup(case)
    if not hasattr(fam, "tail_mass"):
        return  # phase families censor through the engine's survival recursion, not a closed form
    grid = [5, 20, 80, 320, case.d_max]
    tails = np.stack([np.asarray(fam.tail_mass(theta, d, case.nominal_dt)) for d in grid])
    assert np.all((tails >= -1e-12) & (tails <= 1.0 + 1e-12)), f"{case.name}: survival outside [0, 1]"
    assert np.all(np.diff(tails, axis=0) <= 1e-12), f"{case.name}: survival increases with the duration"
    assert float(tails[-1].max()) < 1e-6, (
        f"{case.name}: survival at d_max={case.d_max} is {tails[-1].max():.3e}"
    )


def check_phase_explicit_agreement(case: DurationCase) -> None:
    """5. A phase family's `log_pmf` equals the pmf of the phase chain built from `advance_prob`."""
    fam, theta, lp = _pmf(case)
    if getattr(fam, "representation", None) != "phase" or not getattr(fam, "supports_explicit", False):
        return
    a = np.asarray(fam.advance_prob(theta, jnp.full((1,), case.nominal_dt), None))[0]  # (N,)
    ref = np.zeros((N_STATES, case.d_max))
    for i in range(N_STATES):
        stage = np.zeros(case.d_max + 1)
        stage[1:] = a[i] * (1.0 - a[i]) ** np.arange(case.d_max)  # one geometric stage on 1, 2, ...
        pmf = np.zeros(case.d_max + 1)
        pmf[0] = 1.0
        for _ in range(int(fam.n_phases(i))):
            pmf = np.convolve(pmf, stage)[: case.d_max + 1]
        ref[i] = pmf[1:] / pmf[1:].sum()  # `log_pmf` is renormalized over 1..d_max
    atol = case.tolerance.get("phase", PHASE_ATOL)
    worst = float(np.max(np.abs(np.exp(lp) - ref)))
    assert worst <= atol, f"{case.name}: phase chain pmf differs from log_pmf by {worst:.3e} (> {atol:.0e})"


CHECKS: dict[str, Callable[[DurationCase], None]] = {
    "pmf_normalized": check_pmf_normalized,
    "mean_sojourn": check_mean_sojourn,
    "hazard_consistency": check_hazard_consistency,
    "censoring_survival": check_censoring_survival,
    "phase_explicit_agreement": check_phase_explicit_agreement,
}


def not_applicable(case: DurationCase, check: str) -> str | None:
    """The reason `check` does not apply to `case` (`None` when it does)."""
    fam = case.factory()
    if check == "censoring_survival" and not hasattr(fam, "tail_mass"):
        return "phase family: censoring uses the engine's survival recursion, not a closed form"
    if check == "phase_explicit_agreement" and not (
        getattr(fam, "representation", None) == "phase" and getattr(fam, "supports_explicit", False)
    ):
        return "not a phase family that supports the explicit representation"
    return None


def check_duration(case: DurationCase, check: str | None = None) -> None:
    """Run one check (or all) on `case`; raises `AssertionError` with a readable message on failure."""
    for name, fn in CHECKS.items():
        if check in (None, name) and name not in case.skip:
            fn(case)


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """Parametrize `test_duration_contract` over every registered case and check (`<case>-<check>`)."""
    if "duration_case" in metafunc.fixturenames and "duration_check" in metafunc.fixturenames:
        params = [(c, k) for c in CASES.values() for k in CHECKS]
        metafunc.parametrize(
            ("duration_case", "duration_check"), params, ids=[f"{c.name}-{k}" for c, k in params]
        )


def test_duration_contract(duration_case: DurationCase, duration_check: str) -> None:
    """One check of the contract on one duration case."""
    if duration_check in duration_case.skip:
        pytest.skip(duration_case.skip[duration_check])
    reason = not_applicable(duration_case, duration_check)
    if reason is not None:
        pytest.skip(reason)
    CHECKS[duration_check](duration_case)
