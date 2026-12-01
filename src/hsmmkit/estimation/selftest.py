"""`hsmmkit selftest`: a fast check that the installed package estimates on this machine and backend.

The exit decision rests on non-statistical checks only (owner decision for E5-T05b): every fit is finite,
and fitting the same data twice gives a bitwise-identical `u`. At the quick sizes (R1: `T = 2000`, R7: 10
sequences of 200 steps) the Appendix D recovery tolerances cannot be met reliably even by an oracle that reads
the true path, so the truth / estimate / tolerance rows are reported for information and never gate the exit
code. The tolerances themselves are checked by the recovery suites (`estimation.recovery`,
`estimation.recovery_ext`) at attainable sizes.

Scenarios: `R1`-`R6` are the Part I scenarios of `estimation.recovery`, `R7`-`R11` the extended ones of
`estimation.recovery_ext`. The default run is the reduced R1 (Gaussian with GBM options) plus the reduced R7.

Pure functions: no file I/O and no printing; `cli.app` formats the result.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import jax
import numpy as np

from hsmmkit.estimation.recovery import SCENARIOS, run_scenario
from hsmmkit.estimation.recovery_ext import EXT_SCENARIOS, run_ext
from hsmmkit.utils.errors import ConfigError

PART_I = {f"R{i + 1}": name for i, name in enumerate(SCENARIOS)}
"""`R1` ... `R6` -> the Part I scenario names (`gbm_negbin` is R1)."""
ALL_SCENARIOS = (*PART_I, *EXT_SCENARIOS)
DEFAULT_SCENARIOS = ("R1", "R7")
QUICK_T = 2000
QUICK_RESTARTS = 2


@dataclass(frozen=True)
class SelftestRow:
    """One truth / estimate / tolerance row (informational at the quick size)."""

    name: str
    truth: float
    estimate: float
    rule: str
    passed: bool
    evaluated: bool = True

    def line(self) -> str:
        """`name: truth=.. estimate=.. (rule)`."""
        return f"{self.name}: truth={self.truth:.4g} estimate={self.estimate:.4g} ({self.rule})"


@dataclass(frozen=True)
class SelftestRun:
    """One scenario and seed: the first fit's rows plus the two gating checks."""

    scenario: str
    seed: int
    rows: tuple[SelftestRow, ...]
    finite: bool
    deterministic: bool

    @property
    def passed(self) -> bool:
        """The gate for this scenario: finite fit and a bitwise-reproducible `u`."""
        return self.finite and self.deterministic

    def non_finite_rows(self) -> list[SelftestRow]:
        """Rows whose estimate is not finite (the failing rows when `finite` is false)."""
        return [r for r in self.rows if not np.isfinite(r.estimate)]


@dataclass(frozen=True)
class SelftestResult:
    """All runs of one `selftest` invocation and the backend they ran on."""

    runs: tuple[SelftestRun, ...]
    seed: int
    t_len: int
    restarts: int
    backend: str

    @property
    def passed(self) -> bool:
        """True when every run passed its gate."""
        return all(r.passed for r in self.runs)


def backend_line() -> str:
    """`jax <version>, device <device>, x64 <on|off>` for the current process."""
    x64 = "on" if jax.config.jax_enable_x64 else "off"
    return f"jax {jax.__version__}, device {jax.devices()[0]}, x64 {x64}"


def _run_once(scenario: str, seed: int, device: str) -> tuple[tuple[SelftestRow, ...], bool, np.ndarray]:
    """`(rows, finite, uparams)` of one fit of `scenario` at `seed` (quick size)."""
    if scenario in PART_I:
        report = run_scenario(PART_I[scenario], seed, QUICK_T, restarts=QUICK_RESTARTS, device=device)
        rows = tuple(
            SelftestRow(c.name, c.truth, c.estimate, c.rule, c.passed, c.evaluated) for c in report.checks
        )
        fit = report.fit
        finite = bool(
            np.isfinite(fit.loglik)
            and np.isfinite(fit.objective)
            and np.all(np.isfinite(np.asarray(fit.uparams)))
            and all(np.isfinite(r.estimate) for r in rows)
        )
        return rows, finite, np.asarray(fit.uparams)
    ext = run_ext(scenario, seed, quick=True)
    rows = tuple(SelftestRow(c.name, c.truth, c.estimate, c.rule, c.passed) for c in ext.checks)
    assert ext.fit is not None
    finite = bool(ext.finite and all(np.isfinite(r.estimate) for r in rows))
    return rows, finite, np.asarray(ext.fit.uparams)


def run_selftest(
    *,
    seed: int = 0,
    seeds: int = 1,
    scenarios: Sequence[str] | None = None,
    full: bool = False,
    device: str = "cpu",
) -> SelftestResult:
    """Fit each scenario twice at the quick size for `seeds` seeds (`seed`, `seed + 1`, ...).

    The second fit of identical data and seed must reproduce `u` bitwise (determinism, overview §4.7).
    `QUICK_T` / `QUICK_RESTARTS` are read at call time.

    Args:
        seed: First simulation and fit seed.
        seeds: Number of consecutive seeds.
        scenarios: `R1` ... `R11`; default the reduced R1 and R7.
        full: Run every scenario `R1` ... `R11` instead.
        device: `cpu`, `gpu` or `auto`.

    Returns:
        A `SelftestResult`; `passed` is the exit decision.

    Raises:
        ConfigError: an unknown scenario name or `seeds < 1`.
    """
    names = list(ALL_SCENARIOS) if full else list(scenarios or DEFAULT_SCENARIOS)
    unknown = [n for n in names if n not in ALL_SCENARIOS]
    if unknown:
        raise ConfigError(f"unknown scenario(s) {unknown}; available: {list(ALL_SCENARIOS)}", path="scenario")
    if seeds < 1:
        raise ConfigError("seeds must be >= 1", path="seeds")
    runs = []
    for name in names:
        for k in range(seeds):
            rows, finite, u1 = _run_once(name, seed + k, device)
            _, _, u2 = _run_once(name, seed + k, device)
            runs.append(SelftestRun(name, seed + k, rows, finite, bool(np.array_equal(u1, u2))))
    return SelftestResult(tuple(runs), seed, QUICK_T, QUICK_RESTARTS, backend_line())
