"""E14-T06: `hsmmkit selftest` scenarios, seeds, exit codes and the named failing check."""

from __future__ import annotations

import time

import numpy as np
import pytest
from typer.testing import CliRunner

from hsmmkit.cli.app import app
from hsmmkit.estimation import selftest as st

_runner = CliRunner()


def test_e14_t06_selftest_runs_a_chosen_scenario_for_several_seeds() -> None:
    """`--scenario R11 --seeds 2`: two runs, finite and deterministic, exit 0."""
    result = _runner.invoke(app, ["selftest", "--scenario", "R11", "--seeds", "2"])
    assert result.exit_code == 0, result.output
    assert "scenario R11 seed 0" in result.output
    assert "scenario R11 seed 1" in result.output
    assert "determinism (bitwise u over two fits): identical" in result.output
    assert "selftest passed" in result.output


def test_e14_t06_unknown_scenario_is_a_config_error() -> None:
    """An unknown scenario name exits 2 and lists the available ones."""
    result = _runner.invoke(app, ["selftest", "--scenario", "R99"])
    assert result.exit_code == 2
    assert "R99" in result.output + (result.stderr if result.stderr_bytes else "")


def test_e14_t06_a_broken_emission_exits_4_and_names_the_failing_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fit whose emission estimate is not finite fails the selftest with exit 4, naming scenario and row."""

    def broken(scenario: str, seed: int, device: str) -> tuple[tuple[st.SelftestRow, ...], bool, np.ndarray]:
        rows = (
            st.SelftestRow("emission.scale[0]", 0.5, 0.5, "within 10 %", True),
            st.SelftestRow("emission.mean[1]", 1.5, float("nan"), "within 2 SE", False),
        )
        return rows, False, np.zeros(3)

    monkeypatch.setattr(st, "_run_once", broken)
    result = _runner.invoke(app, ["selftest", "--scenario", "R7"])
    assert result.exit_code == 4
    text = result.output + (result.stderr if result.stderr_bytes else "")
    assert "R7" in text
    assert "emission.mean[1]" in text
    assert "all fitted values finite: NO" in result.output


def test_e14_t06_a_non_reproducible_fit_exits_4(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two fits whose `u` differ in a bit fail the determinism gate."""
    calls = {"n": 0}

    def flaky(scenario: str, seed: int, device: str) -> tuple[tuple[st.SelftestRow, ...], bool, np.ndarray]:
        calls["n"] += 1
        return (), True, np.array([1.0, 2.0 + calls["n"] * 1e-12])

    monkeypatch.setattr(st, "_run_once", flaky)
    result = _runner.invoke(app, ["selftest", "--scenario", "R1"])
    assert result.exit_code == 4
    assert "DIFFERS" in result.output


@pytest.mark.slow
def test_e14_t06_default_selftest_passes_and_is_timed() -> None:
    """AC2: the default run (R1 + R7, quick sizes) exits 0; its wall time is printed for the STATUS record.

    The < 2 min bound refers to an 8-core x86 CPU (CLAUDE.md §6): recorded, not asserted, elsewhere.
    """
    started = time.perf_counter()
    result = _runner.invoke(app, ["selftest"])
    elapsed = time.perf_counter() - started
    print(f"selftest wall time: {elapsed:.1f} s")
    assert result.exit_code == 0, result.output
    assert "scenario R1 seed 0" in result.output
    assert "scenario R7 seed 0" in result.output
    assert elapsed < 600.0
