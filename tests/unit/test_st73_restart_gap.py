"""ST-73 / ADR-0029: `restart_dispersion` is an absolute gap in nats (independent of `T` and the units)."""

from __future__ import annotations

import pandas as pd
import pytest

from hsmmkit.estimation.report import RESTART_GAP_NATS, _restart_dispersion


def _frame(*objectives: float) -> pd.DataFrame:
    return pd.DataFrame({"objective": list(objectives)})


def test_st73_restart_dispersion_absolute() -> None:
    """A 100-nat gap at |J| = 30 000 warns (the relative gap was 0.3 %); a 1e-4 gap near 0 does not."""
    big = _restart_dispersion(_frame(30_000.0, 30_100.0, 31_000.0))
    assert big["value"] == pytest.approx(100.0)
    assert big["warning"] is not None
    tiny = _restart_dispersion(_frame(0.001, 0.0011))
    assert tiny["value"] == pytest.approx(1e-4)
    assert tiny["warning"] is None
    assert RESTART_GAP_NATS == 2.0


@pytest.mark.parametrize("shift", [-5_000.0, 0.0, 1e6])
def test_st73_restart_dispersion_invariant_to_scale(shift: float) -> None:
    """Rescaling the data by `c` shifts every objective by `T log c`: the gap and the flag do not change."""
    base = _restart_dispersion(_frame(10.0, 13.0, float("nan")))
    moved = _restart_dispersion(_frame(10.0 + shift, 13.0 + shift, float("nan")))
    assert moved["value"] == pytest.approx(base["value"], abs=1e-6)
    assert (moved["warning"] is None) == (base["warning"] is None)
    assert base["warning"] is not None


def test_st73_threshold_is_a_keyword() -> None:
    """The threshold can be changed by the caller; one finite restart has no gap."""
    assert _restart_dispersion(_frame(1.0, 2.5), gap_nats=1.0)["warning"] is not None
    assert _restart_dispersion(_frame(1.0, 2.5))["warning"] is None
    assert _restart_dispersion(_frame(1.0, float("inf")))["value"] == 0.0


def test_st73_only_converged_restarts_count() -> None:
    """A restart stopped by `max_iter` 50 nats up is not multimodality when two converged restarts agree."""
    frame = pd.DataFrame({"objective": [100.0, 100.5, 150.0], "converged": [True, True, False]})
    entry = _restart_dispersion(frame)
    assert entry["value"] == pytest.approx(0.5)
    assert entry["warning"] is None
    # fewer than two converged: every finite restart counts, and the warning says so
    few = pd.DataFrame({"objective": [100.0, 150.0], "converged": [True, False]})
    entry = _restart_dispersion(few)
    assert entry["value"] == pytest.approx(50.0)
    assert "unconverged" in str(entry["warning"])


def test_st73_ties_and_the_boundary_are_silent() -> None:
    """Label-permuted copies (gap 0) and a gap of exactly 2 nats (strict `>`) do not warn."""
    assert _restart_dispersion(_frame(5.0, 5.0))["warning"] is None
    assert _restart_dispersion(_frame(5.0, 7.0))["warning"] is None
    assert _restart_dispersion(_frame(5.0, 7.0 + 1e-9))["warning"] is not None
