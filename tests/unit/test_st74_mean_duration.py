"""ST-74: the fit report's mean duration is censoring-aware (steps in the regime / completed sojourns)."""

from __future__ import annotations

import numpy as np

from hsmmkit.estimation.report import MIN_DURATION_EXITS, diagnose, segment_mean_durations
from tests.unit.test_e5_t04_diagnostics import _fake_fit, _four_state_case


def _path(lengths: list[int], regimes: list[int]) -> np.ndarray:
    return np.concatenate([np.full(n, r) for n, r in zip(lengths, regimes, strict=True)])


def test_st74_posterior_mean_duration_excludes_censored() -> None:
    """The right-censored last segment adds steps but no sojourn; every other segment ended in the window."""
    path = _path([2, 10, 12, 8, 14, 3], [0, 1, 0, 1, 0, 1])
    mean, exits = segment_mean_durations(path, 2)
    np.testing.assert_array_equal(exits, [3, 2])
    np.testing.assert_allclose(mean, [(2 + 12 + 14) / 3, (10 + 8 + 3) / 2])
    old = [(2 + 12 + 14) / 3, (10 + 8 + 3) / 3]  # mean segment length: the censored tail counted as a sojourn
    assert mean[1] > old[1]


def _alternating_geometric(t_len: int, mean: float, rng: np.random.Generator) -> np.ndarray:
    """Two regimes with geometric sojourns of `mean` steps, started in stationarity (memoryless)."""
    stay = 1.0 - 1.0 / mean
    regime = int(rng.integers(2))
    out = np.empty(t_len, dtype=np.int64)
    for t in range(t_len):
        out[t] = regime
        if rng.random() > stay:
            regime = 1 - regime
    return out


def test_st74_duration_ratio_unbiased_long_sojourn() -> None:
    """T = 2000, mean sojourn 200 (about ten visits): the pooled ratio is within 3 SE of 1.

    The mean segment length (the old diagnostic) is biased by about `-mean / T` (ratio ~ 0.91) and fails the
    same check.
    """
    rng = np.random.default_rng(74)
    t_len, mean, n_paths = 2000, 200.0, 300
    time = np.zeros(2)
    exits = np.zeros(2)
    seg_counts = np.zeros(2)
    for _ in range(n_paths):
        path = _alternating_geometric(t_len, mean, rng)
        _, e = segment_mean_durations(path, 2)
        time += np.bincount(path, minlength=2)
        exits += e
        changes = np.flatnonzero(np.diff(path)) + 1
        starts = np.concatenate([[0], changes])
        seg_counts += np.bincount(path[starts], minlength=2)
    ratio = time.sum() / exits.sum() / mean
    se = 1.0 / np.sqrt(exits.sum())  # relative SE of a geometric mean estimate
    assert abs(ratio - 1.0) < 3 * se, (ratio, se)
    old_ratio = time.sum() / seg_counts.sum() / mean
    assert abs(old_ratio - 1.0) > 3 * se, (old_ratio, se)


def test_st74_insufficient_segments() -> None:
    """Too few completed sojourns: the helper gives NaN, the report `None` and a warning (never NaN)."""
    mean, exits = segment_mean_durations(_path([5, 30], [0, 1]), 2)
    assert exits.tolist() == [1, 0]
    assert np.isnan(mean[1])
    assert MIN_DURATION_EXITS == 3

    spec, space, engine, data, theta, u0 = _four_state_case()
    diag = diagnose(
        _fake_fit(spec, theta, u0, [{"objective": 1.0, "loglik": -1.0}]), spec, space, engine, data
    )
    for key in ("posterior_mean_duration", "posterior_mean_duration_ratio"):
        values = diag[key]["value"]
        assert all(v is None or np.isfinite(v) for v in values)
        assert None in values  # the unused regimes of the 4-state case
        assert "insufficient" in diag[key]["warning"]
