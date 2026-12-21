"""ST-74: the fit report's mean duration is censoring-aware (steps in the regime / completed sojourns)."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from hsmmkit.engine.expanded_hmm import ExpandedHMMEngine
from hsmmkit.engine.explicit_duration import ExplicitDurationEngine
from hsmmkit.estimation.report import MIN_DURATION_EXITS, diagnose, segment_mean_durations
from hsmmkit.model.params import ParamManager
from hsmmkit.statespace.builders import build_expanded, build_explicit
from tests.helpers import em_models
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


def _alternating_negbin(t_len: int, mean: float, r: int, rng: np.random.Generator, burn: int) -> np.ndarray:
    """Two regimes with `1 + NB(r, p)` sojourns of `mean` steps; the window starts after `burn` steps."""
    p = r / (mean - 1.0 + r)
    parts, regime, total = [], int(rng.integers(2)), 0
    while total < burn + t_len:
        d = 1 + int(rng.negative_binomial(r, p))
        parts.append(np.full(d, regime))
        total, regime = total + d, 1 - regime
    return np.concatenate(parts)[burn : burn + t_len]


def _pooled(paths: list[np.ndarray], mean: float) -> tuple[float, float, int, list[float]]:
    """`(new, old, exits, per-path ratios)`; the returned mean pooled as `sum(mean * exits) / sum(exits)`."""
    num, den, n_segments, n_steps, per_path = 0.0, 0, 0, 0, []
    for path in paths:
        m, e = segment_mean_durations(path, 2)
        num += float(np.sum(np.where(e > 0, m * e, 0.0)))
        den += int(e.sum())
        n_segments += int(np.count_nonzero(np.diff(path))) + 1
        n_steps += path.size
        per_path += [float(v) / mean for v in m[e >= MIN_DURATION_EXITS]]
    return num / den / mean, n_steps / n_segments / mean, den, per_path


def test_st74_duration_ratio_unbiased_long_sojourn() -> None:
    """Geometric sojourns, T = 2000, mean 200 (about ten visits): the pooled ratio is within 3 SE of 1.

    The mean segment length (the old diagnostic) is biased by about `-mean / T` (ratio ~ 0.91) and fails the
    same check.
    """
    rng = np.random.default_rng(74)
    paths = [_alternating_geometric(2000, 200.0, rng) for _ in range(300)]
    new, old, exits, per_path = _pooled(paths, 200.0)
    se = 1.0 / np.sqrt(exits)  # relative SE of a geometric mean estimate
    assert abs(new - 1.0) < 3 * se, (new, se)
    assert abs(old - 1.0) > 3 * se, (old, se)
    assert 0.9 < float(np.median(per_path)) < 1.05  # the value one report carries


def test_st74_duration_ratio_negbin_stationary_start() -> None:
    """NB `r = 3` sojourns (not memoryless), mean 200, T = 2000, window after a burn-in (inspection paradox).

    Counting the first segment's in-window steps and its exit keeps `E[time] / E[exits]` exact; the old mean
    segment length is about 10 % short.
    """
    rng = np.random.default_rng(7)
    paths = [_alternating_negbin(2000, 200.0, 3, rng, burn=5000) for _ in range(500)]
    new, old, exits, per_path = _pooled(paths, 200.0)
    assert abs(new - 1.0) < 3.0 / np.sqrt(exits), new  # a geometric-CV SE bounds the NB one (CV 0.58)
    assert old < 0.95, old
    assert 0.95 < float(np.median(per_path)) < 1.05


def _diagnose_two_regimes(tmp_path: Path, **model: Any) -> tuple[Any, ...]:  # noqa: ANN401
    """`diagnose` of the 2-regime Gaussian / NB test model on an 800-step two-regime series."""
    spec, theta = em_models.build(tmp_path, "gaussian", "negbin", **model)
    data = dataclasses.replace(em_models.dataset("gaussian", 800, 3), clock="steps")
    explicit = spec.engine == "explicit"
    space = build_explicit(spec) if explicit else build_expanded(spec)
    engine = ExplicitDurationEngine() if explicit else ExpandedHMMEngine()
    fit = _fake_fit(
        spec, theta, ParamManager(spec.param_specs).flatten(theta), [{"objective": 1.0, "loglik": -1.0}]
    )
    diag = diagnose(fit, spec, space, engine, data)
    path = np.asarray(space.index.regime_of[np.asarray(engine.viterbi(theta, spec, space, data))])
    return spec, theta, data, diag, path


@pytest.mark.parametrize("engine", ["expanded", "explicit"])
def test_st74_diagnose_reports_the_censored_mean_and_its_ratio(tmp_path: Path, engine: str) -> None:
    """End to end: the value is `segment_mean_durations` of the Viterbi path, the ratio value / decoder mean.

    Under the explicit engine the decoder's sojourn law is the `D_max`-truncated pmf (here `D_max = 60`, well
    below the untruncated tail of the 31.5-step regime), so the ratio uses its mean.
    """
    model: dict[str, Any] = {} if engine == "expanded" else {"engine": "explicit", "d_max": 60}
    spec, theta, _, diag, path = _diagnose_two_regimes(tmp_path, **model)
    mean, exits = segment_mean_durations(path, 2)
    assert np.all(exits >= MIN_DURATION_EXITS)
    np.testing.assert_allclose(diag["posterior_mean_duration"]["value"], mean, rtol=1e-12)
    if engine == "explicit":
        pmf = np.exp(np.asarray(spec.duration.log_pmf(theta, 60, 1.0, None)))
        pmf = pmf / pmf.sum(axis=-1, keepdims=True)
        decoder = pmf @ np.arange(1, 61)
        untruncated = np.asarray(spec.duration.mean_sojourn(theta, 1.0))
        assert decoder[1] < 0.95 * untruncated[1]  # the truncation matters here
    else:
        decoder = np.asarray(spec.duration.mean_sojourn(theta, 1.0))
    np.testing.assert_allclose(diag["posterior_mean_duration_ratio"]["value"], mean / decoder, rtol=1e-10)
    assert diag["posterior_mean_duration"]["warning"] is None


def test_st74_absorbing_regime_is_not_warned_about(tmp_path: Path) -> None:
    """`left_to_right`: the absorbing last regime has no exit by design: `None`, but not in the warning."""
    _, _, _, diag, path = _diagnose_two_regimes(tmp_path, topology="left_to_right")
    assert path[-1] == 1
    assert diag["posterior_mean_duration"]["value"][1] is None
    warning = diag["posterior_mean_duration"]["warning"]
    assert warning is None or "[0]" in warning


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
    assert "insufficient" in diag["posterior_mean_duration"]["warning"]
    assert diag["posterior_mean_duration_ratio"]["warning"] is None  # reported once
