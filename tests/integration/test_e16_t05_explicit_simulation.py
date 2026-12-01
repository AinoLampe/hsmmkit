"""E16-T05: `simulate_paths` for the explicit-duration engine (sojourn law, topology, absorbing regime)."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from hsmmkit.inference.simulate import simulate_paths
from hsmmkit.statespace.builders import build_explicit
from tests.helpers import em_models


def _runs(path: np.ndarray) -> list[tuple[int, int]]:
    out, start = [], 0
    for t in range(1, len(path) + 1):
        if t == len(path) or path[t] != path[start]:
            out.append((int(path[start]), t - start))
            start = t
    return out


def test_e16_t05_explicit_simulation_sojourns_follow_the_pmf(tmp_path: Path) -> None:
    """Interior sojourns of a geometric explicit model have the mean `1 / a` within 3 standard errors."""
    spec, theta = em_models.build(tmp_path, "gaussian", "geometric", engine="explicit", d_max=300)
    space = build_explicit(spec)
    dt = jnp.ones(4000)
    sim = simulate_paths(jax.random.key(1), theta, spec, space, dt, None, None, None, n_paths=4)
    lengths = {0: [], 1: []}
    for path in np.asarray(sim.regimes):
        for regime, length in _runs(path)[1:-1]:  # drop the censored first and last runs
            lengths[regime].append(length)
    pmf = np.exp(np.asarray(spec.duration.log_pmf(theta, 300, 1.0, None)))
    d = np.arange(1, 301)
    for regime in (0, 1):
        mean = float((pmf[regime] * d).sum())
        var = float((pmf[regime] * d**2).sum() - mean**2)
        sample = np.asarray(lengths[regime])
        assert len(sample) > 30
        assert abs(sample.mean() - mean) < 3 * np.sqrt(var / len(sample)), (regime, sample.mean(), mean)
    assert sim.states.shape == (4, 4000)
    assert np.all(np.asarray(sim.states) // 300 == np.asarray(sim.regimes))


def test_e16_t05_explicit_simulation_stays_in_an_absorbing_regime(tmp_path: Path) -> None:
    """With the topology `0 -> 1` and an absorbing regime 1, a path never returns to regime 0."""
    spec, theta = em_models.build(
        tmp_path, "gaussian", "geometric", engine="explicit", d_max=200, topology={"matrix": [[0, 1], [0, 0]]}
    )
    space = build_explicit(spec)
    sim = simulate_paths(jax.random.key(2), theta, spec, space, jnp.ones(150), None, None, None, n_paths=6)
    regimes = np.asarray(sim.regimes)
    assert regimes.shape == (6, 150)
    for path in regimes:
        assert np.all(np.diff(path) >= 0), "regime 1 absorbs: the path never returns to regime 0"
    assert (regimes[:, -1] == 1).any()
