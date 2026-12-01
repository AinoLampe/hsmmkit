"""E17-T03: the benchmarks of the Part II baseline that no earlier ticket timed with `pytest-benchmark`.

Fixed-lag smoothing at `L = 20` and the explicit engine with duration-dependent jumps (`-m benchmark`). They
record timings for `benchmarks/baseline.json`; the assertions are loose sanity bounds, the regression gate is
`scripts/compare_benchmarks.py` (> 30 % against the baseline of the same runner).
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from pytest_benchmark.fixture import BenchmarkFixture

from hsmmkit.engine.explicit_duration import ExplicitDurationEngine
from hsmmkit.model.params.manager import ParamManager
from hsmmkit.online import ExpandedOnlineFilter
from hsmmkit.statespace.builders import build_explicit
from tests.golden.test_e12_t05_dd_jumps import _build
from tests.helpers.engine_fixtures import fit_of, make_scenario

pytestmark = pytest.mark.benchmark


def test_e17_t03_fixed_lag_smoothed_at_l20(benchmark: BenchmarkFixture) -> None:
    """One `smoothed_at` call at lag 20, `S = 12` (compile excluded)."""
    sc = make_scenario(3, [4, 4, 4], 1, 200, n_cov_pi=2, n_cov_d=2, seed=0)
    filt = ExpandedOnlineFilter(fit_of(sc), lag=20)  # type: ignore[arg-type]
    d = sc.data
    z = {"transition": np.asarray(d.cov_transition), "duration": np.asarray(d.cov_duration)}
    state, *_ = filt.update_many(filt.start(), np.asarray(d.observations), np.asarray(d.dt), z)
    jax.block_until_ready(filt.smoothed_at(state))  # compile

    def call() -> None:
        jax.block_until_ready(filt.smoothed_at(state))

    benchmark.pedantic(call, rounds=300, iterations=1, warmup_rounds=10)
    assert benchmark.stats["median"] < 0.05


def test_e17_t03_explicit_dd_jumps_forward_backward(benchmark: BenchmarkFixture) -> None:
    """Forward-backward of the explicit engine with `pi_ij(d)`: `N = 4`, `D_max = 40`, `T = 300`."""
    with tempfile.TemporaryDirectory() as tmp:
        _, data, spec = _build(Path(tmp), 4, 300, 40, 0, dd=True)
    mgr = ParamManager(spec.param_specs)
    rng = np.random.default_rng(0)
    theta = dict(mgr.unflatten(jnp.asarray(0.1 * rng.normal(size=mgr.n_free))))
    space = build_explicit(spec)
    engine = ExplicitDurationEngine()
    jax.block_until_ready(engine.forward_backward(theta, spec, space, data).smoothed)  # compile

    def call() -> None:
        jax.block_until_ready(engine.forward_backward(theta, spec, space, data).smoothed)

    benchmark.pedantic(call, rounds=10, iterations=1, warmup_rounds=1)
    assert benchmark.stats["median"] < 30.0
