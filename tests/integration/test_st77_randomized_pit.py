"""ST-77: randomized PIT pseudo-residuals for discrete supports (nominal size, seeded; mid-PIT for plots)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats

from hsmmkit.config.schema import parse_project_config
from hsmmkit.estimation.results import FitResult
from hsmmkit.model.build import BuildInputs, build_model_spec_from
from hsmmkit.selection.pseudo_residuals import pseudo_residuals
from tests.helpers import em_models
from tests.helpers.core_config import core_raw
from tests.helpers.engine_fixtures import make_dataset

N_SETS = 200
T_LEN = 400
SOJOURN = 25.0
ALPHA = 0.05
TRUTH = {"poisson": np.array([2.0, 9.0]), "bernoulli": np.array([0.2, 0.75])}


def _spec(tmp_path: Path, family: str) -> Any:  # noqa: ANN401
    raw = core_raw(tmp_path)
    raw["model"]["emission"] = (
        em_models.emission_cfg("poisson")
        if family == "poisson"
        else {"family": "bernoulli", "params": {"prob": {"mode": "free", "init": [0.3, 0.6]}}}
    )
    raw["model"]["duration"] = {
        "family": "geometric",
        "params": {"rate": {"mode": "free", "init_mean_sojourn_steps": [SOJOURN, SOJOURN]}},
    }
    cfg = parse_project_config(raw)
    return build_model_spec_from(cfg, BuildInputs(n_series=1, cov_names={}, clock="steps", nominal_dt=1.0))


def _true_fit(spec: Any, family: str, data: Any) -> FitResult:  # noqa: ANN401
    """A `FitResult` at the true parameters (no estimation)."""
    import pandas as pd

    truth = TRUTH[family]
    eta = np.log(truth) if family == "poisson" else np.log(truth / (1.0 - truth))
    rate = spec.duration.init_from_mean_sojourn(np.array([SOJOURN, SOJOURN]), 1.0)["duration.rate"]
    params = {
        "emission.eta": jnp.asarray(eta[:, None]),
        "duration.rate": jnp.asarray(rate),
        "transition.pi_rows": jnp.ones((2, 1)),
    }
    return FitResult(
        estimator="map",
        params=params,
        uparams=jnp.zeros(0),
        objective=0.0,
        loglik=0.0,
        restarts=pd.DataFrame(),
        converged=True,
        n_iter=0,
        std_errors=None,
        diagnostics={},
        spec=spec,
        prep_stats=data.prep_stats,
        config_resolved={},
    )


def _simulate(family: str, seed: int, t_len: int = T_LEN) -> Any:  # noqa: ANN401
    """The model itself: uniform initial regime, geometric sojourns (mean 25), alternating regimes."""
    rng = np.random.default_rng(seed)
    z = np.empty(t_len, dtype=int)
    state = int(rng.integers(2))
    for t in range(t_len):
        z[t] = state
        if rng.random() < 1.0 / SOJOURN:
            state = 1 - state
    truth = TRUTH[family]
    y = rng.poisson(truth[z]) if family == "poisson" else (rng.random(t_len) < truth[z])
    return make_dataset(np.asarray(y, dtype=float)[:, None], np.ones(t_len))


@pytest.fixture(scope="module", params=["poisson", "bernoulli"])
def family_spec(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> tuple[str, Any]:
    """`(family, spec)` of a 2-regime geometric model with a Poisson or Bernoulli emission."""
    family = str(request.param)
    return family, _spec(tmp_path_factory.mktemp(family), family)


def test_st77_randomized_pit_uniform_poisson_and_bernoulli(family_spec: tuple[str, Any]) -> None:
    """True parameters: randomized PIT residuals have the nominal test size.

    `u` is U(0, 1) (KS, p > 0.01); over 200 data sets the Shapiro-Wilk and Ljung-Box(10) rejection rates at
    5 % lie in the binomial 3-SE band around 0.05, where the mid-PIT's rate does not.
    """
    family, spec = family_spec
    data = _simulate(family, 10_000, t_len=3000)
    res = pseudo_residuals(_true_fit(spec, family, data), data, seed=1)
    assert res.kind == "randomized"
    assert stats.kstest(res.u[:, 0], "uniform").pvalue > 0.01

    sw, lb, sw_mid = [], [], []
    for k in range(N_SETS):
        data = _simulate(family, k)
        res = pseudo_residuals(_true_fit(spec, family, data), data, seed=k)
        sw.append(float(res.table["shapiro_p"].iloc[0]) < ALPHA)
        lb.append(float(res.table["lb_resid_10_p"].iloc[0]) < ALPHA)
        mid = np.asarray(res.extra["pseudo_residual_mid"])[:, 0]
        sw_mid.append(stats.shapiro(mid).pvalue < ALPHA)
    band = 3.0 * math.sqrt(ALPHA * (1.0 - ALPHA) / N_SETS)
    assert abs(np.mean(sw) - ALPHA) <= band, np.mean(sw)
    assert abs(np.mean(lb) - ALPHA) <= band, np.mean(lb)
    assert np.mean(sw_mid) > ALPHA + band  # the former mid-distribution residuals over-reject a correct model


def test_st77_pseudo_residuals_deterministic(family_spec: tuple[str, Any]) -> None:
    """Same seed: bitwise identical residuals and table; another seed: different draws, same segments."""
    family, spec = family_spec
    data = _simulate(family, 3)
    fit = _true_fit(spec, family, data)
    a = pseudo_residuals(fit, data, seed=5)
    b = pseudo_residuals(fit, data, seed=5)
    c = pseudo_residuals(fit, data, seed=6)
    np.testing.assert_array_equal(a.residuals, b.residuals)
    np.testing.assert_array_equal(a.u, b.u)
    assert a.table.equals(b.table)
    assert not np.array_equal(a.residuals, c.residuals)
    lower, upper = (np.asarray(a.extra[k]) for k in ("pseudo_residual_lower", "pseudo_residual_upper"))
    np.testing.assert_array_equal(lower, np.asarray(c.extra["pseudo_residual_lower"]))
    assert np.all((a.residuals >= lower - 1e-12) & (a.residuals <= upper + 1e-12))  # inside the segment
    assert np.all(np.isfinite(a.residuals))


def test_st77_n_draws_reports_median_p_values(family_spec: tuple[str, Any]) -> None:
    """`n_draws = 5`: the table holds the median over five randomizations; the first draw is `seed`'s."""
    import jax

    from hsmmkit.selection.pseudo_residuals import shapiro_wilk
    from hsmmkit.utils.rng import PURPOSE_PSEUDO_RESID, key_for

    family, spec = family_spec
    data = _simulate(family, 4)
    fit = _true_fit(spec, family, data)
    single = pseudo_residuals(fit, data, seed=9)
    multi = pseudo_residuals(fit, data, seed=9, n_draws=5)
    np.testing.assert_array_equal(single.residuals, multi.residuals)
    assert multi.extra["n_draws"] == 5
    u_lo = stats.norm.cdf(np.asarray(multi.extra["pseudo_residual_lower"])[:, 0])
    u_up = stats.norm.cdf(np.asarray(multi.extra["pseudo_residual_upper"])[:, 0])
    p_values = []
    for d in range(5):
        v = np.asarray(jax.random.uniform(key_for(9, PURPOSE_PSEUDO_RESID, d), (T_LEN, 1)))[:, 0]
        r = stats.norm.ppf(np.clip(u_lo + v * (u_up - u_lo), 1e-9, 1.0 - 1e-9))
        p_values.append(shapiro_wilk(r)[1])
    assert float(multi.table["shapiro_p"].iloc[0]) == pytest.approx(float(np.median(p_values)), abs=1e-6)
    with pytest.raises(ValueError, match="n_draws"):
        pseudo_residuals(fit, data, n_draws=0)


def test_st77_pseudo_residuals_continuous_unchanged(tmp_path: Path) -> None:
    """Gaussian emissions are not randomized: `seed` has no effect and no plotting extras are returned."""
    spec, theta = em_models.build(tmp_path, "gaussian", "geometric")
    data = em_models.dataset("gaussian", 400, 0)
    import pandas as pd

    gauss = FitResult(
        estimator="map",
        params=theta,
        uparams=jnp.zeros(0),
        objective=0.0,
        loglik=0.0,
        restarts=pd.DataFrame(),
        converged=True,
        n_iter=0,
        std_errors=None,
        diagnostics={},
        spec=spec,
        prep_stats=data.prep_stats,
        config_resolved={},
    )
    a = pseudo_residuals(gauss, data, seed=1)
    b = pseudo_residuals(gauss, data, seed=2, n_draws=3)
    assert a.kind == "continuous"
    assert a.extra == {}
    np.testing.assert_array_equal(a.residuals, b.residuals)
    assert a.table.equals(b.table)
