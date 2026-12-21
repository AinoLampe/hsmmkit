"""ST-76: the covariance prior factors into a prior on the standard deviations and LKJ on the correlations."""

from __future__ import annotations

import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats

from hsmmkit.config.schema import parse_project_config
from hsmmkit.estimation.mcmc import improper_parameters, with_default_priors
from hsmmkit.model.build import BuildInputs, build_model_spec_from
from hsmmkit.model.dists import lkj_logpdf, pack_lower, unpack_lower
from hsmmkit.model.params import CholeskyDiagPrior, LkjPrior, LogNormalPrior
from hsmmkit.utils.deprecation import DEPRECATIONS
from tests.helpers.core_config import core_raw
from tests.reference.ref_dists import covariance_cholesky_logpdf, lkj_log_normalizer

SCALE = LogNormalPrior(mean_log=0.2, sd=0.7)


def _chol_from(s: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    """`L` from standard deviations `s (3,)` and the free coordinates `x = (x21, x31, x32)` of `L_C`."""
    l_c = jnp.asarray(
        [
            [1.0, 0.0, 0.0],
            [x[0], jnp.sqrt(1.0 - x[0] ** 2), 0.0],
            [x[1], x[2], jnp.sqrt(1.0 - x[1] ** 2 - x[2] ** 2)],
        ]
    )
    return s[:, None] * l_c


def _packed(chol: jnp.ndarray) -> jnp.ndarray:
    return pack_lower(chol)


def test_st76_lkj_eta1_uniform_m2() -> None:
    """M = 2, `eta = 1`: the implied density of `(s, rho)` is `p_s(s) / 2`, constant in `rho` (<= 1e-10)."""

    def implied(s1: float, s2: float, rho: float, scale: LogNormalPrior | None) -> float:
        def to_l(v: jnp.ndarray) -> jnp.ndarray:  # (s1, s2, rho) -> free entries (L11, L21, L22)
            return jnp.asarray([v[0], v[1] * v[2], v[1] * jnp.sqrt(1.0 - v[2] ** 2)])

        v = jnp.asarray([s1, s2, rho])
        _, log_jac = jnp.linalg.slogdet(jax.jacfwd(to_l)(v))
        return float(LkjPrior(eta=1.0, scale=scale).log_prob(to_l(v)) + log_jac)

    for scale in (None, SCALE):
        for s1, s2 in ((0.7, 1.3), (2.0, 0.4)):
            want = math.log(0.5) + (0.0 if scale is None else float(scale.log_prob(jnp.asarray([s1, s2]))))
            for rho in np.linspace(-0.97, 0.97, 13):
                assert implied(s1, s2, float(rho), scale) == pytest.approx(want, abs=1e-10)


@pytest.mark.parametrize("eta", [0.5, 1.0, 2.0, 5.0])
def test_st76_lkj_matches_reference_m3(eta: float) -> None:
    """M = 3: `LkjPrior` is the SciPy reference (Sigma-route Jacobian), with and without a scale prior."""
    rng = np.random.default_rng(int(eta * 10))
    chols = []
    for _ in range(5):
        a = rng.normal(size=(3, 6))
        sigma = a @ a.T / 6 + 0.1 * np.eye(3)
        chols.append(np.linalg.cholesky(sigma))
    packed = jnp.stack([_packed(jnp.asarray(c)) for c in chols])  # (5, 6): summed over the leading axis

    def ref_scale(s: np.ndarray) -> float:
        return float(np.sum(stats.lognorm.logpdf(s, SCALE.sd, scale=math.exp(SCALE.mean_log))))

    for scale, ref in ((None, None), (SCALE, ref_scale)):
        want = sum(covariance_cholesky_logpdf(c, eta, ref) for c in chols)
        got = float(LkjPrior(eta=eta, scale=scale).log_prob(packed))
        assert got == pytest.approx(want, abs=1e-10)


def test_st76_lkj_jacobian_vs_autodiff() -> None:
    """The change-of-variables terms equal `slogdet(jacfwd)` of `(s, x) -> L` and `(s, C) -> L` (<= 1e-8)."""
    s = jnp.asarray([0.8, 1.7, 0.5])
    x = jnp.asarray([0.3, -0.4, 0.5])
    chol = _chol_from(s, x)
    l_c = chol / s[:, None]
    i = jnp.arange(1, 4)

    def free(v: jnp.ndarray) -> jnp.ndarray:
        return _packed(_chol_from(v[:3], v[3:]))

    _, log_jac = jnp.linalg.slogdet(jax.jacfwd(free)(jnp.concatenate([s, x])))
    want = jnp.sum((i - 1) * jnp.log(s)) - jnp.sum(jnp.log(jnp.diagonal(l_c)))
    assert float(log_jac) == pytest.approx(float(want), abs=1e-8)

    # full factorization: log p(L) + log|dL / d(s, C)| = log p_s(s) + log LKJ(C)
    def from_corr(v: jnp.ndarray) -> jnp.ndarray:
        sd, c21, c31, c32 = v[:3], v[3], v[4], v[5]
        corr = jnp.asarray([[1.0, c21, c31], [c21, 1.0, c32], [c31, c32, 1.0]])
        return _packed(jnp.linalg.cholesky(sd[:, None] * corr * sd[None, :]))

    corr = l_c @ l_c.T
    v = jnp.concatenate([s, jnp.asarray([corr[1, 0], corr[2, 0], corr[2, 1]])])
    _, log_jac_c = jnp.linalg.slogdet(jax.jacfwd(from_corr)(v))
    for eta in (1.0, 3.0):
        lhs = LkjPrior(eta=eta, scale=SCALE).log_prob(from_corr(v)) + log_jac_c
        rhs = SCALE.log_prob(s) + lkj_logpdf(l_c, eta)
        assert float(lhs) == pytest.approx(float(rhs), abs=1e-8)


def test_st76_scale_prior_on_std_devs() -> None:
    """The scale prior is the marginal of the standard deviations: `p(s | rho)` is free of `rho`."""
    s = jnp.asarray([0.9, 1.4])

    def implied(rho: float, eta: float) -> float:
        def to_l(v: jnp.ndarray) -> jnp.ndarray:
            return jnp.asarray([v[0], v[1] * v[2], v[1] * jnp.sqrt(1.0 - v[2] ** 2)])

        v = jnp.asarray([s[0], s[1], rho])
        _, log_jac = jnp.linalg.slogdet(jax.jacfwd(to_l)(v))
        l_c = jnp.asarray([[1.0, 0.0], [rho, math.sqrt(1.0 - rho**2)]])
        return float(LkjPrior(eta=eta, scale=SCALE).log_prob(to_l(v)) + log_jac - lkj_logpdf(l_c, eta))

    for eta in (1.0, 4.0):
        values = [implied(float(r), eta) for r in np.linspace(-0.9, 0.9, 7)]
        np.testing.assert_allclose(values, float(SCALE.log_prob(s)), atol=1e-10)
    # the deprecated diagonal prior is not: L22 = s2 sqrt(1 - rho^2) depends on rho
    with pytest.deprecated_call():
        old = CholeskyDiagPrior(SCALE)
    a = old.log_prob(jnp.asarray([0.9, 0.0, 1.4]))
    b = old.log_prob(jnp.asarray([0.9, 1.4 * 0.8, 1.4 * 0.6]))
    assert abs(float(a) - float(b)) > 0.1
    entry = next(d for d in DEPRECATIONS if d.item == "hsmmkit.model.params.CholeskyDiagPrior")
    assert (entry.since, entry.remove_in) == ("0.6.0", "0.8.0")  # 0.5.0 is released: the next minor


def test_st76_lkj_normalizer_integrates_to_one_m3() -> None:
    """Reference self-check: `det(C)^(eta-1) / c_3(eta)` integrates to 1 over 3x3 correlations (3 MC SE)."""
    rng = np.random.default_rng(76)
    n = 400_000
    r = rng.uniform(-1.0, 1.0, size=(n, 3))
    det = 1.0 - r[:, 0] ** 2 - r[:, 1] ** 2 - r[:, 2] ** 2 + 2.0 * r[:, 0] * r[:, 1] * r[:, 2]
    for eta in (1.0, 2.0, 3.5):
        dens = np.where(det > 0, np.exp((eta - 1.0) * np.log(np.maximum(det, 1e-300))), 0.0)
        vals = 8.0 * dens * math.exp(-lkj_log_normalizer(3, eta))
        se = vals.std(ddof=1) / math.sqrt(n)
        assert abs(vals.mean() - 1.0) <= 3.0 * se


def test_st76_config_scalar_prior_builds_lkj_with_scale(tmp_path: Path) -> None:
    """`chol.prior: lognormal` now builds `LkjPrior(eta=1, scale=LogNormal)` (std devs)."""
    raw = core_raw(tmp_path)
    raw["data"]["source"]["observation_columns"] = ["a", "b"]
    raw["model"]["emission"] = {
        "family": "gaussian",
        "covariance": "full",
        "params": {
            "mean": {"mode": "free", "init": [0.0, 0.1]},
            "chol": {
                "mode": "free",
                "init": [0.5, 0.1, 0.5],
                "prior": {"type": "lognormal", "sd": 1.0},
            },
        },
    }
    spec = build_model_spec_from(
        parse_project_config(raw), BuildInputs(n_series=2, cov_names={}, clock="steps", nominal_dt=1.0)
    )
    prior = next(p for p in spec.param_specs if p.name == "emission.chol").prior
    assert isinstance(prior, LkjPrior)
    assert prior.eta == 1.0
    assert isinstance(prior.scale, LogNormalPrior)
    chol = unpack_lower(jnp.asarray([0.5, 0.1, 0.5]), 2)
    assert np.isfinite(float(prior.log_prob(pack_lower(chol)[None])))


def _full_cov_spec(tmp_path: Path, prior: dict[str, object] | None) -> object:
    raw = core_raw(tmp_path)
    raw["data"]["source"]["observation_columns"] = ["a", "b"]
    chol: dict[str, object] = {"mode": "free", "init": [0.5, 0.1, 0.5]}
    if prior is not None:  # a prior is active under mode `prior`
        chol.update(mode="prior", prior=prior)
    raw["model"]["emission"] = {
        "family": "gaussian",
        "covariance": "full",
        "params": {"mean": {"mode": "free", "init": [0.0, 0.1]}, "chol": chol},
    }
    return build_model_spec_from(
        parse_project_config(raw), BuildInputs(n_series=2, cov_names={}, clock="steps", nominal_dt=1.0)
    )


def _chol_prior(spec: object) -> object:
    return next(p for p in spec.param_specs if p.name == "emission.chol").prior  # type: ignore[attr-defined]


def test_st76_config_lkj_sd_is_a_scale_prior(tmp_path: Path) -> None:
    """`lkj` with `sd` adds `LogNormal(0, sd)` on the standard deviations; without `sd` the scale is flat."""
    with_sd = _chol_prior(_full_cov_spec(tmp_path, {"type": "lkj", "eta": 2.0, "sd": 0.5}))
    assert isinstance(with_sd, LkjPrior)
    assert with_sd.eta == 2.0
    assert isinstance(with_sd.scale, LogNormalPrior)
    assert (with_sd.scale.mean_log, with_sd.scale.sd) == (0.0, 0.5)
    flat = _chol_prior(_full_cov_spec(tmp_path, {"type": "lkj", "eta": 2.0}))
    assert isinstance(flat, LkjPrior)
    assert flat.scale is None


def test_st76_mcmc_default_prior_for_cholesky(tmp_path: Path) -> None:
    """NUTS default `LkjPrior(eta=1, scale=LogNormal(0, 3))`; a flat-scale `lkj` is improper and completed."""
    bare = _full_cov_spec(tmp_path, None)
    assert "emission.chol" in improper_parameters(bare)  # type: ignore[arg-type]
    prior = _chol_prior(with_default_priors(bare))  # type: ignore[arg-type]
    assert isinstance(prior, LkjPrior)
    assert prior.eta == 1.0
    assert isinstance(prior.scale, LogNormalPrior)
    assert (prior.scale.mean_log, prior.scale.sd) == (0.0, 3.0)

    flat = _full_cov_spec(tmp_path, {"type": "lkj", "eta": 2.0})
    assert "emission.chol" in improper_parameters(flat)  # type: ignore[arg-type]
    completed = with_default_priors(flat)  # type: ignore[arg-type]
    prior = _chol_prior(completed)
    assert isinstance(prior, LkjPrior)
    assert prior.eta == 2.0  # the configured eta is kept
    assert isinstance(prior.scale, LogNormalPrior)
    assert "emission.chol" not in improper_parameters(completed)

    proper = _full_cov_spec(tmp_path, {"type": "lkj", "eta": 2.0, "sd": 1.0})
    assert "emission.chol" not in improper_parameters(proper)  # type: ignore[arg-type]
    assert _chol_prior(with_default_priors(proper)) == _chol_prior(proper)  # type: ignore[arg-type]
