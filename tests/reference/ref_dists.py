"""Pure NumPy/SciPy reference distributions: shifted negative-binomial/geometric pmf, GBM density.

No `hsmmkit` import (CLAUDE.md §6). Slow, explicit-enumeration implementations -- ground truth
for `hsmmkit.model.dists` golden tests.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import stats


def negbin_shifted_pmf(d: np.ndarray, r: int, a: float, d_max: int) -> np.ndarray:
    """`d - r ~ NegBin(r, a)` via `scipy.stats.nbinom`, truncated at `d_max` and renormalized."""
    support = np.arange(1, d_max + 1)
    raw = np.where(support >= r, stats.nbinom.pmf(support - r, r, a), 0.0)
    z = raw.sum()
    d = np.asarray(d)
    return np.where(d >= r, stats.nbinom.pmf(d - r, r, a), 0.0) / z


def negbin_shifted_logpmf(d: np.ndarray, r: int, a: float, d_max: int) -> np.ndarray:
    """`log` of `negbin_shifted_pmf`."""
    with np.errstate(divide="ignore"):
        return np.log(negbin_shifted_pmf(d, r, a, d_max))


def geometric_pmf(d: np.ndarray, a: float, d_max: int) -> np.ndarray:
    """`d - 1 ~ Geometric(a)`, truncated at `d_max` and renormalized."""
    support = np.arange(1, d_max + 1)
    raw = stats.geom.pmf(support, a)
    z = raw.sum()
    d = np.asarray(d)
    return stats.geom.pmf(d, a) / z


def geometric_logpmf(d: np.ndarray, a: float, d_max: int) -> np.ndarray:
    """`log` of `geometric_pmf`."""
    with np.errstate(divide="ignore"):
        return np.log(geometric_pmf(d, a, d_max))


def gbm_log_density(y: np.ndarray, mu: float, sigma: float, dt: float) -> np.ndarray:
    """GBM log-return log-density: `N((mu - sigma**2/2) * dt, sigma**2 * dt)`."""
    mean = (mu - 0.5 * sigma**2) * dt
    sd = sigma * np.sqrt(dt)
    return stats.norm.logpdf(y, mean, sd)


def lkj_log_normalizer(m: int, eta: float) -> float:
    """`log c_M(eta)` of `LKJ(C | eta) = det(C)^(eta - 1) / c_M(eta)` (LKJ 2009)."""
    from scipy.special import betaln

    total = 0.0
    for i in range(1, m):
        b = eta + (m - i - 1) / 2.0
        total += (2.0 * eta - 2.0 + m - i) * (m - i) * np.log(2.0) + (m - i) * betaln(b, b)
    return float(total)


def covariance_cholesky_logpdf(
    chol: np.ndarray, eta: float, log_scale_pdf: Callable[[np.ndarray], float] | None = None
) -> float:
    """`log p(L)` of `p(Sigma) = prod_i p_s(s_i) LKJ(C | eta)`, via Sigma (ST-76).

    `|dSigma / dL| = 2^M prod_i L_ii^(M - i + 1)` (Cholesky map) and `|dSigma / d(s, C)| = 2^M prod_i s_i^M`
    (`Sigma_ii = s_i^2`, `Sigma_ij = s_i s_j C_ij`), so `p(L) = p(s, C) prod_i L_ii^(M-i+1) / s_i^M`.
    `log_scale_pdf` maps an array of standard deviations to their summed log-density (`None`: flat).
    """
    chol = np.asarray(chol, dtype=np.float64)
    m = chol.shape[0]
    sigma = chol @ chol.T
    s = np.sqrt(np.diag(sigma))
    corr = sigma / np.outer(s, s)
    _, log_det_c = np.linalg.slogdet(corr)
    lkj = (eta - 1.0) * log_det_c - lkj_log_normalizer(m, eta)
    i = np.arange(1, m + 1)
    log_jac = np.sum((m - i + 1) * np.log(np.diag(chol))) - m * np.sum(np.log(s))
    scale = 0.0 if log_scale_pdf is None else float(log_scale_pdf(s))
    return float(lkj + log_jac + scale)
