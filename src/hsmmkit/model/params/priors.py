"""Log-prior densities evaluated on constrained `theta`, summed to a scalar (E1-T03a)."""

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy.special as jsp_special

from hsmmkit.model.params.bijectors import lower_diag_mask
from hsmmkit.utils.deprecation import deprecated
from hsmmkit.utils.typing import Array, typechecked

_LOG_2PI = math.log(2.0 * math.pi)


class NormalPrior(eqx.Module):
    """`Normal(mean, sd)` on `theta`."""

    sd: float = eqx.field(static=True)
    mean: float = eqx.field(static=True, default=0.0)

    def log_prob(self, theta: Array) -> Array:
        """`sum(-0.5 * ((theta - mean) / sd) ** 2 - log(sd) - 0.5 * log(2 * pi))`."""
        z = (theta - self.mean) / self.sd
        return jnp.sum(-0.5 * z**2 - jnp.log(self.sd) - 0.5 * _LOG_2PI)


class LogNormalPrior(eqx.Module):
    """`LogNormal(mean_log, sd)` on `theta` (i.e. `Normal(mean_log, sd)` on `log(theta)`)."""

    mean_log: float = eqx.field(static=True)
    sd: float = eqx.field(static=True)

    def log_prob(self, theta: Array) -> Array:
        """`sum(-0.5 * ((log(theta) - mean_log) / sd) ** 2 - log(sd) - 0.5 * log(2 * pi) - log(theta))`."""
        log_theta = jnp.log(theta)
        z = (log_theta - self.mean_log) / self.sd
        return jnp.sum(-0.5 * z**2 - jnp.log(self.sd) - 0.5 * _LOG_2PI - log_theta)


class DirichletPrior(eqx.Module):
    """Symmetric `Dirichlet(alpha)` on each row of a jump matrix (or a single row)."""

    alpha: float = eqx.field(static=True)

    def log_prob(self, p: Array) -> Array:
        """`sum((alpha - 1) * log(p))` per row, plus the Dirichlet normalizing constant.

        With `alpha = 1` (flat) the density is the constant alone, also at an entry `p = 0` (not
        `0 * log 0 = nan`, with a zero gradient; ST-72).
        """
        n = p.shape[-1]
        const = jsp_special.gammaln(n * self.alpha) - n * jsp_special.gammaln(self.alpha)
        if self.alpha == 1.0:  # static: the kernel is 1
            return jnp.sum(jnp.zeros(p.shape[:-1]) + const)
        per_row = jnp.sum((self.alpha - 1.0) * jnp.log(p), axis=-1) + const
        return jnp.sum(per_row)


@deprecated(
    "0.6.0",
    "0.8.0",
    "LkjPrior(eta=1.0, scale=...) (a prior on the standard deviations, ST-76)",
    name="hsmmkit.model.params.CholeskyDiagPrior",
)
class CholeskyDiagPrior(eqx.Module):
    """Deprecated: a scalar prior on the **diagonal of `L`** of packed Cholesky factors `(..., M(M+1)/2)`.

    `L_ii = s_i sqrt(1 - R^2_{i|<i})` is a conditional standard deviation, not `s_i` (only `L_11 = s_1`): a
    "scale" prior on it shrinks correlations toward 0 in a variable-order-dependent way (ST-76). Use
    `LkjPrior(eta=1.0, scale=base)`, which puts `base` on the standard deviations.
    """

    base: LogNormalPrior | NormalPrior

    def log_prob(self, theta: Array) -> Array:
        """`base.log_prob` of the diagonal entries."""
        diag = jnp.asarray(lower_diag_mask(theta.shape[-1]))
        return self.base.log_prob(theta[..., diag])


@typechecked
def lkj_cholesky_log_prob(
    theta: Array, eta: float, scale: LogNormalPrior | NormalPrior | None = None
) -> Array:
    """Log-density in the free entries of `L` of `p(Sigma) = prod_i p_s(s_i) LKJ(C | eta)` (ST-76).

    `theta (..., M(M+1)/2)` packs lower-triangular covariance factors `L` (`Sigma = L L^T`); `s_i = |L_i|`
    (row norms) are the standard deviations and `L_C = diag(s)^-1 L` the Cholesky factor of the correlation
    matrix `C`. Row `i` (1-based) of `L` is `s_i (x_i, sqrt(1 - |x_i|^2))` in the free coordinates
    `x_i = L_C[i, :i-1]`, a map with Jacobian `s_i^(i-1) / L_C[i, i]`; the off-diagonal entries of `C` map to
    the `x` with Jacobian `prod_k L_C[k, k]^(M-k)` (Stan's `lkj_corr_cholesky`). Together:

        log p(L) = sum_i log p_s(s_i) + log LKJ(C | eta)
                   + sum_k (M - k + 1) log L_C[k, k] - sum_i (i - 1) log s_i

    so that the implied prior on `(s, C)` is exactly `p_s(s) LKJ(C | eta)`: uniform correlations at `eta = 1`,
    and a scale prior that acts on the standard deviations whatever the correlation. `scale=None` is a flat
    prior on `s` (improper). Summed over the leading axes.
    """
    from hsmmkit.model.dists import lkj_logpdf, unpack_lower

    m = round((math.sqrt(8 * theta.shape[-1] + 1) - 1) / 2)
    chol = unpack_lower(theta, m)  # (..., M, M)
    s = jnp.sqrt(jnp.sum(chol**2, axis=-1))  # (..., M) standard deviations
    corr_chol = chol / s[..., :, None]  # unit-norm rows: Cholesky factor of C
    flat = corr_chol.reshape(-1, m, m)
    lkj = jax.vmap(lambda c: lkj_logpdf(c, eta))(flat)  # density over C
    k = jnp.arange(1, m + 1, dtype=theta.dtype)
    log_diag = jnp.log(jnp.diagonal(flat, axis1=-2, axis2=-1))  # (B, M)
    to_free = jnp.sum((m - k + 1.0) * log_diag, axis=-1)  # C -> x and (s, x) -> L, the L_C[k, k] factors
    log_s = jnp.log(s).reshape(-1, m)
    to_l = -jnp.sum((k - 1.0) * log_s, axis=-1)  # (s, x) -> L, the s_i^(i-1) factors
    out = jnp.sum(lkj + to_free + to_l)
    if scale is not None:
        out = out + scale.log_prob(s)
    return out


class LkjPrior(eqx.Module):
    """`p_s(s) LKJ(C | eta)` on packed Cholesky covariance factors `(..., M(M+1)/2)` (ST-76).

    `eta` shapes the correlation matrix `C` (`eta = 1`: uniform); `scale` (optional) is a scalar prior on the
    standard deviations `s_i = sqrt(Sigma_ii)` (`None`: flat). The density is in the free entries of `L`, with
    the change-of-variables terms of `lkj_cholesky_log_prob`.
    """

    eta: float = eqx.field(static=True, default=1.0)
    scale: LogNormalPrior | NormalPrior | None = None

    def log_prob(self, theta: Array) -> Array:
        """`lkj_cholesky_log_prob(theta, eta, scale)`, summed over the leading axes."""
        return lkj_cholesky_log_prob(theta, self.eta, self.scale)


DEFAULT_COEF_PRIOR = NormalPrior(mean=0.0, sd=1.0)
"""Default coefficient prior (`coef_prior_sd = 1.0`), per overview Appendix A defaults."""
