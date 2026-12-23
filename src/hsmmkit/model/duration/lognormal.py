"""Log-normal sojourn on a regular grid (E3-T04): `mu_log` (log of clock units), `sd_log`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import jax.numpy as jnp
from jax.scipy import special as jsp_special

from hsmmkit.model.dists import _lognormal_cdf
from hsmmkit.model.duration.base import Params
from hsmmkit.model.duration.explicit import ExplicitDurationBase, ParamDef, grid_log_pmf
from hsmmkit.plugins import register
from hsmmkit.utils.typing import Array

_INIT_SD_LOG = 0.5


@register("duration", "lognormal")
@dataclass(frozen=True)
class LogNormalDuration(ExplicitDurationBase):
    """`log x ~ N(mu_log_i, sd_log_i^2)`, `d = ceil(x / dt)`.

    `E[x] = exp(mu_log + sd_log^2 / 2)` and `E[d] ~ E[x] / dt + 1/2`.

    Entry-time link: `mu_log_i = mu_log_i^0 + c_i . z_entry`.
    """

    name: str = "lognormal"
    param_defs: ClassVar[tuple[ParamDef, ...]] = (
        ("mu_log", "real", 0.0),
        ("sd_log", "positive", _INIT_SD_LOG),
    )
    primary: ClassVar[str] = "mu_log"

    def _mu(self, theta: Params, adj: Array | None) -> Array:
        mu = theta["duration.mu_log"]
        return mu if adj is None else mu + adj

    def _log_pmf_one(self, theta: Params, adj: Array | None, d_max: int, dt: float) -> Array:
        mu, sd = self._mu(theta, adj)[:, None], theta["duration.sd_log"][:, None]
        return grid_log_pmf(lambda x: _lognormal_cdf(x[None, :], mu, sd), dt, d_max)

    def _tail_one(self, theta: Params, adj: Array | None, d_max: int, dt: float) -> Array:
        return 1.0 - _lognormal_cdf(d_max * dt, self._mu(theta, adj), theta["duration.sd_log"])

    def _excess_mean(self, theta: Params, a: float) -> Array:
        """`E[(x - a)^+] = e^(mu + sd^2/2) Phi((mu + sd^2 - log a) / sd) - a Phi((mu - log a) / sd)`."""
        mu, sd = theta["duration.mu_log"], theta["duration.sd_log"]
        log_a = jnp.log(a)
        return jnp.exp(mu + 0.5 * sd**2) * jsp_special.ndtr((mu + sd**2 - log_a) / sd) - a * jsp_special.ndtr(
            (mu - log_a) / sd
        )

    def _init_continuous(self, mean: Array) -> Params:
        """`sd_log = 0.5`, `mu_log = log(mean) - sd_log^2 / 2`."""
        return {
            "duration.mu_log": jnp.log(mean) - 0.5 * _INIT_SD_LOG**2,
            "duration.sd_log": jnp.full_like(mean, _INIT_SD_LOG),
        }

    def _rescale(self, theta: Params, ratio: Array) -> Params:
        return {**theta, "duration.mu_log": theta["duration.mu_log"] + jnp.log(ratio)}
