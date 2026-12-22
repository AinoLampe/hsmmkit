"""Gamma-distributed sojourn on a regular grid (E3-T04): `shape`, `scale` in clock units."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import jax.numpy as jnp
from jax.scipy import special as jsp_special

from hsmmkit.model.dists import _gamma_cdf
from hsmmkit.model.duration.base import Params
from hsmmkit.model.duration.explicit import ExplicitDurationBase, ParamDef, grid_log_pmf
from hsmmkit.plugins import register
from hsmmkit.utils.typing import Array

_INIT_SHAPE = 2.0


@register("duration", "gamma")
@dataclass(frozen=True)
class GammaDuration(ExplicitDurationBase):
    """`x ~ Gamma(shape_i, scale_i)`, `d = ceil(x / dt)`; `E[x] = shape * scale`, `E[d] ~ E[x] / dt + 1/2`.

    Entry-time link: `log scale_i = log scale_i^0 + c_i . z_entry`.
    """

    name: str = "gamma"
    param_defs: ClassVar[tuple[ParamDef, ...]] = (
        ("shape", "positive", _INIT_SHAPE),
        ("scale", "positive", 0.1),
    )
    primary: ClassVar[str] = "scale"

    def _scale(self, theta: Params, adj: Array | None) -> Array:
        scale = theta["duration.scale"]
        return scale if adj is None else scale * jnp.exp(adj)

    def _log_pmf_one(self, theta: Params, adj: Array | None, d_max: int, dt: float) -> Array:
        shape, scale = theta["duration.shape"][:, None], self._scale(theta, adj)[:, None]
        return grid_log_pmf(lambda x: _gamma_cdf(x[None, :], shape, scale), dt, d_max)

    def _tail_one(self, theta: Params, adj: Array | None, d_max: int, dt: float) -> Array:
        return 1.0 - _gamma_cdf(d_max * dt, theta["duration.shape"], self._scale(theta, adj))

    def _excess_mean(self, theta: Params, a: float) -> Array:
        """`E[(x - a)^+] = k s Q(k + 1, a / s) - a Q(k, a / s)`.

        `Q` is the regularized upper incomplete gamma function.
        """
        k, s = theta["duration.shape"], theta["duration.scale"]
        return k * s * jsp_special.gammaincc(k + 1.0, a / s) - a * jsp_special.gammaincc(k, a / s)

    def _init_continuous(self, mean: Array) -> Params:
        """`shape = 2`, `scale = mean / 2`."""
        return {"duration.shape": jnp.full_like(mean, _INIT_SHAPE), "duration.scale": mean / _INIT_SHAPE}

    def _rescale(self, theta: Params, ratio: Array) -> Params:
        return {**theta, "duration.scale": theta["duration.scale"] * ratio}
