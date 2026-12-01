"""Von Mises emission: independent circular series, `y ~ VonMises(mean_i, kappa_i)` per regime `i`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from hsmmkit.model.emission.base import BaseEmission
from hsmmkit.model.params.spec import ParamSpec
from hsmmkit.utils.errors import ConfigError


def _spec(name: str, cfg: Any, n_states: int, n_series: int, domain: str, default: float) -> ParamSpec:  # noqa: ANN401
    """A `(N, M)` spec from a `ParamCfg` (`values` for fixed, `init` for free; scalars or per-state lists)."""

    def grid(raw: Any) -> np.ndarray | None:  # noqa: ANN401
        if raw is None:
            return None
        arr = np.asarray(raw, dtype=np.float64)
        arr = np.full(n_states, float(arr)) if arr.ndim == 0 else arr
        if arr.shape != (n_states,):
            raise ConfigError(f"expected {n_states} per-state values, got shape {arr.shape}", path=name)
        return np.tile(arr[:, None], (1, n_series))

    init = grid(cfg.init)
    if init is None and cfg.mode != "fixed":
        init = np.full((n_states, n_series), default)
    return ParamSpec(
        name=name,
        shape=(n_states, n_series),
        domain=domain,  # type: ignore[arg-type]
        mode=cfg.mode,
        value=grid(cfg.values),
        init=init,
        bounds=cfg.bounds,
    )


def _rejection_sample(key: jax.Array, mu: jax.Array, kappa: jax.Array) -> jax.Array:
    """One draw by rejection: uniform proposals on `(-pi, pi]`, accepted with prob `exp(kappa (cos - 1))`."""

    def cond(state: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
        return ~state[2]

    def body(state: tuple[jax.Array, jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array, jax.Array]:
        k, _, _ = state
        k, k_prop, k_acc = jax.random.split(k, 3)
        prop = jax.random.uniform(k_prop, minval=-jnp.pi, maxval=jnp.pi)
        accept = jnp.log(jax.random.uniform(k_acc)) <= kappa * (jnp.cos(prop) - 1.0)
        return k, prop, accept

    _, prop, _ = jax.lax.while_loop(cond, body, (key, jnp.zeros(()), jnp.zeros((), dtype=bool)))
    wrapped = mu + prop
    return (wrapped + jnp.pi) % (2.0 * jnp.pi) - jnp.pi


@dataclass(frozen=True)
class VonMisesFamily(BaseEmission):
    """`log f(y) = kappa cos(y - mean) - log(2 pi I0(kappa))`, summed over the series."""

    name: str = "vonmises"
    native_time: Literal["continuous", "discrete"] = "discrete"
    support: Literal["real", "count", "binary", "categorical"] = "real"
    scale_by_dt: bool = False

    @classmethod
    def from_config(
        cls,
        cfg: Any,
        n_states: int,
        n_series: int,
        cov_names: tuple[str, ...],  # noqa: ANN401
    ) -> tuple[VonMisesFamily, tuple[ParamSpec, ...]]:
        """Build from `model.emission` (params `mean` and `kappa`; no covariates)."""
        del cov_names
        for key in ("mean", "kappa"):
            if key not in cfg.params:
                raise ConfigError(f"vonmises requires params.{key}", path=f"model.emission.params.{key}")
        specs = (
            _spec("emission.mean", cfg.params["mean"], n_states, n_series, "real", 0.0),
            _spec("emission.kappa", cfg.params["kappa"], n_states, n_series, "positive", 2.0),
        )
        return cls(), specs

    def param_specs(self, n_states: int, n_series: int, cov_names: tuple[str, ...]) -> tuple[ParamSpec, ...]:
        """Default specs: free `mean = 0`, free `kappa = 2`."""
        del cov_names
        shape = (n_states, n_series)
        return (
            ParamSpec("emission.mean", shape, "real", "free", init=np.zeros(shape)),
            ParamSpec("emission.kappa", shape, "positive", "free", init=np.full(shape, 2.0)),
        )

    def log_prob(self, y: Any, dt: Any, theta: dict[str, Any], z: Any) -> Any:  # noqa: ANN401
        """`(T, N)` log-density of `y (T, M)` under every regime."""
        del dt, z
        mu, kappa = theta["emission.mean"][None], theta["emission.kappa"][None]  # (1, N, M)
        log_i0 = jnp.log(jax.scipy.special.i0e(kappa)) + kappa
        per_series = kappa * jnp.cos(y[:, None, :] - mu) - jnp.log(2.0 * jnp.pi) - log_i0
        return jnp.sum(per_series, axis=-1)

    def sample(self, key: Any, regime: Any, dt: Any, theta: dict[str, Any], z: Any) -> Any:  # noqa: ANN401
        """One observation `(M,)` of `regime` (angles in `(-pi, pi]`)."""
        del dt, z
        mu, kappa = theta["emission.mean"][regime], theta["emission.kappa"][regime]
        keys = jax.random.split(key, mu.size).reshape(mu.shape)  # one key per drawn angle
        draw = _rejection_sample
        for _ in range(mu.ndim):
            draw = jax.vmap(draw)
        return draw(keys, mu, kappa)

    def default_sort_name(self, theta: dict[str, Any]) -> str | None:  # noqa: ANN401
        """The parameter that orders the regimes when nothing else fixes the labelling (a `scale` stand-in)."""
        del theta
        return "emission.kappa"

    def init_carry(self) -> object:
        """No in-scan memory."""
        return None

    def step_carry(self, carry: object, y_t: Any, theta: dict[str, Any]) -> object:  # noqa: ANN401
        """No in-scan memory."""
        del y_t, theta
        return carry
