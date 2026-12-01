"""The von Mises family passes the `hsmmkit.testing` family contract."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from hsmmkit.testing import family_contract
from hsmmkit.testing.family_contract import (  # noqa: F401
    FamilyCase,
    pytest_generate_tests,
    test_family_contract,
)
from scipy import stats

from hsmmkit_vonmises import VonMisesFamily


def _theta(key: jax.Array, n: int, m: int, k: int) -> dict[str, jax.Array]:
    del k
    k1, k2 = jax.random.split(key)
    return {
        "emission.mean": jax.random.uniform(k1, (n, m), minval=-1.5, maxval=1.5),
        "emission.kappa": 1.0 + 3.0 * jax.random.uniform(k2, (n, m)),
    }


def _data(key: jax.Array, t: int, m: int) -> tuple[jax.Array, jax.Array, None]:
    return jax.random.uniform(key, (t, m), minval=-3.0, maxval=3.0), jnp.ones((t,)), None


def _reference(y: jax.Array, dt: jax.Array, theta: dict[str, jax.Array], z: jax.Array | None) -> np.ndarray:
    del dt, z
    return stats.vonmises.logpdf(
        np.asarray(y)[:, None, :],
        np.asarray(theta["emission.kappa"])[None],
        np.asarray(theta["emission.mean"])[None],
    ).sum(-1)


family_contract.register_case(
    FamilyCase(
        name="vonmises",
        factory=VonMisesFamily,
        theta_factory=_theta,
        data_factory=_data,
        scipy_logpdf=_reference,
        clocks=("steps",),
    )
)
