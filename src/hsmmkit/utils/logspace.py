"""Log-space cumulative sums with NaN-safe gradients (ST-78).

`jax.lax.cumlogsumexp` differentiates through `logaddexp(-inf, -inf)`: once its input holds two or more
`-inf` entries (a shifted negative binomial with `r >= 3`, an absorbing row, a masked or nonparametric zero)
the gradient is NaN at every position, even where the output is finite.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from hsmmkit.utils.typing import Array


@partial(jax.custom_jvp, nondiff_argnums=(1,))
def _reverse_cumlogsumexp(x: Array, axis: int) -> Array:
    return jax.lax.cumlogsumexp(x, axis=axis, reverse=True)


@_reverse_cumlogsumexp.defjvp
def _reverse_cumlogsumexp_jvp(
    axis: int, primals: tuple[Array], tangents: tuple[Array]
) -> tuple[Array, Array]:
    (x,), (dx,) = primals, tangents
    out = _reverse_cumlogsumexp(x, axis)
    xs = jnp.moveaxis(x, axis, 0)
    ys = jnp.moveaxis(out, axis, 0)
    after = jnp.concatenate([ys[1:], jnp.full_like(ys[:1], -jnp.inf)], axis=0)  # out[k + 1]

    def share(part: Array) -> Array:
        # `exp(part - out)`: the share of `part` in the sum at `k`; 0 where `part` is `-inf` (double where)
        dead = jnp.isneginf(part)
        return jnp.where(dead, 0.0, jnp.exp(jnp.where(dead, 0.0, part) - jnp.where(dead, 0.0, ys)))

    # d out[k] = w[k] dx[k] + q[k] d out[k + 1]: exact (no common scale that the deep tail could underflow)
    def body(carry: Array, s_in: tuple[Array, Array, Array]) -> tuple[Array, Array]:
        w_k, q_k, dx_k = s_in
        d_out = w_k * dx_k + q_k * carry
        return d_out, d_out

    steps = (share(xs), share(after), jnp.moveaxis(dx, axis, 0))
    _, d_out = jax.lax.scan(body, jnp.zeros_like(steps[2][0]), steps, reverse=True)
    return out, jnp.moveaxis(d_out, 0, axis)


def reverse_log_cumsum(x: Array, axis: int) -> Array:
    """`out[k] = log sum_{i >= k} exp(x[i])` along `axis`, with finite gradients.

    The values are those of `jax.lax.cumlogsumexp(x, axis=axis, reverse=True)`, bitwise; only the derivative
    differs. A position with an empty sum (`out = -inf`) has a zero gradient.
    """
    return _reverse_cumlogsumexp(x, axis % x.ndim)
