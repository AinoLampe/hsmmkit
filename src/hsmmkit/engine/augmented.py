"""Augmented-posterior utilities: phase/memory marginals, expected remaining/elapsed steps (E4-T04).

Concept refs: §4.7.1, §5.4. All functions are pure and jittable (`Posterior` is a pytree; `spec` is
closed over/static). Regime-conditional expectations return 0 (not NaN) where a regime has no
posterior mass; the expected remaining steps of an absorbing regime are `+inf` (ST-75).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from hsmmkit.utils.errors import ConfigError
from hsmmkit.utils.typing import Array

if TYPE_CHECKING:
    from hsmmkit.engine.base import Posterior
    from hsmmkit.model.params import Params
    from hsmmkit.model.spec import ModelSpec
    from hsmmkit.statespace.index import StateSpace


def collapse_to_regimes(x: Array, collapse: Array) -> Array:
    """`(T, S) @ C (S, N) -> (T, N)`: sum a per-state quantity over each regime's states."""
    return x @ collapse


def phase_marginals(post: Posterior) -> Array:
    """`(T, N, r_max)`: smoothed mass per `(regime, phase)`, summed over memory; zero for `phase > r_i`."""
    index = post.index
    n_regimes = index.collapse.shape[1]
    max_phase = _max_phase(index.phase_of)
    regime_one_hot = jax.nn.one_hot(index.regime_of, n_regimes)  # (S, N)
    phase_one_hot = jax.nn.one_hot(index.phase_of - 1, max_phase)  # (S, r_max)
    indicator = regime_one_hot[:, :, None] * phase_one_hot[:, None, :]  # (S, N, r_max)
    return jnp.einsum("ts,snp->tnp", post.smoothed, indicator)


def _max_phase(phase_of: Array) -> int:
    """Static `r_max`; `Posterior.index` is pytree aux data, so `phase_of` is concrete even under jit."""
    return int(np.max(np.asarray(phase_of)))


def memory_marginals(post: Posterior) -> Array:
    """`(T, R)` smoothed mass per memory-tuple row (order >= 2), else `(T, 1)` (all mass)."""
    index = post.index
    if index.order < 2:
        return jnp.sum(post.smoothed, axis=-1, keepdims=True)
    n_rows = index.n_states * (index.n_states - 1) ** (index.order - 1)
    row_one_hot = jax.nn.one_hot(index.row_of_state, n_rows)  # (S, R)
    return post.smoothed @ row_one_hot


def phase_steps_row(
    probs: Array,
    spec: ModelSpec,
    space: StateSpace,
    theta: Params,
    dt_t: Array,
    z_d_t: Array | None,
    *,
    elapsed: bool = False,
) -> Array:
    """`(N,)` regime-conditional phase expectation of one step from a state distribution `probs (S,)`.

    Remaining (`elapsed=False`, ST-75): in phase `c` of `r_i` the segment still occupies
    `(r_i - c + 1) / a_s` steps **counting the current one** (each remaining phase lasts `1 / a_s` steps
    in expectation), with `a_s` the per-state advance probability of `A_t`
    (`statespace.transitions.state_advance_prob`, absorbing regimes `0`). A regime with an absorbing state
    in its support (`a_s == 0`), and every absorbing regime whatever its mass, gives `+inf`: it is never left.
    A non-absorbing regime without mass gives `0`.

    Elapsed (`elapsed=True`): the lower bound `(c - 1) / a_s`; absorbing states stay in phase 1 and give `0`.
    """
    from hsmmkit.statespace.transitions import state_advance_prob

    index = space.index
    r = jnp.asarray([spec.duration.n_phases(i) for i in range(spec.n_states)])
    phase = index.phase_of
    steps = (phase - 1) if elapsed else (r[index.regime_of] - phase + 1)  # (S,)
    a = state_advance_prob(spec, space, theta, dt_t, z_d_t)  # (S,)
    moves = a > 0
    a_safe = jnp.where(moves, a, 1.0)  # double-where: a == 0 must not poison gradients
    per_state = jnp.where(moves, steps.astype(probs.dtype) / a_safe, 0.0)
    mass = probs @ index.collapse  # (N,)
    safe_mass = jnp.where(mass > 0, mass, 1.0)
    weighted = ((probs * per_state) @ index.collapse) / safe_mass
    finite = jnp.where(mass > 0, weighted, 0.0)
    if elapsed:
        return finite
    stuck_mass = (probs * jnp.where(moves, 0.0, 1.0)) @ index.collapse  # mass on states that never move on
    never_left = (stuck_mass > 0) | _absorbing_regimes(spec)
    return jnp.where(never_left, jnp.inf, finite)


def _absorbing_regimes(spec: ModelSpec) -> Array:
    """`(N,)` bool: the absorbing regimes of `spec`'s topology (E12-T03)."""
    topology = getattr(spec.transition, "topology", None)
    absorbing = () if topology is None else topology.absorbing
    return jnp.asarray(np.isin(np.arange(spec.n_states), absorbing))


def _phase_expectation(
    post: Posterior,
    spec: ModelSpec,
    theta: Params,
    dt: Array,
    z_d: Array | None,
    space: StateSpace | None,
    elapsed: bool,
) -> Array:
    if space is None:  # memoized, without the per-build order warning
        from hsmmkit.statespace.builders import _build_expanded_cached

        space = _build_expanded_cached(spec)
    if post.smoothed.shape[-1] != space.n_expanded:
        raise ConfigError(
            f"the posterior has {post.smoothed.shape[-1]} states, the expanded space {space.n_expanded}",
            path="posterior.smoothed",
        )

    def row(p: Array, dt_t: Array, z_t: Array | None) -> Array:
        return phase_steps_row(p, spec, space, theta, dt_t, z_t, elapsed=elapsed)

    if z_d is None:
        out: Array = jax.vmap(lambda p, d: row(p, d, None))(post.smoothed, dt)
        return out
    out = jax.vmap(row)(post.smoothed, dt, z_d)
    return out


def _residual_steps(log_pmf: Array) -> Array:
    """`(..., D)` table `E[d - e + 1 | d >= e]` at `[..., e - 1]` for a sojourn pmf over `d = 1..D`.

    `sum_{d >= e} (d - e + 1) p(d) = sum_{k >= e} S(k)` with `S(k) = P(d >= k)`: two reverse cumulative sums
    in linear space (a reverse `cumlogsumexp` has NaN gradients once two cells are `-inf`, e.g. a shifted
    NB with `r >= 3`). Elapsed values the pmf cannot reach (`S(e) = 0`) give `0`.
    """
    p = jnp.exp(log_pmf)
    surv = jnp.flip(jnp.cumsum(jnp.flip(p, axis=-1), axis=-1), axis=-1)
    num = jnp.flip(jnp.cumsum(jnp.flip(surv, axis=-1), axis=-1), axis=-1)
    ok = surv > 0
    return jnp.where(ok, num / jnp.where(ok, surv, 1.0), 0.0)


def _explicit_remaining(
    post: Posterior, spec: ModelSpec, theta: Params, z_d: Array | None, nominal_dt: float | None
) -> Array:
    """`(T, N)` remaining steps (current step included) from the `(regime, elapsed)` posterior."""
    n, d_max = spec.n_states, spec.d_max
    t_len = post.smoothed.shape[0]
    if post.smoothed.shape[-1] != n * d_max:
        raise ConfigError(
            "expected remaining steps need the full (regime, elapsed) posterior: run the explicit engine "
            "without chunk_size",
            path="posterior.smoothed",
        )
    if nominal_dt is None:
        raise TypeError("expected_remaining_steps of an explicit-engine posterior needs nominal_dt=")
    from hsmmkit.engine.explicit_duration import left_censor_log_pmf, sojourn_log_pmf

    probs = post.smoothed.reshape(t_len, n, d_max)
    log_pmf = sojourn_log_pmf(spec, theta, z_d, nominal_dt)  # the engine's own table
    if spec.left_censored:  # the first segment is already running: residual-life pmf, as in the engine
        log_pmf, _ = left_censor_log_pmf(log_pmf, t_len)
    if log_pmf.ndim == 2:
        table = _residual_steps(log_pmf)[None]  # (1, N, D)
    else:
        # entry-time link: a segment with `e` steps elapsed at `t` uses the pmf of its start t - e + 1
        per_start = _residual_steps(log_pmf)
        e = jnp.arange(1, d_max + 1)
        start = jnp.clip(jnp.arange(t_len)[:, None] - e[None, :] + 1, 0, t_len - 1)  # (T, D)
        table = per_start[start[:, None, :], jnp.arange(n)[None, :, None], (e - 1)[None, None, :]]
    mass = jnp.sum(probs, axis=-1)
    safe_mass = jnp.where(mass > 0, mass, 1.0)
    finite = jnp.where(mass > 0, jnp.sum(probs * table, axis=-1) / safe_mass, 0.0)
    return jnp.where(_absorbing_regimes(spec)[None, :], jnp.inf, finite)


def expected_remaining_steps(
    post: Posterior,
    spec: ModelSpec,
    theta: Params,
    dt: Array,
    z_d: Array | None = None,
    *,
    space: StateSpace | None = None,
    nominal_dt: float | None = None,
) -> Array:
    """`(T, N)`: expected number of steps the current segment of regime `i` still occupies, step `t` included.

    Definition (ST-75): with `K` the steps from `t` up to and including the segment's last step,
    `E[K | regime i at t]` under `post.smoothed` (pass a posterior whose `smoothed` holds filtered
    probabilities for the online quantity). At a regime's entry this is its mean sojourn; the number of
    *future* steps after `t` is one less. For a geometric duration with exit probability `a` it is `1 / a`.

    * expanded engine: in phase `c` of `r_i`, `(r_i - c + 1) / a_s`, with the per-state advance probability
      of `A_t` (constant-rate approximation at the step's own `a_s(t)`; `space` defaults to
      `build_expanded(spec)`). Generator mode uses `1 - exp(-lambda dt)`, not `1 - expm(Q dt)_ss`.
    * explicit engine: `E[d - e + 1 | d >= e]` from the sojourn pmf the engine uses (`sojourn_log_pmf`: at the
      segment's start with duration covariates; with `left_censored` the first segment's residual-life pmf),
      for elapsed `e`; needs the full `(T, N * D_max)` posterior and `nominal_dt`. Supervision masks
      (labels, boundaries) are not folded into the table.

    Absorbing regimes (E12-T03) are never left: their value is `+inf`, as is every regime whose posterior
    puts mass on a state that cannot advance. A non-absorbing regime without posterior mass gives `0`.
    The value conditions on the phase (elapsed time) only: for filtered probabilities and a constant advance
    probability (no duration covariates, regular `dt`) it is exact, and the two engines agree; on smoothed
    probabilities it is an approximation, since future observations also inform the end of the segment.
    """
    if post.engine == "explicit":
        return _explicit_remaining(post, spec, theta, z_d, nominal_dt)
    return _phase_expectation(post, spec, theta, dt, z_d, space, elapsed=False)


def expected_elapsed_steps(
    post: Posterior,
    spec: ModelSpec,
    theta: Params,
    dt: Array,
    z_d: Array | None = None,
    *,
    space: StateSpace | None = None,
) -> Array:
    """`(T, N)`: phase-based **lower bound** on the elapsed steps in the current regime.

    `(c - 1) / a_i(t)` for phase `c` (the time already spent in earlier phases; time spent inside
    phase `c` itself is not counted), conditional on regime `i`. Exact elapsed-duration posteriors
    come from the explicit-duration engine (`Posterior.elapsed_posterior`, E4-T06a): a run-length
    recursion on regime marginals is not exact for an HSMM.
    """
    return _phase_expectation(post, spec, theta, dt, z_d, space, elapsed=True)
