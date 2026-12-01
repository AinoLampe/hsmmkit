"""Online EM (Cappe & Moulines 2009) for the expanded-engine `OnlineFilter` (E15-T05, ADR-0026).

The recursion keeps running expected complete-data statistics `rho_t(s) in R^K` conditional on the current
expanded state `s`:

    phi_t(i | j) = alpha_{t-1}(i) A_ij / sum_i' alpha_{t-1}(i') A_i'j      (backward kernel of the filter)
    rho_t(j)     = sum_i phi_t(i | j) [(1 - g_t) rho_{t-1}(i) + g_t s(i, j, y_t)]
    S_t          = sum_j alpha_t(j) rho_t(j),     g_t = t^-kappa,  g_1 = 1

`K = 3 R_rate + R N + K_f`: the statistics of `engine.estep.ExpandedEStats` (stay, advance, occupancy per
duration-rate row and the jump counts per jump row and target regime) and the flattened sufficient statistics
of the emission family (`sufficient_stats` with one-hot regime weights; they are linear in the weights).
With `kappa = 1`, fixed parameters and the totals `t S_t` the recursion reproduces the offline E-step exactly;
after the burn-in the parameters are re-estimated with the batch M-step functions (`estimation.mstep`) every
`update_every` observations. Components without a closed-form M-step (or not listed in `components`) keep
their fitted values.

The step is part of the filter's jitted body (`online.filter._step_fn`): the parameters live in
`EMState.theta` and replace the fit's parameters, so streaming one row at a time, `update_many` and a save /
load round trip give bitwise equal states.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from hsmmkit.engine.estep import ExpandedEStats
from hsmmkit.estimation.mstep import NoClosedFormError, apply_modes, phase_mstep, transition_mstep
from hsmmkit.utils.errors import ConfigError

if TYPE_CHECKING:
    from hsmmkit.model.params import Params
    from hsmmkit.model.spec import ModelSpec
    from hsmmkit.statespace.index import StateSpace
    from hsmmkit.utils.typing import Array

__all__ = ["COMPONENTS", "EMState", "OnlineEM"]

COMPONENTS = ("emission", "duration", "transition")


@dataclass(frozen=True)
class EMState:
    """The online-EM part of an `OnlineState` (a pytree).

    Attributes:
        theta: the current constrained parameters (the fit's, then updated).
        rho: `(S, K)` running conditional statistics.
        n_updates: `()` int64 number of M-steps taken.
        nominal_dt: `()` the step the duration M-step converts rates with.
    """

    theta: Params
    rho: Array
    n_updates: Array
    nominal_dt: Array


jax.tree_util.register_pytree_node(
    EMState,
    lambda s: ((s.theta, s.rho, s.n_updates, s.nominal_dt), None),
    lambda _, c: EMState(*c),
)


class OnlineEM:
    """Static structure and the jittable update of the online-EM recursion for one model.

    Args:
        spec: the model structure (`engine: expanded`, segment memory).
        space: `build_expanded(spec)`.
        kappa: step-size exponent, `g_t = t^-kappa`, in `(0.5, 1]`.
        burn_in: observations with the parameters held fixed before the first M-step.
        update_every: M-step every this many observations after the burn-in.
        components: which of `emission`, `duration`, `transition` are updated (the others stay fixed).

    Components without a closed-form M-step are dropped with a warning that lists them.
    """

    def __init__(
        self,
        spec: ModelSpec,
        space: StateSpace,
        *,
        kappa: float,
        burn_in: int,
        update_every: int,
        components: Sequence[str] = COMPONENTS,
    ) -> None:
        """Build the static index arrays and probe which components can be updated."""
        if not 0.5 < kappa <= 1.0:
            raise ConfigError(f"kappa must be in (0.5, 1], got {kappa}", path="online.em.kappa")
        if burn_in < 1 or update_every < 1:
            raise ConfigError("burn_in and update_every must be >= 1", path="online.em")
        unknown = [c for c in components if c not in COMPONENTS]
        if unknown:
            raise ConfigError(
                f"unknown components {unknown}; available: {list(COMPONENTS)}", path="online.em.components"
            )
        self.spec, self.space = spec, space
        self.kappa, self.burn_in, self.update_every = float(kappa), int(burn_in), int(update_every)
        n, s_n = spec.n_states, space.n_expanded
        self.n_regimes, self.n_expanded = n, s_n
        n_rate = space.n_rates
        n_row = int(space.entry_state_of.shape[0])
        self._n_rate, self._n_row = n_rate, n_row
        self.k_trans = 3 * n_rate + n_row * n
        rate_of = np.asarray(space.rate_index_of)
        row_of = np.asarray(space.index.row_of_state)
        last = np.asarray(space.is_last_phase)
        exits = np.asarray(space.exit_targets)
        a = np.full((s_n, s_n), self.k_trans, dtype=np.int64)  # stay / advance column (dummy = k_trans)
        b = np.full((s_n, s_n), self.k_trans, dtype=np.int64)  # occupancy column
        c = np.full((s_n, s_n), self.k_trans, dtype=np.int64)  # jump column
        for i in range(s_n):
            for j in range(s_n):
                a[i, j] = rate_of[i] if i == j else n_rate + rate_of[i]
                b[i, j] = 2 * n_rate + rate_of[i]
            if last[i]:
                for reg in range(n):
                    j = int(exits[i, reg])
                    if j >= 0:
                        c[i, j] = 3 * n_rate + int(row_of[i]) * n + reg
        self._cols = tuple(jnp.asarray(x) for x in (a, b, c))
        self._regime_of = jnp.asarray(np.asarray(space.index.regime_of))
        self.active, dropped = self._probe(components)
        if dropped:
            warnings.warn(
                "online EM keeps these components at their fitted values (no closed-form M-step): "
                + ", ".join(dropped),
                UserWarning,
                stacklevel=3,
            )
        # family statistics: flatten the pytree once to fix its layout
        probe = self._family_pytree(jnp.zeros((1, spec.n_series)), jnp.ones(1), jnp.ones((1, n)), None)
        flat, self._unravel = ravel_pytree(probe)
        self.k_family = int(flat.shape[0]) if "emission" in self.active else 0
        self.k_total = self.k_trans + self.k_family

    # -- structure ---------------------------------------------------------------------------

    def _family_pytree(self, y: Array, dt: Array, gamma: Array, z: Array | None) -> Any:  # noqa: ANN401
        suff = self.spec.emission.sufficient_stats(y, dt, gamma, z)
        return suff if suff else {}

    def _probe(self, components: Sequence[str]) -> tuple[tuple[str, ...], list[str]]:
        spec = self.spec
        active: list[str] = []
        dropped: list[str] = []
        n = spec.n_states
        if "emission" in components:
            suff = spec.emission.sufficient_stats(
                jnp.zeros((1, spec.n_series)), jnp.ones(1), jnp.ones((1, n)), None
            )
            if suff and hasattr(spec.emission, "m_step"):
                try:
                    ok = spec.emission.m_step(suff) is not None
                except Exception:  # a family that cannot even probe has no closed form
                    ok = False
            else:
                ok = False
            (active if ok else dropped).append(
                "emission" if ok else f"emission ({type(spec.emission).__name__})"
            )
        if "duration" in components:
            fam = spec.duration
            ok = getattr(fam, "from_advance_prob", None) is not None and not getattr(fam, "cov_idx", None)
            (active if ok else dropped).append("duration" if ok else f"duration ({type(fam).__name__})")
        if "transition" in components:
            trans = spec.transition
            ok = not getattr(trans, "cov_idx", ())
            names = {s.name for s in spec.param_specs}
            ok = ok and "transition.b" not in names
            (active if ok else dropped).append("transition" if ok else f"transition ({type(trans).__name__})")
        return tuple(active), dropped

    # -- state ---------------------------------------------------------------------------------

    def init_state(self, theta: Params, nominal_dt: float) -> EMState:
        """The state before the first observation: the parameters, zero statistics."""
        return EMState(
            theta={k: jnp.asarray(v) for k, v in theta.items()},
            rho=jnp.zeros((self.n_expanded, self.k_total)),
            n_updates=jnp.zeros((), dtype=jnp.int64),
            nominal_dt=jnp.asarray(nominal_dt, dtype=jnp.float64),
        )

    # -- the recursion ---------------------------------------------------------------------------

    def _family_rows(self, y: Array, dt: Array, z_e: Array, observed: Array) -> Array:
        """`(N, K_f)`: the flattened family statistics of one observation for each one-hot regime weight."""
        if self.k_family == 0:
            return jnp.zeros((self.n_regimes, 0))
        eye = jnp.eye(self.n_regimes)
        z = z_e[None, :] if z_e.shape[0] > 0 else None

        def one(g: Array) -> Array:
            suff = self._family_pytree(y[None, :], dt[None], (g * observed)[None, :], z)
            return ravel_pytree(suff)[0]

        return jax.vmap(one)(eye)

    def update(
        self,
        em: EMState,
        theta: Params,
        log_alpha_prev: Array,
        log_alpha: Array,
        t_prev: Array,
        y: Array,
        dt: Array,
        z_pi: Array,
        z_d: Array,
        z_e: Array,
    ) -> EMState:
        """One observation: `rho` from the backward kernel of this step, then the M-step when due.

        `theta` are the parameters the filter step just used (`em.theta`); `t_prev` the number of observations
        before this one.
        """
        mask = ~jnp.isnan(y)
        y_safe = jnp.where(mask, y, 0.0)
        observed = jnp.all(mask).astype(y.dtype)
        fam = self._family_rows(y_safe, dt, z_e, observed)  # (N, K_f)
        fam_s = fam[self._regime_of]  # (S, K_f)
        first = t_prev == 0
        a_t, _ = self.space.transition_fn(theta, z_pi, z_d, dt)  # (S, S) probabilities
        alpha_prev = jax.nn.softmax(log_alpha_prev)
        joint = alpha_prev[:, None] * a_t
        pred = jnp.sum(joint, axis=0)
        phi = joint / jnp.where(pred > 0, pred, 1.0)[None, :]  # phi[i, j] = phi(i | j)
        t = (t_prev + 1).astype(y.dtype)
        gamma = jnp.where(first, 1.0, t**-self.kappa)
        cols_a, cols_b, cols_c = self._cols
        jj = jnp.broadcast_to(jnp.arange(self.n_expanded)[None, :], phi.shape)
        trans = jnp.zeros((self.n_expanded, self.k_trans + 1))
        for cols in (cols_a, cols_b, cols_c):
            trans = trans.at[jj, cols].add(phi)
        new_stat = jnp.concatenate([trans[:, : self.k_trans], fam_s], axis=1)
        mixed = (1.0 - gamma) * (phi.T @ em.rho) + gamma * new_stat
        rho_first = jnp.concatenate([jnp.zeros((self.n_expanded, self.k_trans)), fam_s], axis=1)
        rho = jnp.where(first, rho_first, mixed)
        stats_t = self.totals(rho, log_alpha, t)
        due = ((t_prev + 1) >= self.burn_in) & (((t_prev + 1) - self.burn_in) % self.update_every == 0)
        new_theta = jax.lax.cond(due, lambda: self._mstep(theta, stats_t, em.nominal_dt), lambda: dict(theta))
        n_upd = em.n_updates + due.astype(em.n_updates.dtype)
        return EMState(new_theta, rho, n_upd, em.nominal_dt)

    def totals(self, rho: Array, log_alpha: Array, t: Array) -> Array:
        """`(K,)` totals `t S_t = t sum_j alpha_t(j) rho_t(j)` (the offline E-step sums at `kappa = 1`)."""
        return jax.nn.softmax(log_alpha) @ rho * t

    def split(self, totals: Array) -> dict[str, Array]:
        """Named parts of `totals`: `stay`, `advance`, `occupancy` `(R_rate,)`, `jump (R, N)`, `family`."""
        r, nr, n = self._n_rate, self._n_row, self.n_regimes
        return {
            "stay": totals[:r],
            "advance": totals[r : 2 * r],
            "occupancy": totals[2 * r : 3 * r],
            "jump": totals[3 * r : 3 * r + nr * n].reshape(nr, n),
            "family": totals[self.k_trans :],
        }

    def _mstep(self, theta: Params, totals: Array, nominal_dt: Array) -> Params:
        """The batch M-step functions applied to the running totals (components not `active` stay fixed)."""
        spec, n = self.spec, self.n_regimes
        r, nr = self._n_rate, self._n_row
        stay, adv, occ = totals[:r], totals[r : 2 * r], totals[2 * r : 3 * r]
        jump = totals[3 * r : 3 * r + nr * n].reshape(nr, n)
        stats = ExpandedEStats(
            loglik=jnp.zeros(1),
            gamma_regime=jnp.zeros((1, 1, n)),
            gamma1=jnp.zeros((1, self.n_expanded)),
            stay=stay,
            advance=adv,
            occupancy=occ,
            jump=jump,
        )
        new = dict(theta)
        shapes = {s.name: tuple(s.shape) for s in spec.param_specs}
        if "emission" in self.active:
            update = spec.emission.m_step(self._unravel(totals[self.k_trans :]))
            for name, value in (update or {}).items():
                new[name] = (
                    jnp.reshape(value, shapes.get(name, jnp.shape(theta[name]))) if name in theta else value
                )
        try:
            if "duration" in self.active:
                new = phase_mstep(spec, new, stats, cast("float", nominal_dt))
            if "transition" in self.active:
                new = transition_mstep(spec, self.space, new, stats, False)
        except NoClosedFormError:  # probed away at construction; kept for safety
            return dict(theta)
        moved = apply_modes(new, theta, spec.param_specs)
        # a regime whose weight underflowed gives 0/0: such entries keep their previous value
        return {k: jnp.where(jnp.isfinite(v), v, theta[k]) if k in theta else v for k, v in moved.items()}
