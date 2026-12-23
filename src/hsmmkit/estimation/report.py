"""Post-fit diagnostics and Hessian standard errors (E5-T04).

Concept refs: §4.8 Standard errors, §4.10 Diagnostics, §5.4 (`FitResult.diagnostics`). `map.py`'s `fit`
does not call these directly (both take the already-built `spec`/`space`/`engine`/`objective` the fit
step already has); the caller (E5-T03's `fit`, or a future `Project` facade) wires them in when
`cfg.std_errors` is set, or whenever a post-fit diagnostic report is wanted.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import jax.scipy.stats
import numpy as np

from hsmmkit.engine.viterbi import segments
from hsmmkit.evaluation.metrics.predictive import (
    ljung_box,
    pit_histogram,
    predictive_regime_probs,
    randomized_pit_values,
)
from hsmmkit.model.lattice import has_identifiability_guard

if TYPE_CHECKING:
    import pandas as pd

    from hsmmkit.data.contracts import PreparedDataset
    from hsmmkit.engine.base import InferenceEngine
    from hsmmkit.estimation.objective import Objective
    from hsmmkit.estimation.results import FitResult
    from hsmmkit.model.params.manager import ParamManager
    from hsmmkit.model.spec import ModelSpec
    from hsmmkit.statespace.index import StateSpace
    from hsmmkit.utils.typing import Array

OCCUPANCY_WARN_THRESHOLD = 0.02
# Restart dispersion (ST-73, ADR-0029): the gap between the two best restart objectives in nats. Objectives
# are negative log-likelihoods / log-posteriors, so differences are on an absolute scale (independent of T
# and of the data units); 2 nats is a likelihood ratio of e^2 ~ 7.4, the scale of a difference that matters.
RESTART_GAP_NATS = 2.0
_PIT_EPS = 1e-6

_SCALE_NAMES = ("emission.scale", "emission.sigma", "emission.s")


def _entry(value: object, warning: str | None = None) -> dict[str, object]:
    return {"value": value, "warning": warning}


def _regime_occupancy(regime_smoothed: Array) -> dict[str, object]:
    occupancy = np.asarray(jnp.mean(regime_smoothed, axis=0))
    warning = (
        "misspecified fixed parameters or too many states"
        if bool(occupancy.min() < OCCUPANCY_WARN_THRESHOLD)
        else None
    )
    return _entry(occupancy, warning)


MIN_DURATION_EXITS = 3


def segment_mean_durations(regime_path: np.ndarray, n_states: int) -> tuple[np.ndarray, np.ndarray]:
    """`(mean (N,), exits (N,))`: mean sojourn per regime from a regime path, censoring-aware (ST-74).

    `mean_i = (steps in regime i) / (segments of regime i that end inside the window)`. The last segment is
    right-censored: its steps count, but it has no exit. This is the censored-data estimator of the mean
    sojourn (the MLE for geometric sojourns). It is consistent, and for a stationary alternating renewal
    process `E[time in i] / E[exits of i]` is exact, so the pooled ratio has no window bias of order
    `mean / T`, unlike the mean segment length (which counts the two censored segments as sojourns). A single
    window's value is a ratio estimate with an upward bias of order `1 / exits` (about +5 % with five exits,
    mean / T = 0.1), and a fresh sojourn at the window start (no `left_censored`) adds a few percent for
    non-geometric laws. `mean` is `NaN` where a regime has no exit.
    """
    time = np.zeros(n_states)
    exits = np.zeros(n_states, dtype=np.int64)
    segs = segments(np.asarray(regime_path))
    for k, (start, end, regime) in enumerate(segs):
        time[regime] += end - start + 1  # `end` is inclusive (CLAUDE.md §3.7)
        if k < len(segs) - 1:
            exits[regime] += 1
    mean = np.divide(time, exits, out=np.full(n_states, np.nan), where=exits > 0)
    return mean, exits


def _posterior_mean_duration(
    theta: dict[str, Array], spec: ModelSpec, space: StateSpace, data: PreparedDataset, viterbi_path: Array
) -> tuple[dict[str, object], dict[str, object]]:
    """Mean sojourn per regime on the Viterbi path (steps) and its ratio to the fitted mean sojourn.

    The empirical mean is `segment_mean_durations` (time in the regime over completed sojourns). The analytic
    value is the mean of the sojourn law the decoder uses, in steps: the `D_max`-truncated, renormalized pmf
    under the explicit engine, the family's `mean_sojourn` otherwise; duration covariates are taken at their
    baseline (`z = 0`). A regime with fewer than `MIN_DURATION_EXITS` completed sojourns gets `None` and a
    warning on the mean entry (no NaN leaves the report); an absorbing regime (topology) has no exits by
    design and gets `None` without one.
    """
    n = spec.n_states
    regime_path = np.asarray(space.index.regime_of[np.asarray(viterbi_path)])
    empirical, exits = segment_mean_durations(regime_path, n)
    analytic = _decoder_mean_steps(theta, spec, data.nominal_dt)
    topology = getattr(spec.transition, "topology", None)
    absorbing = set() if topology is None else {int(i) for i in topology.absorbing}
    ok = (exits >= MIN_DURATION_EXITS) & np.isfinite(empirical)
    mean_values = [float(empirical[i]) if ok[i] else None for i in range(n)]
    ratio_values = [
        float(empirical[i] / analytic[i]) if ok[i] and analytic[i] > 0 else None for i in range(n)
    ]
    bad = [i for i in range(n) if not ok[i] and i not in absorbing]
    warning = (
        f"insufficient completed sojourns (< {MIN_DURATION_EXITS}) on the Viterbi path for regimes {bad}"
        if bad
        else None
    )
    return _entry(mean_values, warning), _entry(ratio_values)


def _decoder_mean_steps(theta: dict[str, Array], spec: ModelSpec, nominal_dt: float) -> np.ndarray:
    """`(N,)` mean sojourn in steps of the law the decoder uses (explicit engine: truncated at `D_max`)."""
    if spec.engine == "explicit":
        pmf = np.exp(np.asarray(spec.duration.log_pmf(theta, spec.d_max, nominal_dt, None), dtype=np.float64))
        pmf = pmf / pmf.sum(axis=-1, keepdims=True)
        return np.asarray(pmf @ np.arange(1, pmf.shape[-1] + 1, dtype=np.float64))
    return np.asarray(spec.duration.mean_sojourn(theta, nominal_dt)) / nominal_dt


def _ordering_check(theta: dict[str, Array], spec: ModelSpec) -> tuple[dict[str, object], dict[str, object]]:
    scale_name = next((name for name in _SCALE_NAMES if name in theta), None)
    if scale_name is None:
        return _entry(True), _entry(False)
    sigma = np.asarray(theta[scale_name]).reshape(spec.n_states, -1)[:, 0]
    sorted_ok = bool(np.all(np.diff(sigma) >= 0))
    risk = (not sorted_ok) and (not has_identifiability_guard(spec))
    return _entry(sorted_ok), _entry(risk)


def _restart_dispersion(restarts: pd.DataFrame, gap_nats: float = RESTART_GAP_NATS) -> dict[str, object]:
    """Absolute gap (nats) between the two best finite restart objectives; warns above `gap_nats`.

    Only converged restarts count when at least two did (a restart stopped by `max_iter` can sit many nats
    above its optimum, which is not multimodality); otherwise every finite restart counts and the warning
    says that unconverged restarts are included.
    """
    objectives = restarts["objective"].to_numpy(dtype=np.float64)
    finite = np.isfinite(objectives)
    converged = (
        restarts["converged"].to_numpy(dtype=bool)
        if "converged" in restarts.columns
        else np.ones_like(finite)
    )
    use = finite & converged
    mixed = int(use.sum()) < 2
    if mixed:
        use = finite
    ranked = np.sort(objectives[use])
    if ranked.size < 2:
        return _entry(0.0)
    gap = float(ranked[1]) - float(ranked[0])
    warning = None
    if gap > gap_nats:
        warning = f"likely multimodality: the two best restarts differ by {gap:.3g} nats (> {gap_nats:g})"
        if mixed and not bool(np.all(converged[finite])):
            warning += "; unconverged restarts are included (raise max_iter)"
    return _entry(gap, warning)


def diagnose(
    fit: FitResult,
    spec: ModelSpec,
    space: StateSpace,
    engine: InferenceEngine,
    data: PreparedDataset,
    *,
    restart_gap_nats: float = RESTART_GAP_NATS,
    seed: int = 0,
) -> dict[str, object]:
    """The concept's mandatory post-fit diagnostics, each `{"value": ..., "warning": str | None}`.

    `restart_dispersion` is the absolute gap in nats between the two best restart objectives (warning above
    `restart_gap_nats`, ST-73). The PIT entries (series 0) use the randomized PIT for a discrete support
    (`seed`, ST-77): the plain `F_t(y_t)` of a count or binary model is not uniform.
    """
    theta = fit.params
    posterior = engine.forward_backward(theta, spec, space, data)
    viterbi_path = engine.viterbi(theta, spec, space, data)

    mean_duration, mean_duration_ratio = _posterior_mean_duration(theta, spec, space, data, viterbi_path)
    ordering_ok, label_switching_risk = _ordering_check(theta, spec)

    pit_entries: dict[str, dict[str, object]]
    try:  # a family without `cdf` (a plug-in may omit it) has no PIT: its entries carry the reason
        if not hasattr(spec.emission, "cdf"):
            raise NotImplementedError("no cdf")
        pred_probs = predictive_regime_probs(posterior, theta, spec, space, data)
        pit = randomized_pit_values(pred_probs, spec, theta, data, seed)
        hist, ks_stat, ks_p = pit_histogram(np.asarray(pit))
        residuals = jax.scipy.stats.norm.ppf(jnp.clip(pit, _PIT_EPS, 1.0 - _PIT_EPS))
        lb = ljung_box(np.asarray(residuals), lags=(10, 20))
        pit_entries = {
            "pit_hist": _entry(hist),
            "pit_ks_statistic": _entry(ks_stat),
            "pit_ks_pvalue": _entry(ks_p),
            "ljung_box": _entry(lb),
        }
    except NotImplementedError:
        reason = f"{type(spec.emission).__name__} has no cdf: no PIT diagnostics"
        pit_entries = {
            k: _entry(None, reason) for k in ("pit_hist", "pit_ks_statistic", "pit_ks_pvalue", "ljung_box")
        }

    return {
        "regime_occupancy": _regime_occupancy(posterior.regime_smoothed()),
        "posterior_mean_duration": mean_duration,
        "posterior_mean_duration_ratio": mean_duration_ratio,
        **pit_entries,
        "ordering_check": ordering_ok,
        "label_switching_risk": label_switching_risk,
        "restart_dispersion": _restart_dispersion(fit.restarts, restart_gap_nats),
        "timings": _entry(
            {
                "wall_s_total": float(fit.restarts["wall_s"].sum()),
                "wall_s_per_restart": fit.restarts["wall_s"].tolist(),
                "n_restarts": len(fit.restarts),
            }
        ),
    }


def std_errors(objective: Objective, u_hat: Array, manager: ParamManager) -> dict[str, Array] | None:
    """Hessian standard errors per named `theta` parameter, or `None` if `H` is not positive definite.

    `H = hessian(objective.value)(u_hat)`; `Cov_u = inv(H)`; `Cov_theta = J Cov_u J^T` (delta method,
    `J = jacfwd(manager.unflatten)`). `objective.value` is already the *negative* log-posterior (or
    log-likelihood, `use_priors=False`), so `H` is the observed information directly -- no sign flip.
    """
    hessian = jax.hessian(objective.value)(u_hat)
    eigvals = jnp.linalg.eigvalsh(hessian)
    if not bool(jnp.all(jnp.isfinite(eigvals))) or float(jnp.min(eigvals)) <= 0:
        return None
    cov_u = jnp.linalg.inv(hessian)

    jac = jax.jacfwd(manager.unflatten)(u_hat)
    out: dict[str, Array] = {}
    for name, j in jac.items():
        j_flat = jnp.reshape(j, (-1, u_hat.shape[0]))
        cov_theta = j_flat @ cov_u @ j_flat.T
        se_flat = jnp.sqrt(jnp.clip(jnp.diagonal(cov_theta), 0.0))
        out[name] = jnp.reshape(se_flat, j.shape[:-1])
    return out
