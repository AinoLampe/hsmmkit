"""`OnlineState`: the persistable state of a streaming filter (E15-T01).

Concept refs: Part II §14.11, §15.2 (`OnlineState`). The state is the unnormalized forward log-vector
`log_alpha` at step `t` together with the running log-likelihood; saving writes `state.safetensors`
(arrays) and `state.json` (`t`, `last_time`, `spec_hash`, library version). `spec_hash` ties a state to
the fit it came from: `load_state` refuses a state of a different model structure or parameter layout.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
from safetensors.numpy import load_file, save_file

from hsmmkit.online.buffer import RingBuffer
from hsmmkit.utils.errors import PersistenceError

if TYPE_CHECKING:
    from hsmmkit.estimation.results import FitResult
    from hsmmkit.model.spec import ModelSpec
    from hsmmkit.utils.typing import Array

STATE_ARRAYS = "state.safetensors"
STATE_META = "state.json"
STATE_VERSION = 2
"""Version 2 adds the optional online-EM arrays (`em.*`); version-1 states load without them."""


@dataclass(frozen=True)
class OnlineState:
    """Streaming filter state (a pytree; `last_time`, `buffer` and `spec_hash` are static metadata).

    Attributes:
        log_alpha: `(S,)` unnormalized forward log-probabilities at step `t` (before the first observation:
            the initial log-distribution).
        log_norm: `()` running log-likelihood `log p(y_1:t)` (`0` before the first observation).
        t: `()` int64, the number of observations processed.
        carry: emission carry; `None` for every family that has no recurrent state.
        last_time: the last timestamp / step index seen (for `dt` under calendar clocks), or `None`.
        buffer: the fixed-lag smoothing `RingBuffer` (E15-T02); `None` without a lag.
        spec_hash: `spec_hash(fit)` of the fit the state belongs to.
        alerts: `(n_rules,)` bool active flags of the alert rules (E15-T03), or `None` without rules.
        em: the online-EM state (`online.em`: current parameters and running statistics), or `None`.
    """

    log_alpha: Array
    log_norm: Array
    t: Array
    carry: Any
    last_time: Any
    buffer: Any
    spec_hash: str
    alerts: Any = None
    em: Any = None

    @property
    def step(self) -> int:
        """`t` as a Python int."""
        return int(self.t)


def _flatten(state: OnlineState) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    return (state.log_alpha, state.log_norm, state.t, state.carry, state.buffer, state.alerts, state.em), (
        state.last_time,
        state.spec_hash,
    )


def _unflatten(aux: tuple[Any, ...], children: tuple[Any, ...]) -> OnlineState:
    log_alpha, log_norm, t, carry, buffer, alerts, em = children
    last_time, spec_hash_ = aux
    return OnlineState(log_alpha, log_norm, t, carry, last_time, buffer, spec_hash_, alerts, em)


jax.tree_util.register_pytree_node(OnlineState, _flatten, _unflatten)


def spec_hash(fit: FitResult) -> str:
    """sha256 of the model structure, the parameter names and shapes and the parameter values of `fit`.

    The values are included because a state is a filter result under *these* parameters: two fits of the same
    structure must not exchange states.
    """
    spec: ModelSpec = fit.spec
    payload = {
        "n_states": spec.n_states,
        "n_series": spec.n_series,
        "order": spec.order,
        "d_max": spec.d_max,
        "engine": spec.engine,
        "initial": spec.initial,
        "duration_conditioning": spec.duration_conditioning,
        "memory_mode": spec.memory_mode,
        "n_groups": spec.n_groups,
        "emission": type(spec.emission).__name__,
        "duration": type(spec.duration).__name__,
        "transition": type(spec.transition).__name__,
        "params": [[s.name, list(s.shape)] for s in spec.param_specs],
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8"))
    for name in sorted(fit.params):
        digest.update(name.encode("utf-8"))
        digest.update(np.array(fit.params[name], dtype=np.float64, order="C").tobytes())
    return digest.hexdigest()


def _time_to_json(value: Any) -> Any:  # noqa: ANN401
    if value is None:
        return None
    if isinstance(value, np.datetime64):
        return {"kind": "datetime64", "value": str(np.datetime_as_string(value, unit="ns"))}
    if isinstance(value, (int, np.integer)):
        return {"kind": "int", "value": int(value)}
    if isinstance(value, (float, np.floating)):
        return {"kind": "float", "value": float(value)}
    raise PersistenceError(f"cannot save last_time of type {type(value).__name__}", path="state.last_time")


def _time_from_json(blob: Any) -> Any:  # noqa: ANN401
    if blob is None:
        return None
    kind = blob["kind"]
    if kind == "datetime64":
        return np.datetime64(blob["value"], "ns")
    if kind == "int":
        return int(blob["value"])
    if kind == "float":
        return float(blob["value"])
    raise PersistenceError(f"unknown last_time kind {kind!r}", path="state.json")


_BUFFER_FIELDS = ("ell", "z_pi", "z_d", "dt", "log_alpha", "head", "count")


def _load_buffer(arrays: dict[str, np.ndarray], lag: int | None) -> RingBuffer | None:
    if lag is None:
        return None
    try:
        return RingBuffer(**{name: jnp.asarray(arrays[f"buffer.{name}"]) for name in _BUFFER_FIELDS})
    except KeyError as exc:
        raise PersistenceError(f"the state is missing the buffer array {exc}", path=STATE_ARRAYS) from exc


def _load_em(arrays: dict[str, np.ndarray], fit: FitResult) -> Any:  # noqa: ANN401
    from hsmmkit.online.em import EMState

    try:
        theta = {name: jnp.asarray(arrays[f"em.theta.{name}"]) for name in fit.params}
        return EMState(
            theta=theta,
            rho=jnp.asarray(arrays["em.rho"]),
            n_updates=jnp.asarray(arrays["em.n_updates"], dtype=jnp.int64),
            nominal_dt=jnp.asarray(arrays["em.nominal_dt"]),
        )
    except KeyError as exc:
        raise PersistenceError(f"the state is missing the online-EM array {exc}", path=STATE_ARRAYS) from exc


def save_state(state: OnlineState, path: Path | str) -> Path:
    """Write `state.safetensors` and `state.json` into the directory `path` (created if needed)."""
    if state.carry is not None:
        raise PersistenceError("saving an emission carry is not supported yet", path="state.carry")
    from hsmmkit import __version__

    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    arrays = {
        "log_alpha": np.array(state.log_alpha, order="C"),
        "log_norm": np.array(state.log_norm, order="C"),
    }
    if state.alerts is not None:
        arrays["alerts"] = np.array(state.alerts, dtype=np.uint8, order="C")  # safetensors has no bool
    if state.buffer is not None:
        for name in _BUFFER_FIELDS:
            arrays[f"buffer.{name}"] = np.array(getattr(state.buffer, name), order="C")
    if state.em is not None:
        arrays["em.rho"] = np.array(state.em.rho, order="C")
        arrays["em.n_updates"] = np.array(state.em.n_updates, order="C")
        arrays["em.nominal_dt"] = np.array(state.em.nominal_dt, order="C")
        for name, value in state.em.theta.items():
            arrays[f"em.theta.{name}"] = np.array(value, dtype=np.float64, order="C")
    save_file(arrays, str(out / STATE_ARRAYS))
    meta = {
        "state_version": STATE_VERSION,
        "t": state.step,
        "last_time": _time_to_json(state.last_time),
        "spec_hash": state.spec_hash,
        "n_alerts": None if state.alerts is None else int(np.asarray(state.alerts).shape[0]),
        "buffer_lag": None if state.buffer is None else state.buffer.lag,
        "online_em": state.em is not None,
        "library_version": __version__,
    }
    (out / STATE_META).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out


def load_state(path: Path | str, fit: FitResult) -> OnlineState:
    """Read a state saved by `save_state`; it must belong to `fit`.

    Raises:
        PersistenceError: missing or corrupt files, or a `spec_hash` that differs from `fit`'s (the message
            names both hashes).
    """
    src = Path(path)
    try:
        meta = json.loads((src / STATE_META).read_text(encoding="utf-8"))
        arrays = load_file(str(src / STATE_ARRAYS))
    except (OSError, ValueError, KeyError) as exc:
        raise PersistenceError(f"cannot read the online state in {src}: {exc}", path=str(src)) from exc
    version = int(meta.get("state_version", 1))
    if version > STATE_VERSION:
        raise PersistenceError(
            f"the state has format version {version}; this version reads up to {STATE_VERSION}",
            path=str(src / STATE_META),
        )
    expected = spec_hash(fit)
    if meta.get("spec_hash") != expected:
        raise PersistenceError(
            f"the state was saved for another model: spec_hash {meta.get('spec_hash')} "
            f"!= {expected} of the given fit",
            path=str(src / STATE_META),
        )
    return OnlineState(
        log_alpha=jnp.asarray(arrays["log_alpha"]),
        log_norm=jnp.asarray(arrays["log_norm"]),
        t=jnp.asarray(meta["t"], dtype=jnp.int64),
        carry=None,
        last_time=_time_from_json(meta["last_time"]),
        buffer=_load_buffer(arrays, meta.get("buffer_lag")),
        alerts=None if meta.get("n_alerts") is None else np.asarray(arrays["alerts"], dtype=bool),
        spec_hash=expected,
        em=_load_em(arrays, fit) if meta.get("online_em") else None,
    )
