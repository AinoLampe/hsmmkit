"""One-way import of fitted `hmmlearn` models (E16-T02): `from_hmmlearn(model) -> (ProjectConfig, Params)`.

Supported: `GaussianHMM` (`covariance_type` `diag`, `spherical`: independent Gaussians with per-state
scales; `full`, `tied`: the full covariance, replicated per state for `tied` because `emission.chol` has no
tie groups) and `CategoricalHMM`. The model is read by duck typing (`startprob_`, `transmat_`, `means_` /
`covars_` or `emissionprob_`): `hmmlearn` itself is not imported, and a model that has not been fitted
raises `ValueError`.

Mapping (`clock: steps`): `startprob_` is a `free` initial distribution; `A_ii` becomes a geometric duration
with per-step exit probability `a_i = 1 - A_ii` (`duration.rate = -log A_ii`) and the jump matrix
`pi_ij = A_ij / (1 - A_ii)`; a state with `A_ii = 1` is absorbing (rate `1e-300`, a uniform dummy jump row).
The returned configuration builds the `ModelSpec` (`build_model_spec_from`), the parameters score and decode
data with the core engines: the log-likelihood equals `model.score` (`tests/dev/test_e16_t02_hmmlearn.py`).
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

from hsmmkit.config.schema import ProjectConfig, parse_project_config
from hsmmkit.model.build import BuildInputs, build_model_spec_from
from hsmmkit.model.dists import pack_lower
from hsmmkit.model.params import Params
from hsmmkit.model.params.manager import ParamManager
from hsmmkit.model.spec import ModelSpec
from hsmmkit.utils.errors import ConfigError

__all__ = ["from_hmmlearn", "spec_of"]

_ABSORBING_RATE = 1e-300
_FLOOR = 1e-300


def _require(model: Any, *attrs: str) -> None:  # noqa: ANN401
    missing = [a for a in attrs if not hasattr(model, a)]
    if missing:
        raise ValueError(f"the hmmlearn model is not fitted (missing {missing}): call fit first")


def _base_raw(n: int, series: list[str], emission: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "project": {"name": "hmmlearn_import", "seed": 0, "output_dir": "runs"},
        "data": {
            "source": {"kind": "csv", "path": "unused.csv", "observation_columns": series},
            "clock": "steps",
        },
        "model": {
            "n_states": n,
            "initial_state": "free",
            "emission": emission,
            "duration": {
                "family": "geometric",
                "params": {"rate": {"mode": "free", "init_mean_sojourn_steps": [10.0] * n}},
                "covariates": [],
            },
            "transition": {"mode": "jump", "order": 1, "covariates": []},
        },
        "estimation": {"restarts": 1, "max_iter": 100, "init": ["rolling_kmeans"], "device": "cpu"},
        "forecast": {
            "horizon": 1,
            "n_sim": 50,
            "covariate_forecaster": {"type": "freeze"},
            "quantiles": [0.05, 0.5, 0.95],
        },
        "evaluation": {
            "metrics": ["log_score"],
            "backtest": {
                "scheme": "expanding",
                "initial_train_steps": 100,
                "refit_every_steps": 50,
                "horizons": [1],
                "embargo_steps": 0,
            },
        },
        "output": {"write": ["backtest"]},
    }


def from_hmmlearn(model: Any) -> tuple[ProjectConfig, Params]:  # noqa: ANN401
    """The configuration and constrained parameters equivalent to a fitted `hmmlearn` model.

    Raises:
        ValueError: the model is not fitted.
        ConfigError: an unsupported model class or covariance type.
    """
    kind = type(model).__name__
    _require(model, "startprob_", "transmat_")
    start = np.asarray(model.startprob_, dtype=np.float64)
    start = start / start.sum()  # hmmlearn tolerates sums slightly off 1; the engines do not (ST-79)
    trans = np.asarray(model.transmat_, dtype=np.float64)
    n = start.shape[0]
    theta_emission: dict[str, Any] = {}
    if kind == "GaussianHMM":
        _require(model, "means_", "covars_")
        means = np.asarray(model.means_, dtype=np.float64)
        m = means.shape[1]
        cov_type = str(model.covariance_type)
        if cov_type == "spherical":  # `covars_` is unreliable for spherical models: use the raw variances
            raw_var = np.asarray(model._covars_, dtype=np.float64).reshape(means.shape[0], -1)
            var = np.broadcast_to(raw_var, (means.shape[0], m))
            covars = np.stack([np.diag(v) for v in var])
        else:
            covars = np.asarray(model.covars_, dtype=np.float64)  # (N, M, M)
        if cov_type not in ("diag", "spherical", "full", "tied"):
            raise ConfigError(f"unsupported covariance_type {cov_type!r}", path="model.covariance_type")
        diag = cov_type in ("diag", "spherical")
        emission: dict[str, Any] = {
            "family": "gaussian",
            "scale_by_dt": False,
            "ito_correction": False,
            "covariance": "diag" if diag else "full",
            "params": {"mean": {"mode": "free", "init": [0.0] * n}},
        }
        if diag:
            emission["params"]["scale"] = {"mode": "free", "init": [1.0] * n}
            theta_emission["emission.scale"] = jnp.asarray(np.sqrt(np.einsum("nii->ni", covars)))
        else:
            emission["params"]["chol"] = {"mode": "free"}
            chol = np.stack([np.linalg.cholesky(c) for c in covars])
            theta_emission["emission.chol"] = pack_lower(jnp.asarray(chol))
        theta_emission["emission.mean"] = jnp.asarray(means)
        series = [f"x{i}" for i in range(m)]
    elif kind == "CategoricalHMM":
        _require(model, "emissionprob_")
        probs = np.maximum(np.asarray(model.emissionprob_, dtype=np.float64), _FLOOR)
        emission = {
            "family": "categorical",
            "params": {"probs": {"mode": "free", "init": [1.0 / probs.shape[1]] * probs.shape[1]}},
        }
        theta_emission["emission.eta"] = jnp.asarray(np.log(probs[:, 1:]) - np.log(probs[:, :1]))
        series = ["x0"]
    else:
        raise ConfigError(
            f"unsupported hmmlearn model {kind!r}; supported: GaussianHMM, CategoricalHMM", path="model"
        )
    cfg = parse_project_config(_base_raw(n, series, emission))
    stay = np.diag(trans)
    absorbing = stay >= 1.0 - 1e-15
    with np.errstate(divide="ignore"):  # A_ii = 0 exits with probability 1: a large finite rate
        exit_rate = np.minimum(-np.log(np.where(absorbing, 0.5, stay)), 1000.0)
    rate = np.where(absorbing, _ABSORBING_RATE, exit_rate)
    pi_rows = np.zeros((n, n - 1))
    for i in range(n):
        others = np.arange(n) != i
        pi_rows[i] = 1.0 / (n - 1) if absorbing[i] else trans[i, others] / (1.0 - stay[i])
    spec = spec_of(cfg, len(series))
    manager = ParamManager(spec.param_specs)
    theta = dict(manager.unflatten(manager.init_u()))
    theta.update(theta_emission)
    theta["duration.rate"] = jnp.asarray(rate)
    theta["transition.pi_rows"] = jnp.asarray(pi_rows)
    theta["initial.logits"] = jnp.asarray(start)
    return cfg, theta


def spec_of(cfg: ProjectConfig, n_series: int) -> ModelSpec:
    """The `ModelSpec` of an imported configuration (`clock: steps`, no covariates)."""
    return build_model_spec_from(
        cfg, BuildInputs(n_series=n_series, cov_names={}, clock="steps", nominal_dt=1.0)
    )
