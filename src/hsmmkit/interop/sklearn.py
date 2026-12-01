# ruff: noqa: N803, ANN401
"""scikit-learn `HSMM` estimator (E16-T01; Part II Appendix I): `fit` / `predict` on top of the full model.

`HSMM(BaseEstimator)` maps the familiar API onto a `ProjectConfig` with `clock: steps` and the core
pipeline (`estimation.fit`, `inference.decode`). The constructor stores its arguments only;
`fit(X, y=None, *, lengths=None)` takes `X (sum T_b, M)` with `lengths` as in `hmmlearn` (`None`: one
sequence), splits `covariate_columns` off `X` as covariates of the transitions (the rows are used as
given: they must already be the values known at the previous step), and turns integer labels `y`
(`-1` unknown) into allowed-state sets of the constraint layer.
`config_overrides` are dotted configuration paths (`"estimation.restarts": 4`).

Importing this module needs scikit-learn (`pip install 'hsmmkit[sklearn]'`); `import hsmmkit` does not.
Pipelines with transformers that change `lengths` are not supported.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

from hsmmkit.config.schema import ForecastSection, parse_project_config
from hsmmkit.data.batch import SequenceBatch
from hsmmkit.data.contracts import PreparedDataset, PrepStats
from hsmmkit.estimation import fit as run_fit
from hsmmkit.inference.decode import decode
from hsmmkit.inference.simulate import simulate_paths
from hsmmkit.model.build import BuildInputs, build_model_spec_from
from hsmmkit.utils.errors import ConfigError
from hsmmkit.utils.optional import optional_import
from hsmmkit.utils.rng import key_for

_sk_base = optional_import("sklearn.base", extra="sklearn")
_sk_validation = optional_import("sklearn.utils.validation", extra="sklearn")
BaseEstimator: Any = _sk_base.BaseEstimator

if TYPE_CHECKING:
    from hsmmkit.estimation.results import FitResult
    from hsmmkit.inference.results import ForecastResult, PosteriorResult
    from hsmmkit.model.spec import ModelSpec

__all__ = ["HSMM"]

_DISCRETE = {"poisson", "bernoulli", "categorical"}
_SECTIONS = {"project", "data", "model", "estimation", "forecast", "evaluation", "output", "online"}
_EXPLICIT = {"gamma", "weibull", "lognormal", "poisson", "nonparametric"}
_DEFAULT_SOJOURN = 10.0


def _set_path(raw: dict[str, Any], path: str, value: Any) -> None:
    """`raw["a"]["b"]["c"] = value` for the dotted `path`, creating dictionaries on the way."""
    parts = path.split(".")
    node = raw
    for part in parts[:-1]:
        nxt = node.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            node[part] = nxt
        node = nxt
    node[parts[-1]] = copy.deepcopy(value)


def _seed_of(random_state: Any) -> int:
    """`random_state` -> int seed: `None` is 0, a `RandomState` / `Generator` gives its next draw."""
    if random_state is None:
        return 0
    if isinstance(random_state, (int, np.integer)):
        return int(random_state)
    if hasattr(random_state, "randint"):
        return int(random_state.randint(2**31 - 1))
    if hasattr(random_state, "integers"):
        return int(random_state.integers(2**31 - 1))
    raise ValueError(f"unsupported random_state {random_state!r}")


def _prepared(
    y: np.ndarray, z: np.ndarray | None, names: tuple[str, ...], labels: np.ndarray | None
) -> PreparedDataset:
    """A `PreparedDataset` on the step grid (`dt = 1`) with optional transition covariates and labels."""
    t_len = y.shape[0]
    stats = PrepStats(
        cov_mean=np.zeros(0), cov_std=np.ones(0), train_window=("", ""), cov_names=(), transforms={}, lags={}
    )
    return PreparedDataset(
        times=np.arange(t_len).astype("datetime64[D]").astype("datetime64[ns]"),
        observations=jnp.asarray(y),
        dt=jnp.ones(t_len),
        mask=jnp.ones(y.shape, dtype=bool),
        cov_transition=None if z is None else jnp.asarray(z),
        cov_duration=None,
        cov_emission=None,
        cov_names={"transition": names, "duration": (), "emission": ()},
        clock="steps",
        nominal_dt=1.0,
        prep_stats=stats,
        snapshot_ids=(),
        labels=None if labels is None else jnp.asarray(labels),
    )


class HSMM(BaseEstimator):  # type: ignore[misc]
    """A hidden semi-Markov model with a scikit-learn interface.

    Args:
        n_states: number of regimes.
        emission: registered emission family (`gaussian`, `student_t`, `poisson`, ...).
        duration: `geometric`, `negbin` (expanded engine) or an explicit family (`gamma`, `weibull`, ...).
        r: phases of the `negbin` duration.
        topology: `full` (other values are passed to `model.topology`).
        estimator: `map`, `em`, `gem`, `vb` or `mcmc`.
        engine: `expanded` or `explicit` (explicit durations force `explicit`).
        covariance: `diag` or `full` Gaussian covariance.
        covariate_columns: column indices of `X` that are covariates.
        random_state: int (or `RandomState` / `Generator`; `None` means 0) -> `project.seed`.
        **config_overrides: dotted configuration paths, e.g. `"estimation.restarts": 4`.
    """

    def __init__(
        self,
        n_states: int = 3,
        emission: str = "gaussian",
        duration: str = "negbin",
        r: int = 3,
        topology: str = "full",
        estimator: str = "map",
        engine: str = "expanded",
        covariance: str = "diag",
        covariate_columns: Sequence[int] | None = None,
        random_state: Any = None,
        **config_overrides: Any,
    ) -> None:
        """Store the arguments (scikit-learn rule: no validation, no work)."""
        self.n_states = n_states
        self.emission = emission
        self.duration = duration
        self.r = r
        self.topology = topology
        self.estimator = estimator
        self.engine = engine
        self.covariance = covariance
        self.covariate_columns = covariate_columns
        self.random_state = random_state
        self.config_overrides = dict(config_overrides)

    # -- parameters -----------------------------------------------------------------------------

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """The constructor arguments plus the configuration overrides (flat)."""
        params: dict[str, Any] = super().get_params(deep=deep)
        params.update(self.config_overrides)
        return params

    def set_params(self, **params: Any) -> HSMM:
        """Set constructor arguments; unknown keys are configuration overrides."""
        own = set(super().get_params(deep=False))
        for key, value in params.items():
            if key in own:
                setattr(self, key, value)
            else:
                self.config_overrides = {**self.config_overrides, key: value}
        return self

    # -- configuration --------------------------------------------------------------------------

    def _raw(self, x: np.ndarray, n_cov: int) -> dict[str, Any]:
        n, m = self.n_states, x.shape[1]
        q = np.quantile(x[:, 0], np.linspace(0.15, 0.85, n)) if n > 1 else np.array([float(np.mean(x[:, 0]))])
        scale0 = float(np.std(x[:, 0])) or 1.0
        explicit = self.duration in _EXPLICIT
        emission: dict[str, Any] = {"family": self.emission, "scale_by_dt": False}
        if self.emission == "gaussian":
            emission["ito_correction"] = False
            emission["covariance"] = self.covariance
            emission["params"] = {"mean": {"mode": "free", "init": [float(v) for v in q]}}
            if self.covariance == "full":
                emission["params"]["chol"] = {"mode": "free"}
            else:
                emission["params"]["scale"] = {"mode": "free", "init": [scale0] * n}
        elif self.emission == "student_t":
            emission["params"] = {
                "m": {"mode": "free", "init": [float(v) for v in q]},
                "s": {"mode": "free", "init": [scale0] * n},
                "nu": {"mode": "free", "init": [8.0] * n},
            }
        elif self.emission == "poisson":
            emission["params"] = {"rate": {"mode": "free", "init": [max(float(v), 0.5) for v in q]}}
        else:
            emission["params"] = {}
        sojourn = {"init_mean_sojourn_steps": [_DEFAULT_SOJOURN] * n}
        if explicit:
            from hsmmkit.selection.grid import FAMILY_PARAMS

            params = copy.deepcopy(FAMILY_PARAMS[self.duration])
            first = next(iter(params))
            params[first] = {**params[first], **sojourn}
            duration: dict[str, Any] = {"family": self.duration, "params": params}
        else:
            duration = {"family": self.duration, "params": {"rate": {"mode": "free", **sojourn}}}
            if self.duration == "negbin":
                duration["r"] = [int(self.r)] * n
        model: dict[str, Any] = {
            "n_states": n,
            "initial_state": "uniform",
            "emission": emission,
            "duration": {"covariates": [], **duration},
            "transition": {"mode": "jump", "order": 1, "covariates": []},
        }
        if self.topology != "full":
            model["topology"] = self.topology
        if explicit or self.engine == "explicit":
            model["engine"] = "explicit"
            model["d_max"] = 60
        raw: dict[str, Any] = {
            "schema_version": 1,
            "project": {"name": "sklearn", "seed": _seed_of(self.random_state), "output_dir": "runs"},
            "data": {
                "source": {
                    "kind": "csv",
                    "path": "unused.csv",
                    "observation_columns": [f"x{i}" for i in range(m)],
                },
                "clock": "steps",
            },
            "model": model,
            "estimation": {
                "method": self.estimator,
                "restarts": 3,
                "max_iter": 200,
                "init": ["rolling_kmeans", "random"],
                "device": "cpu",
            },
            "forecast": {
                "horizon": 1,
                "n_sim": 200,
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
        if n_cov:
            names = [f"c{i}" for i in range(n_cov)]
            raw["data"]["source"]["covariate_columns"] = names
            raw["data"]["covariates"] = [{"name": c, "lag": 1, "use_in": ["transition"]} for c in names]
            raw["model"]["transition"]["covariates"] = names
        for key, value in self.config_overrides.items():
            _set_path(raw, key, value)
        return raw

    # -- data -----------------------------------------------------------------------------------

    def _check(
        self, x: Any, *, reset: bool, lengths: Sequence[int] | None
    ) -> tuple[np.ndarray, np.ndarray | None, list[int]]:
        """`(observations, covariates, lengths)` from `X (sum T_b, M [+ K])`."""
        arr = _sk_validation.validate_data(
            self,
            x,
            reset=reset,
            dtype=np.float64,
            ensure_2d=True,
            ensure_min_samples=2 if reset else 1,
        )
        cols = list(self.covariate_columns or [])
        if any(not 0 <= c < arr.shape[1] for c in cols):
            raise ValueError(f"covariate_columns {cols} out of range for X with {arr.shape[1]} columns")
        keep = [i for i in range(arr.shape[1]) if i not in cols]
        if not keep:
            raise ValueError("every column of X is a covariate: no observation columns left")
        obs, cov = arr[:, keep], (arr[:, cols] if cols else None)
        if self.emission in _DISCRETE and not (np.all(obs == np.floor(obs)) and np.all(obs >= 0)):
            raise ValueError(f"the {self.emission} emission needs non-negative integer-valued X")
        sizes = [arr.shape[0]] if lengths is None else [int(n) for n in lengths]
        if sum(sizes) != arr.shape[0] or any(n < 1 for n in sizes):
            raise ValueError("lengths must be positive and sum to the number of rows of X")
        return obs, cov, sizes

    def _datasets(
        self, obs: np.ndarray, cov: np.ndarray | None, sizes: list[int], labels: np.ndarray | None = None
    ) -> list[PreparedDataset]:
        out, start = [], 0
        names = tuple(f"c{i}" for i in range(0 if cov is None else cov.shape[1]))
        for n in sizes:
            sl = slice(start, start + n)
            allowed = None
            if labels is not None:
                lab = labels[sl]
                allowed = np.ones((n, self.n_states), dtype=bool)
                known = lab >= 0
                allowed[known] = False
                allowed[np.flatnonzero(known), lab[known]] = True
            out.append(_prepared(obs[sl], None if cov is None else cov[sl], names, allowed))
            start += n
        return out

    # -- API ------------------------------------------------------------------------------------

    def fit(
        self,
        X: Any,
        y: Any = None,
        *,
        lengths: Sequence[int] | None = None,
        **fit_params: Any,
    ) -> HSMM:
        """Fit on `X (sum T_b, M)`; `lengths` splits the sequences; `y` (int, `-1` unknown) labels regimes.

        `lengths` is keyword-only (scikit-learn passes `y` as the second positional argument; `hmmlearn`'s
        `fit(X, lengths)` becomes `fit(X, lengths=lengths)`).

        Raises:
            ValueError: `sample_weight` is given (unsupported), `y` has the wrong length or out-of-range
                labels (or looks like `lengths`), `lengths` do not sum to the rows of `X`.
        """
        if fit_params.get("sample_weight") is not None:
            raise ValueError("sample_weight is not supported by HSMM")
        if set(fit_params) - {"sample_weight"}:
            raise TypeError(
                f"fit() got unexpected keyword arguments {sorted(set(fit_params) - {'sample_weight'})}"
            )
        for stale in ("means_", "transmat_"):
            if hasattr(self, stale):
                delattr(self, stale)
        obs, cov, sizes = self._check(X, reset=True, lengths=lengths)
        self._lengths_trap(y, obs.shape[0])
        labels = self._labels(y, obs.shape[0])
        bad = [k for k in self.config_overrides if k.split(".")[0] not in _SECTIONS]
        if bad:
            raise ValueError(
                f"unknown configuration override(s) {bad}; keys start with one of {sorted(_SECTIONS)}"
            )
        raw = self._raw(obs, 0 if cov is None else cov.shape[1])
        if labels is not None:
            raw.setdefault("data", {})["labels"] = {"source": "column", "column": "label"}
            raw["estimation"]["init"] = ["labels", *raw["estimation"]["init"]]
        try:
            cfg = parse_project_config(raw)
        except ConfigError as exc:
            raise ValueError(str(exc)) from exc
        names = tuple(f"c{i}" for i in range(0 if cov is None else cov.shape[1]))
        cov_names = {"transition": names} if names else {}
        spec: ModelSpec = build_model_spec_from(
            cfg, BuildInputs(n_series=obs.shape[1], cov_names=cov_names, clock="steps", nominal_dt=1.0)
        )
        sets = self._datasets(obs, cov, sizes, labels)
        data: PreparedDataset | SequenceBatch = (
            sets[0]
            if len(sets) == 1
            else SequenceBatch(tuple(sets), (), tuple(str(i) for i in range(len(sets))))
        )
        self.config_ = cfg
        self.spec_ = spec
        self.result_: FitResult = run_fit(spec, data, cfg.estimation, cfg.project.seed)
        self.n_states_ = self.n_states
        params = self.result_.params
        if "emission.mean" in params:
            self.means_ = np.asarray(params["emission.mean"]).reshape(self.n_states, -1)
        elif "emission.eta" in params and self.emission == "poisson":
            self.means_ = np.exp(np.asarray(params["emission.eta"])).reshape(self.n_states, -1)
        if "transition.pi_rows" in params:
            rows = np.asarray(params["transition.pi_rows"])
            if rows.shape == (self.n_states, self.n_states - 1):  # a full topology
                self.transmat_ = self._jump_matrix(rows)
        return self

    @staticmethod
    def _jump_matrix(pi_rows: np.ndarray) -> np.ndarray:
        n = pi_rows.shape[0]
        out = np.zeros((n, n))
        for i in range(n):
            out[i, np.arange(n) != i] = pi_rows[i]
        return out

    @staticmethod
    def _lengths_trap(y: Any, n_rows: int) -> None:
        """A second positional argument that looks like `lengths` (hmmlearn order) is an error, not labels."""
        if y is None:
            return
        arr = np.asarray(y)
        if arr.ndim == 1 and arr.shape[0] != n_rows and int(arr.sum()) == n_rows:
            raise ValueError("the second argument is `y` (labels); pass the sequence lengths as `lengths=`")

    def _labels(self, y: Any, n_rows: int) -> np.ndarray | None:
        """`y` as int labels (`-1` unknown), validated against the rows of `X` and `n_states`."""
        if y is None:
            return None
        labels = np.asarray(y).reshape(-1).astype(np.int64)
        if labels.shape[0] != n_rows:
            raise ValueError("y must have one label per row of X (-1 = unknown)")
        if labels.max() >= self.n_states or labels.min() < -1:
            raise ValueError(f"labels must be -1 (unknown) or in 0..{self.n_states - 1}")
        return labels

    def _decoded(self, X: Any, lengths: Sequence[int] | None, y: Any = None) -> list[PosteriorResult]:
        _sk_validation.check_is_fitted(self, "result_")
        obs, cov, sizes = self._check(X, reset=False, lengths=lengths)
        labels = self._labels(y, obs.shape[0])
        return [decode(self.result_, ds) for ds in self._datasets(obs, cov, sizes, labels)]

    def predict(self, X: Any, lengths: Sequence[int] | None = None, y: Any = None) -> np.ndarray:
        """Viterbi regimes of every sequence, concatenated `(sum T_b,)`.

        `y` (int, `-1` unknown) constrains the decoding as in `fit`: a fully labelled `y` is returned as is.
        """
        decoded = self._decoded(X, lengths, y)
        return np.concatenate([np.asarray(p.viterbi) for p in decoded]).astype(np.int64)

    def predict_proba(
        self, X: Any, lengths: Sequence[int] | None = None, filtered: bool = False
    ) -> np.ndarray:
        """Smoothed (or `filtered`) regime probabilities `(sum T_b, N)`."""
        rows = [np.asarray(p.filtered if filtered else p.smoothed) for p in self._decoded(X, lengths)]
        return np.concatenate(rows, axis=0)

    def score(self, X: Any, y: Any = None, *, lengths: Sequence[int] | None = None) -> float:
        """Total log-likelihood of the sequences (`y` is ignored; `lengths` is keyword-only)."""
        self._lengths_trap(y, np.shape(X)[0])
        return float(sum(p.loglik for p in self._decoded(X, lengths)))

    def score_samples(self, X: Any, lengths: Sequence[int] | None = None) -> np.ndarray:
        """One-step predictive log-density `log p(y_t | y_1:t-1)` per row `(sum T_b,)`."""
        from hsmmkit.engine.expanded_hmm import ExpandedHMMEngine
        from hsmmkit.engine.explicit_duration import ExplicitDurationEngine
        from hsmmkit.statespace.builders import build_expanded, build_explicit

        _sk_validation.check_is_fitted(self, "result_")
        obs, cov, sizes = self._check(X, reset=False, lengths=lengths)
        spec = self.result_.spec
        explicit = spec.engine == "explicit"
        space = build_explicit(spec) if explicit else build_expanded(spec)
        engine: Any = ExplicitDurationEngine() if explicit else ExpandedHMMEngine()
        out = []
        for ds in self._datasets(obs, cov, sizes):
            log_alpha, _ = engine.forward(self.result_.params, spec, space, ds)
            norm = np.asarray(jax.scipy.special.logsumexp(log_alpha, axis=1))
            out.append(np.diff(np.concatenate([[0.0], norm])))
        return np.concatenate(out)

    def decode(self, X: Any, lengths: Sequence[int] | None = None) -> tuple[float, np.ndarray]:
        """`(log-likelihood, Viterbi regimes)` as in `hmmlearn`."""
        decoded = self._decoded(X, lengths)
        return float(sum(p.loglik for p in decoded)), np.concatenate([np.asarray(p.viterbi) for p in decoded])

    def sample(self, n_samples: int = 1, random_state: Any = None) -> tuple[np.ndarray, np.ndarray]:
        """`(X, regimes)` of `n_samples` simulated steps (models without covariates)."""
        from hsmmkit.statespace.builders import build_expanded

        _sk_validation.check_is_fitted(self, "result_")
        if self.covariate_columns:
            raise ValueError("sample is not available for models with covariates")
        spec = self.result_.spec
        if spec.engine == "explicit":
            raise ValueError("sample is not available for the explicit-duration engine")
        space = build_expanded(spec)
        seed = _seed_of(self.random_state if random_state is None else random_state)
        res = simulate_paths(
            key_for(seed), self.result_.params, spec, space, jnp.ones(int(n_samples)), None, None, None, 1
        )
        return np.asarray(res.values[0]), np.asarray(res.regimes[0])

    def forecast(
        self,
        X: Any,
        horizon: int,
        lengths: Sequence[int] | None = None,
        n_sim: int = 200,
    ) -> ForecastResult:
        """Monte-Carlo forecast from the end of the last sequence of `X` (an extension of the API)."""
        from hsmmkit.inference.forecast import MonteCarloForecaster
        from hsmmkit.statespace.builders import build_expanded, build_explicit

        _sk_validation.check_is_fitted(self, "result_")
        obs, cov, sizes = self._check(X, reset=False, lengths=lengths)
        last = self._datasets(obs, cov, sizes)[-1]
        if cov is not None:
            raise ValueError("forecast is not available for models with covariates")
        spec = self.result_.spec
        space = build_explicit(spec) if spec.engine == "explicit" else build_expanded(spec)
        from hsmmkit.engine.expanded_hmm import ExpandedHMMEngine
        from hsmmkit.engine.explicit_duration import ExplicitDurationEngine

        engine: Any = ExplicitDurationEngine() if spec.engine == "explicit" else ExpandedHMMEngine()
        cfg = ForecastSection(horizon=int(horizon), n_sim=int(n_sim), quantiles=[0.05, 0.5, 0.95])
        mc = MonteCarloForecaster(spec, space, engine, None, cfg, {})
        return mc.forecast(self.result_, last, int(horizon), int(n_sim), self.config_.project.seed)

    def __sklearn_tags__(self) -> Any:
        """Tags: no sparse input, multi-output labels `y` are optional (`-1` unknown)."""
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = False
        tags.requires_fit = True
        return tags
