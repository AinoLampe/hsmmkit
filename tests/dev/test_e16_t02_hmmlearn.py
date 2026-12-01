"""E16-T02 (dev-only, needs hmmlearn): imported models reproduce `hmmlearn`'s `score` (1e-8 relative)."""

from __future__ import annotations

import numpy as np
import pytest

hmmlearn_hmm = pytest.importorskip("hmmlearn.hmm")

from hsmmkit.engine.expanded_hmm import ExpandedHMMEngine  # noqa: E402
from hsmmkit.interop.hmmlearn import from_hmmlearn, spec_of  # noqa: E402
from hsmmkit.statespace.builders import build_expanded  # noqa: E402
from hsmmkit.utils.errors import ConfigError  # noqa: E402
from tests.helpers.engine_fixtures import make_dataset  # noqa: E402


def _fitted_gaussian(cov_type: str, seed: int = 0, m: int = 2, n: int = 3) -> tuple[object, np.ndarray]:
    rng = np.random.default_rng(seed)
    means = np.array([[-2.0, 0.0], [0.0, 2.0], [2.0, -1.0]])[:n, :m]
    x, state = [], 0
    for _ in range(600):
        x.append(rng.normal(means[state], 0.7))
        if rng.random() < 0.08:
            state = int(rng.integers(n))
    x_arr = np.asarray(x)
    model = hmmlearn_hmm.GaussianHMM(n_components=n, covariance_type=cov_type, n_iter=30, random_state=seed)
    model.fit(x_arr)
    return model, x_arr


def _score(model_cfg_theta: tuple[object, object], x: np.ndarray, n_series: int) -> float:
    cfg, theta = model_cfg_theta
    spec = spec_of(cfg, n_series)  # type: ignore[arg-type]
    data = make_dataset(x.reshape(len(x), -1), np.ones(len(x)))
    return float(ExpandedHMMEngine().loglik(theta, spec, build_expanded(spec), data))  # type: ignore[arg-type]


@pytest.mark.parametrize("cov_type", ["diag", "full", "spherical", "tied"])
def test_e16_t02_gaussian_hmm_scores_match_hmmlearn(cov_type: str) -> None:
    """AC3 / AC4: diag, full, spherical and tied covariances give `hmmlearn`'s log-likelihood."""
    model, x = _fitted_gaussian(cov_type)
    ours = _score(from_hmmlearn(model), x, x.shape[1])
    theirs = float(model.score(x))  # type: ignore[attr-defined]
    assert abs(ours - theirs) <= 1e-8 * abs(theirs)


def test_e16_t02_univariate_and_categorical_models_match_hmmlearn() -> None:
    """A one-series Gaussian and a `CategoricalHMM` (with an absorbing state) reproduce `score`."""
    model, x = _fitted_gaussian("full", seed=1, m=1, n=2)
    theirs = float(model.score(x))  # type: ignore[attr-defined]
    assert abs(_score(from_hmmlearn(model), x, 1) - theirs) <= 1e-8 * abs(theirs)
    rng = np.random.default_rng(2)
    seq = rng.integers(0, 4, size=(400, 1))
    cat = hmmlearn_hmm.CategoricalHMM(n_components=3, n_iter=20, random_state=0)
    cat.fit(seq)
    theirs = float(cat.score(seq))
    assert abs(_score(from_hmmlearn(cat), seq.astype(float), 1) - theirs) <= 1e-8 * abs(theirs)
    absorbing = hmmlearn_hmm.CategoricalHMM(n_components=3, init_params="se", params="se", random_state=0)
    absorbing.startprob_ = np.array([0.6, 0.3, 0.1])
    absorbing.transmat_ = np.array([[0.9, 0.1, 0.0], [0.0, 0.8, 0.2], [0.0, 0.0, 1.0]])
    absorbing.emissionprob_ = np.array(
        [[0.7, 0.2, 0.05, 0.05], [0.1, 0.6, 0.2, 0.1], [0.25, 0.25, 0.25, 0.25]]
    )
    absorbing.n_features = 4
    sample, _ = absorbing.sample(300, random_state=3)
    theirs = float(absorbing.score(sample))
    assert abs(_score(from_hmmlearn(absorbing), sample.astype(float), 1) - theirs) <= 1e-8 * abs(theirs)


def test_e16_t02_zero_self_transition_and_zero_off_diagonals_match_hmmlearn() -> None:
    """`A_ii = 0` (an exit with probability 1) and structural zeros of `transmat_` are reproduced."""
    model = hmmlearn_hmm.GaussianHMM(n_components=3, covariance_type="diag", init_params="", params="")
    model.startprob_ = np.array([0.5, 0.5, 0.0])
    model.transmat_ = np.array([[0.0, 0.7, 0.3], [0.2, 0.8, 0.0], [0.0, 1.0, 0.0]])
    model.means_ = np.array([[-2.0], [0.0], [2.0]])
    model.covars_ = np.array([[0.5], [0.4], [0.6]])
    x, _ = model.sample(200, random_state=1)
    theirs = float(model.score(x))
    assert abs(_score(from_hmmlearn(model), x, 1) - theirs) <= 1e-8 * abs(theirs)


def test_e16_t02_unfitted_and_unsupported_models_are_refused() -> None:
    """A model without fitted attributes raises `ValueError`; other classes a `ConfigError`."""
    with pytest.raises(ValueError, match="not fitted"):
        from_hmmlearn(hmmlearn_hmm.GaussianHMM(n_components=2))
    fitted, _ = _fitted_gaussian("diag")
    fitted.__class__ = type("PoissonHMM", (type(fitted),), {})  # type: ignore[assignment]
    with pytest.raises(ConfigError, match="unsupported hmmlearn model"):
        from_hmmlearn(fitted)
