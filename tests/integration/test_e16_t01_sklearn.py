"""E16-T01: the scikit-learn `HSMM` estimator (marker `sklearn`)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

pytest.importorskip("sklearn")

from sklearn.base import clone
from sklearn.model_selection import GridSearchCV
from sklearn.utils.estimator_checks import check_estimator

from hsmmkit.interop.sklearn import HSMM
from hsmmkit.presets.fixtures import simulate_r11

pytestmark = pytest.mark.sklearn

_FAST = {"estimation.restarts": 1, "estimation.max_iter": 60}

EXCLUDED_CHECKS = {
    "check_no_attributes_set_in_init": (
        "`config_overrides` (the free-form dotted configuration keys of the constructor) is stored as one "
        "attribute that is not a named constructor argument"
    ),
    "check_dtype_object": "`y` is a regime label here: the check's class labels exceed `n_states`",
    "check_methods_sample_order_invariance": "an HSMM is sequential: the order of the rows is data",
    "check_methods_subset_invariance": "an HSMM is sequential: the output of a batch is not the rows' own",
}
"""`check_estimator` checks that cannot apply to a sequence model, with the reason."""


def _data(seed: int = 0, n: int = 900) -> tuple[np.ndarray, np.ndarray]:
    frame = simulate_r11(seed, n)
    return frame[["y"]].to_numpy(), frame["regime"].to_numpy()


@pytest.mark.slow
def test_e16_t01_the_applicable_scikit_learn_estimator_checks_pass() -> None:
    """AC1: `check_estimator` with the documented exclusion list (`EXCLUDED_CHECKS`)."""
    est = HSMM(n_states=3, duration="geometric", **_FAST)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = check_estimator(est, expected_failed_checks=EXCLUDED_CHECKS, on_fail=None, on_skip=None)
    unexpected = [r["check_name"] for r in result if r["status"] == "failed"]
    assert unexpected == [], unexpected


def test_e16_t01_lengths_split_the_sequences_like_hmmlearn() -> None:
    """AC2 (semantics): `score(X, lengths=...)` sums over the sequences; `decode` agrees with `predict`."""
    x, _ = _data()
    est = HSMM(n_states=3, duration="geometric", **_FAST).fit(x)
    parts = [x[:300], x[300:700], x[700:]]
    total = est.score(x, lengths=[300, 400, 200])
    assert total == pytest.approx(sum(est.score(p) for p in parts), rel=1e-10)
    assert abs(total - est.score(x)) > 1e-6  # the sequence boundaries matter
    ll, regimes = est.decode(x, [300, 400, 200])
    assert ll == pytest.approx(total, rel=1e-12)
    np.testing.assert_array_equal(regimes, est.predict(x, [300, 400, 200]))
    proba = est.predict_proba(x, [300, 400, 200])
    assert proba.shape == (900, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-9)
    filt = est.predict_proba(x, [300, 400, 200], filtered=True)
    assert filt.shape == (900, 3)
    step = est.score_samples(x, [300, 400, 200])
    assert step.shape == (900,)
    assert step.sum() == pytest.approx(total, rel=1e-9)
    with pytest.raises(ValueError, match="lengths"):
        est.score(x, lengths=[300, 300])
    with pytest.raises(ValueError, match="lengths="):
        HSMM(n_states=3, duration="geometric").fit(x, [300, 400, 200])  # hmmlearn's positional lengths


def test_e16_t01_labels_reach_the_constraint_layer() -> None:
    """AC3: `y` (-1 unknown) constrains `fit` and `predict`; a fully labelled `y` is returned by `predict`."""
    x, z = _data(1)
    est = HSMM(n_states=3, duration="geometric", **_FAST).fit(x, y=z)
    np.testing.assert_array_equal(est.predict(x, y=z), z)
    partial = np.where(np.arange(len(z)) % 3 == 0, z, -1)
    est2 = HSMM(n_states=3, duration="geometric", **_FAST).fit(x, y=partial)
    decoded = est2.predict(x, y=partial)
    np.testing.assert_array_equal(decoded[partial >= 0], partial[partial >= 0])
    with pytest.raises(ValueError, match="labels"):
        est.predict(x, y=np.full(len(z), 7))


def test_e16_t01_clone_and_grid_search_with_the_score_work() -> None:
    """AC4: `clone` keeps the overrides; `GridSearchCV` with `score` as scorer on contiguous blocks."""
    x, _ = _data(2, 600)
    est = HSMM(n_states=2, duration="geometric", **_FAST)
    twin = clone(est)
    assert twin.get_params()["estimation.restarts"] == 1
    assert twin.get_params()["n_states"] == 2
    twin.set_params(n_states=3, **{"estimation.max_iter": 40})
    assert twin.get_params()["estimation.max_iter"] == 40
    assert est.get_params()["estimation.max_iter"] == 60
    splits = [(np.arange(0, 400), np.arange(400, 600)), (np.arange(200, 600), np.arange(0, 200))]
    search = GridSearchCV(
        est, {"n_states": [2, 3]}, scoring=lambda e, xx, yy=None: e.score(xx), cv=splits, refit=True
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search.fit(x)
    assert search.best_params_["n_states"] in (2, 3)
    assert np.isfinite(search.best_score_)
    assert search.best_estimator_.predict(x).shape == (600,)


def test_e16_t01_input_validation_and_unsupported_arguments() -> None:
    """`sample_weight` is refused; a count emission needs integer input; 1-D input and bad `y` are errors."""
    x, _ = _data(3, 300)
    with pytest.raises(ValueError, match="sample_weight"):
        HSMM(n_states=2, duration="geometric").fit(x, sample_weight=np.ones(len(x)))
    with pytest.raises(ValueError, match="integer"):
        HSMM(n_states=2, emission="poisson", duration="geometric").fit(x)
    with pytest.raises(ValueError, match=r"Expected 2D"):
        HSMM(n_states=2, duration="geometric").fit(x[:, 0])
    with pytest.raises(ValueError, match="one label per row"):
        HSMM(n_states=2, duration="geometric").fit(x, y=np.zeros(5, dtype=int))


def test_e16_t01_counts_negbin_and_explicit_durations_and_the_extensions() -> None:
    """Poisson counts with `negbin` durations, a gamma (explicit) model, `sample` and `forecast`."""
    rng = np.random.default_rng(0)
    state, rows = 0, []
    for _ in range(600):
        rows.append(rng.poisson((3.0, 12.0)[state]))
        if rng.random() < 0.05:
            state = 1 - state
    counts = np.asarray(rows, dtype=float)[:, None]
    est = HSMM(n_states=2, emission="poisson", duration="negbin", r=2, **_FAST).fit(counts)
    assert est.n_features_in_ == 1
    assert est.means_.shape[0] == 2
    assert est.transmat_.shape == (2, 2)
    xs, zs = est.sample(40, random_state=1)
    assert xs.shape == (40, 1)
    assert set(np.unique(zs)) <= {0, 1}
    fc = est.forecast(counts, 5, n_sim=30)
    assert type(fc).__name__ == "ForecastResult"
    gamma = HSMM(n_states=2, duration="gamma", **{"estimation.restarts": 1, "estimation.max_iter": 40})
    x, _ = _data(4, 300)
    gamma.fit(x)
    assert gamma.predict(x).shape == (300,)


def test_e16_t01_covariate_columns_feed_the_transitions() -> None:
    """`covariate_columns` are split off `X`; the model has transition covariate coefficients."""
    x, z = _data(5, 500)
    cov = (z == 2).astype(float)[:, None] + 0.1 * np.random.default_rng(0).normal(size=(len(z), 1))
    est = HSMM(n_states=3, duration="geometric", covariate_columns=[1], **_FAST)
    est.fit(np.hstack([x, cov]))
    assert est.n_features_in_ == 2
    assert "transition.b" in est.result_.params
    assert est.predict(np.hstack([x, cov])).shape == (500,)
    with pytest.raises(ValueError, match="features"):
        est.predict(x)


def test_e16_t01_misuse_is_reported_and_a_refit_drops_stale_attributes() -> None:
    """Positional hmmlearn `lengths` in `score`, an unknown override key, stale `means_` after a refit."""
    x, _ = _data(6, 300)
    est = HSMM(n_states=2, duration="geometric", **_FAST).fit(x)
    with pytest.raises(ValueError, match="lengths="):
        est.score(x, [100, 200])
    with pytest.raises(ValueError, match="unknown configuration override"):
        HSMM(n_states=2, duration="geometric", **{"estmation.restarts": 1}).fit(x)
    assert hasattr(est, "transmat_")
    est.set_params(covariate_columns=[1])
    with pytest.raises(ValueError, match="covariate_columns"):
        est.fit(x)  # one column left after the split: no observation columns
    assert not hasattr(est, "transmat_")
    with pytest.raises(ValueError, match="non-negative"):
        HSMM(n_states=2, emission="poisson", duration="geometric").fit(-np.ones((20, 1)))


def test_e16_t01_import_hsmmkit_does_not_import_scikit_learn() -> None:
    """The extra stays lazy: `import hsmmkit` and `hsmmkit.interop` load no scikit-learn module."""
    import subprocess
    import sys

    code = (
        "import sys, hsmmkit, hsmmkit.interop;"
        "sys.exit(int(any(m.startswith('sklearn') for m in sys.modules)))"
    )
    assert subprocess.run([sys.executable, "-I", "-c", code], check=False).returncode == 0
