# scikit-learn interface: `hsmmkit.interop.sklearn.HSMM`

```bash
pip install 'hsmmkit[sklearn]'
```

```python
from hsmmkit.interop.sklearn import HSMM

model = HSMM(n_states=3, emission="gaussian", duration="negbin", r=3, random_state=0,
             **{"estimation.restarts": 4})        # dotted configuration overrides
model.fit(X, lengths=[300, 450, 250])             # X: (sum T_b, M), hmmlearn-style lengths
model.predict(X, [300, 450, 250])                 # Viterbi regimes, concatenated
model.predict_proba(X, filtered=True)             # smoothed (default) or filtered probabilities
model.score(X)                                    # total log-likelihood (the GridSearchCV default scorer)
```

| call | behaviour |
|---|---|
| `HSMM(n_states, emission, duration, r, topology, estimator, engine, covariance, covariate_columns, covariate_use, random_state, **config_overrides)` | stores the arguments only; the model is built in `fit` from a `ProjectConfig` with `clock: steps` and the data-driven starting values; `config_overrides` keys are dotted configuration paths (`"estimation.restarts": 4`, `"model.d_max": 80`) |
| `fit(X, y=None, *, lengths=None)` | `lengths` as in `hmmlearn` (`None`: one sequence); `y`: int regime labels, `-1` unknown, become allowed-state sets of the constraint layer; `covariate_columns` are split off `X` and feed the entry points `covariate_use` (default transitions; the rows are used as given, i.e. they must be the values known at the previous step); `sample_weight` raises `ValueError` |
| `predict(X, lengths=None, y=None)` | Viterbi regimes; a (partial) `y` constrains the decoding, a fully labelled `y` is returned unchanged |
| `predict_proba(X, lengths=None, filtered=False)` | smoothed or filtered probabilities `(sum T_b, N)` |
| `score(X, y=None, *, lengths=None)`, `score_samples(X, lengths=None)` | total log-likelihood; one-step predictive log-density per row |
| `decode(X, lengths=None)` | `(log-likelihood, regimes)` as in `hmmlearn` |
| `sample(n_samples, random_state)` | `(X, regimes)` from the fitted model (expanded engine, no covariates) |
| `forecast(X, horizon, lengths=None, n_sim=200)` | `ForecastResult` from the end of the last sequence (an extension) |

Fitted attributes: `result_` (the `FitResult`), `config_`, `spec_`, `n_features_in_`, `n_states_`, `means_` and
`transmat_` (jump probabilities) where the model has them. `random_state`: an int is `project.seed`; `None` is 0;
a `RandomState` / `Generator` contributes its next draw.

## Differences from `hmmlearn` (read before migrating)

* **`lengths` is keyword-only in `fit` and `score`.** scikit-learn passes `y` as the second positional argument
  (`GridSearchCV`, `Pipeline`, the estimator checks), so `fit(X, lengths)` of `hmmlearn` is
  `fit(X, lengths=lengths)`; a `lengths`-looking second argument raises an error that says so. `predict`,
  `predict_proba`, `decode` and `score_samples` keep `lengths` second.
* Observations are standardized by nothing: scale your data first when the emission needs it.
* Cross-validating a sequence model needs contiguous folds (pass explicit `(train, test)` index pairs as `cv`);
  random row splits break the sequences. Pipelines with transformers that change `lengths` are not supported.

## `check_estimator`

`tests/integration/test_e16_t01_sklearn.py` runs scikit-learn's `check_estimator` with these exclusions:

| check | reason |
|---|---|
| `check_no_attributes_set_in_init` | the free-form `config_overrides` are stored as one attribute |
| `check_dtype_object` | `y` is a regime label: the check's class labels exceed `n_states` |
| `check_methods_sample_order_invariance` | an HSMM is sequential: the order of the rows is data |
| `check_methods_subset_invariance` | an HSMM is sequential: the output of a batch is not the rows' own |
