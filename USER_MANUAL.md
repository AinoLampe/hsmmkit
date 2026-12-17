# hsmmkit User Manual

**Version 0.5.0** · hidden semi-Markov models in JAX · Python 3.13+

Written from the repository at commit `c4306f7` (`hsmmkit` 0.5.0). Examples marked **(run)** were executed against that
commit on a CPU machine; their output is from that run. Everything else is taken from the source and the
generated reference pages, which the manual cites where useful.

---

## Contents

**Part I: Core functionality**

1. [What hsmmkit does](#1-what-hsmmkit-does)
2. [Concepts and vocabulary](#2-concepts-and-vocabulary)
3. [Installation and verification](#3-installation-and-verification)
4. [Quick start](#4-quick-start)
5. [The configuration file](#5-the-configuration-file)
6. [Command-line reference](#6-command-line-reference)
7. [Python API reference](#7-python-api-reference)
8. [Result objects](#8-result-objects)
9. [Output files](#9-output-files)
10. [Exit codes and errors](#10-exit-codes-and-errors)

**Part II: Further details**

11. [Model components](#11-model-components)
12. [Estimators](#12-estimators)
13. [Data sources, clocks and preparation](#13-data-sources-clocks-and-preparation)
14. [Forecasting in depth](#14-forecasting-in-depth)
15. [Evaluation, model selection and validation](#15-evaluation-model-selection-and-validation)
16. [Online filtering and streaming](#16-online-filtering-and-streaming)
17. [Interoperability](#17-interoperability)
18. [Extending hsmmkit](#18-extending-hsmmkit)
19. [Reproducibility, devices and limits](#19-reproducibility-devices-and-limits)
20. [Troubleshooting](#20-troubleshooting)

**Appendices**

- [A. Registered components](#appendix-a-registered-components)
- [B. Documentation gaps found while writing this manual](#appendix-b-documentation-gaps)
- [C. Verification log](#appendix-c-verification-log)
- [D. Glossary](#appendix-d-glossary)

---

# Part I: Core functionality

## 1. What hsmmkit does

hsmmkit fits and uses **hidden semi-Markov models** (HSMMs). A sequence `y_1, …, y_T` is produced by a hidden
*regime* that stays in one state for a random *sojourn* (a run of steps), then jumps to another. Given data, hsmmkit
can:

| You want to… | Use |
|---|---|
| Fit a model (parameters, regime structure) | `fit` / `Project.fit` |
| Find the most likely regime at each step, the segments, and the uncertainty about them | `decode` / `Project.decode` |
| Forecast regime probabilities and the distribution of future values | `forecast` / `Project.forecast` |
| Simulate synthetic data from a model or from its configured values | `simulate` / `Project.simulate` |
| Process a live stream one observation at a time, with alerts | `stream` / `Project.online` |
| Judge forecasts and models out of sample | `backtest`, `cv`, `compare`, `compare --grid` |
| Quantify parameter uncertainty and check model fit | `bootstrap`, `pseudo_residuals`, `ppc` |
| Check the installation | `selftest` |

It is **domain-neutral**. The core knows no application: regimes can be activities, machine health states, market
regimes or anything else. Applications add components through registries (Part II, §18). The configuration is one
YAML file; the same configuration drives the command line and the Python API, and both produce the same artifacts.

---

## 2. Concepts and vocabulary

| Concept | Meaning | Set in |
|---|---|---|
| **Regime** | one of `N` hidden states | `model.n_states` |
| **Segment** | a maximal run of one regime, `(start, end, regime)`, `end` inclusive | `segments` in the outputs |
| **Emission** | the law of an observation given its regime (Gaussian, Poisson, …) | `model.emission` |
| **Duration** | the law of the sojourn length (geometric, gamma, …) | `model.duration` |
| **Transition** | which regime follows, optionally driven by covariates or restricted by a topology | `model.transition`, `model.topology` |
| **Engine** | the inference algorithm: `expanded` (regimes unrolled into phases) or `explicit` (segment recursion) | `model.engine` |
| **Estimator** | how parameters are fitted: `map`, `em`, `gem`, `vb`, `mcmc` | `estimation.method` |
| **Clock** | how observation times become step sizes `Δ_t`: `steps` or `calendar` | `data.clock` |
| **Support** | the kind of observation a family models: `real`, `count`, `binary`, `categorical` | set by the family |
| **Bundle** | a saved, self-describing model directory `<name>.hsmm/` | `fit` / `Project.save` |

Two index conventions matter when reading outputs:

* Code indices start at 0; the mathematical step `t` is code index `t − 1`.
* Segments and posterior paths use an **inclusive** `end`; windows, folds and slices use an **exclusive** `end`.

---

## 3. Installation and verification

hsmmkit requires **Python 3.13 or newer**.

```bash
pip install hsmmkit                          # core, CPU
pip install "hsmmkit[plot,sklearn,xarray]"   # optional integrations
pip install "hsmmkit[bayes]"                 # NumPyro / ArviZ sampling for MCMC
conda install -c conda-forge hsmmkit         # once the conda-forge package is published; Linux and macOS
```

Development from a checkout uses uv (`uv sync --all-groups`); pip is not supported for development.

| Extra | Adds | Needed for |
|---|---|---|
| `plot` | matplotlib | `hsmmkit.plot` helpers |
| `sklearn` | scikit-learn | `hsmmkit.interop.sklearn.HSMM` |
| `xarray` | xarray | the `xarray` data source; `to_xarray()` |
| `bayes` | numpyro, arviz | `estimation.method: mcmc` |
| `gpu` | jax[cuda12] (Linux) | `estimation.device: gpu` |
| `all` | plot, sklearn, bayes, xarray | everything above |

The `csv`, `parquet`, `numpy` and `pandas` sources need no extra. A missing extra fails with an `ImportError`
that names it, for example `pip install 'hsmmkit[xarray]'`.

**Verify the installation:**

```bash
hsmmkit selftest
```

This fits simulated data twice on your backend (about 1½ minutes on a cloud CPU) and exits non-zero unless every
fitted value is finite and the two fits are bitwise identical. **(run: passed.)**

**Note on CPU-only machines.** JAX may log a CUDA plugin traceback at start-up when no GPU exists. It is harmless;
`JAX_PLATFORMS=cpu` removes it.

**Import order.** `import hsmmkit` enables 64-bit floats for the whole process. Import `hsmmkit` before you create
any JAX arrays yourself, or hsmmkit raises a `NumericalError` for disabled x64.

---

## 4. Quick start

### 4.1 From the command line **(run)**

The preset `core/two_regime_gaussian` is a two-regime Gaussian example on a daily calendar grid, with its data.

```bash
hsmmkit presets write core/two_regime_gaussian work/ && cd work
hsmmkit validate-config two_regime_gaussian.yaml
hsmmkit fit two_regime_gaussian.yaml
hsmmkit decode two_regime_gaussian.yaml --model runs/two_regime_gaussian/two_regime_gaussian.hsmm
hsmmkit forecast two_regime_gaussian.yaml --model runs/two_regime_gaussian/two_regime_gaussian.hsmm --samples
```

What you get:

* `validate-config` prints a summary and writes the resolved configuration:
  `n_states: 2`, `engine: expanded`, `emission family: gaussian`, `duration family: geometric`, `warnings: (none)`.
* `fit` converged in about 26 seconds (155 iterations) with log-likelihood **4616.32** on 1500 rows.
  It writes the bundle `two_regime_gaussian.hsmm/` and `fit_report.json`.
* `decode` writes `posterior.parquet`, `segments.json` and `criteria.json`. The Viterbi path has 21 segments.
* `forecast` writes `forecast.parquet`, `forecast.json` and, with `--samples`, `forecast_samples.parquet`.

The output directory defaults to `project.output_dir` (here `runs/two_regime_gaussian/`). Override it with the
global option `--out DIR`, which goes **before** the command: `hsmmkit --out runs/x fit config.yaml`.

### 4.2 From Python **(run)**

```python
from hsmmkit import Project

project = Project.from_yaml("two_regime_gaussian.yaml", {"project.seed": 7})
data = project.load_data()            # PreparedDataset: 1500 rows
fit = project.fit(data)               # FitResult (MAP)
post = project.decode(fit, data)      # PosteriorResult
fc = project.forecast(fit, data, horizon=5, n_sim=200)   # ForecastResult
project.save(fit, "runs/two_regime.hsmm", data)          # bundle
fit2 = Project.load("runs/two_regime.hsmm")              # FitResult, no data needed
```

Verified outputs of this run: `fit.loglik` 4616.32 (converged), `post.filtered` shape `(1500, 2)`, `post.viterbi`
shape `(1500,)`, 21 segments, `fc.regime_probs` shape `(5, 2)`, `fc.samples` shape `(200, 5, 1)`, and a reloaded
bundle reproduces the log-likelihood.

### 4.3 Segmentation with labels **(run)**

The segmentation preset shows the full pipeline with supervision (partly labelled sessions), an explicit-duration
engine and sequence cross-validation. Its iteration count is reduced here to keep the run short:

```python
import os
from hsmmkit.inference.decode import decode
from hsmmkit.presets import write_preset
from hsmmkit.project import Project

write_preset("core/segmentation_gaussian_ltr", "work/")
os.chdir("work")
project = Project.from_yaml(
    "segmentation_gaussian_ltr.yaml", {"estimation.restarts": 1, "estimation.max_iter": 15}
)
batch = project.load_batch()                 # SequenceBatch: 50 sequences
fit = project.fit(batch)                     # GEM on the explicit engine
posts = decode(fit, batch, samples=100)      # one PosteriorResult per sequence
```

Verified: 50 sequences, `fit.estimator == "gem"`, converged, 50 posteriors. The guide's plotting calls (§17.4) work on
these results.

---

## 5. The configuration file

A project is one YAML file. It is validated by a strict schema (`extra="forbid"`): an unknown key is an error that
names its path. The schema is `schema_version: 1`.

### 5.1 The minimal working file (preset `two_regime_gaussian`) **(run)**

```yaml
schema_version: 1
project:
  name: two_regime_gaussian
  seed: 7
  output_dir: runs/two_regime_gaussian
  log_level: INFO

data:
  source:
    kind: csv
    path: data/two_regime.csv
    observation_columns: [x]
    time_column: date
  clock: calendar
  preparation:
    missing_observations: mask

model:
  n_states: 2
  engine: expanded
  initial_state: uniform
  emission:
    family: gaussian
    ito_correction: false
    params:
      mean:  {mode: free, init: [0.0003, -0.0006]}
      scale: {mode: free, init: [0.0076, 0.022], constraint: increasing}
  duration:
    family: geometric
    params:
      rate: {mode: free, init_mean_sojourn_steps: [100.0, 40.0]}
  transition:
    mode: jump
    order: 1

estimation:
  method: map
  restarts: 4
  max_iter: 500
  init: [rolling_kmeans, random]
  device: auto

forecast:
  horizon: 10
  n_sim: 1000
  covariate_forecaster: {type: freeze}
  quantiles: [0.05, 0.5, 0.95]

evaluation:
  metrics: [log_score, bic, icl]
  backtest:
    scheme: expanding
    initial_train_steps: 500
    refit_every_steps: 60
    horizons: [1, 5]

output:
  write: [posterior, forecast, backtest, report]
```

### 5.2 Sections and their keys

| Section | Required keys | Purpose |
|---|---|---|
| `project` | `name`, `seed`, `output_dir` (`log_level` optional, default `INFO`) | identity, seed, where outputs go |
| `data` | `source` | observations and their clock, covariates, preparation, sequences, labels |
| `model` | `n_states`, `emission`, `duration`, `transition` | the model structure |
| `estimation` | — (defaults shown in §5.5) | estimator, optimizer, restarts, device |
| `forecast` | `horizon`, `n_sim`, `quantiles` | forecast horizon, simulated paths, quantile levels |
| `evaluation` | `metrics` | metrics, backtest, cross-validation, grid, boundary tolerance |
| `output` | `write` | groups of artifacts (`posterior`, `forecast`, `backtest`, `cv`, `report`) |
| `online` | — | streaming: fixed-lag smoothing, alerts, online EM |

The full generated key reference, with every type and default, is in `docs/guide/config.md`. The sections below
explain the keys that matter most.

### 5.3 `data`

| Key | Default | Meaning |
|---|---|---|
| `source.kind` | required | `csv`, `parquet`, `numpy`, `pandas` (Python only), `xarray` |
| `source.path` | — | file to read (relative paths resolve against the config file) |
| `source.observation_columns` | — | the observed series; `M = len(...)` |
| `source.time_column` | none | timestamps (UTC); required for `calendar` |
| `source.sequence_column` | none | groups rows into independent sequences (§11.6) |
| `source.covariate_columns` | none | raw covariate columns |
| `source.dtype` | `float64` | `int64` for count data |
| `clock` | `steps` | `steps` (`Δ_t = 1`) or `calendar` (elapsed days / 365.25) |
| `covariates[]` | `[]` | covariate series: `name`, `column`, `transform` (`log`, `diff`, `pct`, `zscore`), `lag` (required), `missing` (`ffill`, `drop`, `error`), `max_staleness` (default 5), `use_in` (`transition`, `duration`, `emission`) |
| `preparation.observation_transform` | identity | `identity` or `diff` |
| `preparation.missing_observations` | `mask` | `mask`, `drop` or `error` |
| `preparation.standardize_covariates` | `true` | standardize with training-window statistics |
| `sequences.bucket_edges` | `[256, 512, 1024, 2048, 4096]` | padding buckets for several sequences |
| `labels` | none | partial supervision (§11.7) |

### 5.4 `model`

| Key | Default | Meaning |
|---|---|---|
| `n_states` | required | number of regimes `N` |
| `engine` | `expanded` | `expanded` (any duration; geometric and negative-binomial phases) or `explicit` (any duration pmf) |
| `d_max` | none | maximum sojourn length for the explicit engine (the pmf is truncated there) |
| `initial_state` | `uniform` | `uniform`, `stationary`, or `free` (learned initial law) |
| `initial_groups` | `shared` | `per_group` gives one initial law per data group |
| `topology` | `full` | `full`, `left_to_right`, `cyclic`, `{banded: k}`, `{matrix: [[…]]}` (§11.4) |
| `left_censored` | `false` | first segment started before the data (explicit engine) |
| `emission` | required | `family`, `params`, `covariates`, `covariance` (`diag`/`full`), `mixture`, `ar`, `blocks` |
| `duration` | required | `family` or `per_state`, `params`, `r` (phases), `covariates` |
| `transition` | required | `mode` (`jump` or `generator`), `order`, `covariates`, `prior` |
| `lattice` | none | grids for the multi-start initialization |

**Parameter entries** (in `params`, one per parameter) take a `mode`:

| `mode` | Meaning |
|---|---|
| `free` | estimated; `init` gives the starting value(s) |
| `fixed` | held at `values` |
| `tied` | equal to another parameter named by `tie` |
| `bounded` | estimated within `bounds: [lo, hi]` |
| `prior` | estimated with the `prior` distribution added to the objective |

Per regime, `init` and `values` take one entry per state. `init_mean_sojourn_steps` sets the starting mean sojourn
length in steps. `constraint: increasing` orders the regimes by that parameter (useful for scales, to avoid label
switching).

### 5.5 `estimation`

| Key | Default | Meaning |
|---|---|---|
| `method` | `map` | `map`, `em`, `gem`, `vb`, `mcmc` (§12) |
| `optimizer` | `lbfgs` | `lbfgs` or `adam` (MAP) |
| `max_iter` | 1000 | iteration limit per start |
| `tol_f`, `tol_g` | 1e-9, 1e-6 | objective and gradient tolerances |
| `restarts` | 8 | number of starts; the best finite objective wins |
| `init` | `[]` | start methods, cycled over the restarts (`random`, `rolling_kmeans`, `labels`, `lattice_jitter`). **Empty means every restart uses `random`.** |
| `use_priors` | `true` | include priors in the objective |
| `std_errors` | `false` | Hessian standard errors (MAP) |
| `device` | `auto` | `cpu`, `gpu`, `auto` (§19) |
| `diagnostics` | `[pseudo_residuals]` | add `pseudo_residuals` and/or `ppc` to `fit_report.json` |

### 5.6 `forecast`, `evaluation`, `output`

* `forecast.covariate_forecaster`: how future covariate values are produced: `freeze`, `scenario`, `bootstrap`, `ar`
  (§14.2). Required whenever the model uses covariates and `horizon > 1`.
* `evaluation.metrics`: a list of metric names (Appendix A lists all 21). Required.
* `evaluation.backtest`: a walk-forward scheme. `scheme` is `expanding` or `rolling`; the training window is
  `initial_train_steps` (rows) or `initial_train` (clock units; years under `calendar`), exactly one of them; `refit_every_steps`, `horizons`, `embargo_steps` (default 0).
* `evaluation.cv`: cross-validation, `splitter` (`sequence_kfold` or `walk_forward`), `folds` (default 5), `seed`.
* `evaluation.grid`: model-selection grid (§15.4).
* `output.write`: the artifact groups of the run. The `backtest` command always writes its files regardless.

### 5.7 Overrides

Any key can be overridden without editing the file:

* In Python: `Project.from_yaml(path, {"estimation.restarts": 1, "project.seed": 7})`. Overrides are validated like
  the YAML; a bad one raises `ConfigError` with the key as its path.
* On the command line: the global options `--seed`, `--device`, `--log-level` and `--out` (they override
  `project.seed`, `estimation.device`, `project.log_level` and the output directory). The resolved configuration
  records them.

### 5.8 Validation and the resolved file

`hsmmkit validate-config CONFIG` checks the file and prints a summary. It also writes **`config.resolved.yaml`**
with every default filled in, into the **output directory** (not next to the input file). Read that file to see
the effective configuration of a run.

---

## 6. Command-line reference

The CLI is `hsmmkit [GLOBAL OPTIONS] COMMAND [ARGS]`.

**Global options** (before the command; they apply to every command):

| Option | Overrides | Meaning |
|---|---|---|
| `--out DIR` | `project.output_dir` | output directory |
| `--offline` | — | do not access the network (only sources that have a network path are affected) |
| `--device cpu\|gpu\|auto` | `estimation.device` | compute device (§19.2) |
| `--seed INT` | `project.seed` | random seed |
| `--log-level LEVEL` | `project.log_level` | logging level |

Results go to files. Log lines (one structured event per line, such as `load_data_done`) are written to
**standard output**, the same stream as the command's own output: `validate-config` prints its summary there and
`stream` prints its JSON records there. Add `--log-level WARNING` to silence the informational lines, which matters
whenever you parse the output.

### 6.1 `validate-config`

*Purpose.* Check a configuration and show what it will build.
*Syntax.* `hsmmkit validate-config CONFIG_PATH`
*Arguments.* `CONFIG_PATH`: the YAML file.
*Output.* A summary on standard output; `config.resolved.yaml` in the output directory.
*Errors.* Exit 2 for an invalid configuration, with the offending key path.

### 6.2 `config-schema`

*Purpose.* Export the JSON Schema of the configuration, for editor completion and validation.
*Syntax.* `hsmmkit config-schema OUT_PATH [--config-class DOTTED.PATH]`
*Arguments.* `OUT_PATH`: destination file. `--config-class`: a `ProjectConfig` subclass of an application.
*Output.* A JSON Schema file. Family, init, metric, source and forecaster names appear as `enum`s of the components
registered at export time.

### 6.3 `fit`

*Purpose.* Load the data, prepare it, estimate the model, and save it.
*Syntax.* `hsmmkit fit CONFIG_PATH`
*Arguments.* `CONFIG_PATH`: the configuration. The estimator, restarts and device come from the file.
*Output.* In the output directory:

* `<name>.hsmm/`: the model bundle (§9.2);
* `fit_report.json`: objective, log-likelihood, convergence, iteration count, restart table, diagnostics;
* `prepared.parquet`, `prep_stats.json`, `provenance.json`: the prepared data and its snapshot identifiers;
* `config.resolved.yaml`.

*Errors.* Exit 2 (config), 3 (data), 4 (no finite fit).

### 6.4 `decode`

*Purpose.* Given a fitted bundle and the data, compute the regime posterior: filtered and smoothed probabilities,
the Viterbi path, its segments, and the information criteria.
*Syntax.* `hsmmkit decode CONFIG_PATH --model BUNDLE [--augmented] [--samples R]`
*Arguments.* `CONFIG_PATH` provides the data: the prepared dataset is read from the output directory when present, and otherwise prepared from the source. `--model`: the bundle
directory (required). `--augmented`: also write the state-level posterior. `--samples R`: draw `R` exact posterior
regime paths by forward filtering backward sampling.
*Output.* `posterior.parquet` (`time`, `filtered_0 … filtered_{N−1}`, `smoothed_0 …`, `viterbi`), `segments.json`
(`{start, end, regime}` runs, `end` inclusive), `criteria.json` (`loglik`, `aic`, `bic`, `icl`). With `--samples`:
`path_samples.parquet` and a `boundary_prob` column (probability that a new segment starts at each step).
With `--augmented`: `augmented.parquet`.

### 6.5 `forecast`

*Purpose.* Simulate future paths from the end of the data and summarize them.
*Syntax.* `hsmmkit forecast CONFIG_PATH --model BUNDLE [--horizon H] [--n-sim N] [--scenario CSV] [--samples]`
*Arguments.* `--horizon` (default `forecast.horizon`), `--n-sim` (default `forecast.n_sim`), `--scenario`: a CSV of
future covariate values for the `scenario` forecaster (in prepared units; columns not listed stay frozen),
`--samples`: also write every simulated path.
*Output.* `forecast.parquet` (long table, §9.3), `forecast.json` (summary and seed), `forecast_samples.parquet` with
`--samples`.

### 6.6 `simulate`

*Purpose.* Generate synthetic paths from the model, for testing, teaching or stress scenarios.
*Syntax.* `hsmmkit simulate CONFIG_PATH [--params config|model] [--model BUNDLE] [--steps T] [--n-paths P]`
*Arguments.* `--params config` (default) uses the configured starting values; `--params model` uses a fitted bundle
(then `--model` is required). `--steps` defaults to the dataset length; `--n-paths` defaults to 1. The time
covariates and `Δ_t` cycle through the dataset rows when `--steps` is longer. The explicit engine cannot be
simulated.
*Output.* `simulation.parquet` (`path`, `step`, `time`, `regime`, `phase`, `return`), `simulation_segments.json`.

### 6.7 `stream`

*Purpose.* Process rows one at a time with the online filter; emit regime probabilities and alert events as JSON
lines. Designed for live feeds and for replaying a file.
*Syntax.* `hsmmkit stream CONFIG_PATH --model BUNDLE [--input FILE|-] [--follow] [--state DIR] [--emit LIST] [--every K] [--strict]`
*Arguments.*

| Option | Default | Meaning |
|---|---|---|
| `--input` | `-` (stdin) | CSV file with a header: the observation columns, the time column if the clock uses one, and the raw covariate columns |
| `--follow` | off | keep reading a growing file (polls every 0.5 s) |
| `--state DIR` | none | resume from a state directory if it exists, and save the state on exit |
| `--emit` | `filtered,smoothed,events` | fields to print; `params` adds the online-EM parameters |
| `--every K` | 1 | print every K-th row (rows with events are always printed) |
| `--strict` | off | a malformed row is an error (exit 3) instead of a skipped row with a message on standard error |

*Output.* One JSON object per row on standard output:
`{"t": 100, "time": "2018-04-10T00:00:00.000000000", "filtered": [0.19, 0.81], "smoothed_lag": null, "events": []}`
(verified). `smoothed_lag` is `null` unless fixed-lag smoothing is configured (§16.3).

Verified: streaming the first 400 rows of the two-regime data with `--every 100` prints rows 100, 200, 300 and 400.
Because log lines also go to standard output (§6), add `--log-level WARNING` when you consume the JSON: verified, with
it standard output holds only the JSON records.

### 6.8 `backtest`

*Purpose.* Walk-forward evaluation: refit the model at each origin of the schedule in `evaluation.backtest`, forecast
the chosen horizons, and score the forecasts with the configured metrics.
*Syntax.* `hsmmkit backtest CONFIG_PATH`
*Output.* `backtest_metrics.parquet` (`fold`, `horizon`, `metric`, `value`), `backtest_folds.parquet` (the fold table
with fit times and fit summaries), `backtest_summary.parquet` (mean, standard deviation and count of each metric
across folds), `backtest.json`, and `report.md`. Details are in §9.5.
*Note.* The backtest refits in every fold. Use fewer `estimation.restarts` while you explore.

### 6.9 `cv`

*Purpose.* Score the model out of sample by cross-validation over sequences, or over a walk-forward split of one
sequence.
*Syntax.* `hsmmkit cv CONFIG_PATH`
*Requires.* `evaluation.cv` in the configuration.
*Output.* `cv_scores.parquet` (`fold`, `sequence`, `horizon`, `metric`, `value`), `cv_summary.parquet`,
`cv_folds.parquet`, and a *Cross-validation* section of `report.md`.

### 6.10 `compare`

*Purpose.* Tabulate several models side by side. Three modes:

1. several configurations (each is backtested): `hsmmkit compare a.yaml b.yaml`;
2. one configuration fitted with several estimators: `hsmmkit compare config.yaml --estimators map,em,vb`;
3. one configuration over a model-selection grid: `hsmmkit compare config.yaml --grid` (§15.4).

*Syntax.* `hsmmkit compare CONFIGS... [--estimators LIST] [--grid] [--allow-mixed] [--metric M]... [--reuse]`
*Options.* `--allow-mixed`: compare runs on different data snapshots (otherwise a mismatch exits 3 before anything is
fitted). `--metric M` (repeatable): keep only these metrics. `--reuse`: take a stored backtest instead of re-running.
*Output.* Default directory `runs/compare`. `compare.parquet` (one row per configuration: `config`, `n_free`,
`fit_time`, the in-sample criteria, and `<metric>@h<k>` out-of-sample values with `_sd` spreads) and `compare.md`,
which marks the best value of each metric whose direction is known. Grid mode writes `grid.parquet` and `grid.md`.
Estimator mode writes the table described in §12.4.

### 6.11 `bootstrap`

*Purpose.* Parametric-bootstrap standard errors and percentile intervals for every free parameter. Better than the
Hessian when regime visits are few or parameters sit near a boundary (§15.2).
*Syntax.* `hsmmkit bootstrap CONFIG_PATH --model BUNDLE [--R 200] [--refit-from mle|init] [--workers 1]`
*Arguments.* `--R`: replicates (default 200). `--refit-from mle` (default) starts each refit at the fitted optimum;
`init` uses the configured start methods, which also captures start-dependent local optima. `--workers`: processes
for the replicates (results do not depend on it).
*Output.* `bootstrap.parquet` (`parameter`, `index`, `estimate`, `se`, `lower`, `upper`, `hessian_se`, `ratio`),
`bootstrap.md`, and a *Bootstrap* section in `report.md`. Verified with `--R 4`: six parameter rows.

### 6.12 `selftest`

*Purpose.* Confirm that the installed package fits correctly and reproducibly on this machine.
*Syntax.* `hsmmkit selftest [--quick|--full] [--scenario R1 …]… [--seeds N]`
*Arguments.* Default `--quick` runs scenario R1 (a reduced `dt`-scaled Gaussian) and R7 (a reduced full-covariance
model). `--full` runs R1 to R11 at the quick sizes. `--scenario` (repeatable) selects scenarios and overrides
`--quick`. `--seeds N` repeats each scenario with consecutive seeds.
*Output.* For each run, the truth, the estimate and the tolerance, and the two decision checks. Exit 0 on success; 4
if a value is not finite or the two fits differ (§15.6). Verified: `selftest passed` after about 90 seconds.

### 6.13 `presets`

*Purpose.* Start from a validated example.

| Subcommand | Does |
|---|---|
| `presets list` | lists the registered presets with one-line descriptions |
| `presets show NAME` | prints the YAML of a preset |
| `presets write NAME DIRECTORY [--seed 0]` | writes the YAML and its synthetic data into `DIRECTORY` |

Presets available in the core: `core/segmentation_gaussian_ltr` (50 labelled sessions, left-to-right, explicit
durations, GEM, cross-validation), `core/two_regime_gaussian` (calm and turbulent regimes, daily calendar),
`core/counts_poisson_hazard` (reliability counts with an absorbing failed state, gamma sojourns, explicit engine),
`core/msar2_hamilton` (mean-adjusted Markov-switching AR(2), 1000 steps).

### 6.14 `plugins`

*Purpose.* Show which components are available, including those from installed plug-in packages.
*Syntax.* `hsmmkit plugins list [--kind KIND]`
*Output.* One line per component: kind, name, distribution, version, and status (`core`, `loaded`, or
`failed to load: …`). Verified: `hsmmkit plugins list --kind emission` lists the eight core emission families.

### 6.15 `new-family`

*Purpose.* Generate an installable plug-in package with a working placeholder component and passing contract tests.
*Syntax.* `hsmmkit new-family NAME [--kind emission|duration] [--dir .]`
*Output.* A directory `hsmmkit-NAME/` with a package, an entry point and tests (§18.2).

---

## 7. Python API reference

Import: `from hsmmkit import Project`. `Project` is the single entry point of the Python API. Each CLI command is a
thin wrapper over one of its methods (the CLI passes `write=True`).

**Writing.** Methods return their results and write files **only when `write=True`** is passed. Importing hsmmkit
or constructing a `Project` does no network access and writes nothing.

### 7.1 Constructing a project

```python
Project(config, *, config_dir=None, out_dir=None, offline=False)
Project.from_yaml(path, overrides=None, *, config_cls=None, out_dir=None, offline=False)
```

| Argument | Meaning |
|---|---|
| `config` | a validated `ProjectConfig` (for `Project(...)`) |
| `path` | the YAML file (for `from_yaml`); relative paths in it resolve against its directory |
| `overrides` | dotted keys, for example `{"estimation.restarts": 1}` |
| `config_dir` | directory relative paths resolve against (default: current directory) |
| `out_dir` | where `write=True` puts files (default: `project.output_dir`) |
| `offline` | replay the data cache without network access |

Returns a `Project`. Attributes: `config`, `out_dir`, `last_data` (the last prepared dataset), `last_fetched`
(the raw inputs of the last load).

### 7.2 Validation

**`validate(*, write=False) -> list[str]`**
*Purpose.* The configuration summary (the same lines `validate-config` prints).
*Writes.* With `write=True`, `config.resolved.yaml` to `out_dir`.
*Raises.* `ConfigError`.

### 7.3 Data

**`load_inputs(obj=None, *, offline=None) -> FetchedInputs`**
*Purpose.* Read `data.source` without preparing it. `FetchedInputs` holds the observations (`obs`) and covariates
(`covs`). Use it for a custom preparation or to pass raw inputs to `backtest`.
*Arguments.* `obj`: an in-memory object for the `numpy`, `pandas` and `xarray` sources (for example a DataFrame).
*Raises.* `ConfigError`, `DataError`, `ProviderError` in applications.

**`load_data(obj=None, *, offline=None, write=False) -> PreparedDataset`**
*Purpose.* Read and prepare the data in one call: the preparer is fitted on the initial training window only, and
then applied to all rows.
*Writes.* With `write=True`: `prepared.parquet`, `prep_stats.json`, `provenance.json`.
*Returns.* A `PreparedDataset` (§8.5).

**`is_multi_sequence() -> bool`**
True when `data.sequences` or `data.source.sequence_column` is set.

**`load_batch(obj=None, *, offline=None) -> SequenceBatch`**
*Purpose.* Read and prepare every sequence of a multi-sequence source.
*Returns.* A `SequenceBatch` (§8.6).

### 7.4 Fitting and scoring

**`fit(data=None, *, write=False) -> FitResult`**
*Purpose.* Estimate the configured model (method `estimation.method`) on `data`. The default data is `load_batch()`
for a multi-sequence configuration and `load_data()` otherwise.
*Arguments.* `data`: a `PreparedDataset` or `SequenceBatch`; `None` loads the configured source.
*Writes.* With `write=True`: the bundle `<out_dir>/<name>.hsmm`, `fit_report.json`, `config.resolved.yaml`.
*Returns.* A `FitResult` (§8.1).
*Raises.* `ConfigError`, `DataError`, `NumericalError` (no restart gave a finite fit), `PersistenceError`.

**`score(fit, data) -> ScoreResult`**
*Purpose.* The log-likelihood of `data` under `fit`, without refitting. Useful for held-out sets.
*Returns.* `ScoreResult` with `loglik` (total float) and `per_sequence` (a DataFrame `(id, T, loglik)`).

**`cross_validate(*, write=False) -> CVResult`**
*Purpose.* Cross-validation of the configured model (`evaluation.cv`). See §6.9.
*Writes.* With `write=True`: the `cv_*` files and the report section.

### 7.5 Saving and loading models

**`save(fit, path, data=None) -> Path`**
*Purpose.* Write a bundle. `data` is the dataset the model was fitted on (the bundle records data-derived facts);
it defaults to the dataset of the last `fit` or `load_data`.
*Raises.* `ConfigError` when no dataset is available; `PersistenceError` when the path cannot be written.

**`Project.load(path) -> FitResult`** (class method)
*Purpose.* Read a bundle back. No data is needed; the stored configuration rebuilds the model and the parameters are
checked against it.
*Raises.* `PersistenceError` for a malformed or newer bundle, or a missing extension package.

### 7.6 Decoding and forecasting

**`decode(fit, data, *, write=False, augmented=False, samples=0) -> PosteriorResult`**
*Purpose.* The regime posterior of `fit` on `data`: filtered and smoothed probabilities, Viterbi path, segments,
information criteria. The engine is built from the configuration, so decoding matches the fit.
*Arguments.* `samples`: number of exact posterior regime paths to draw (FFBS). `augmented`: write the state-level
posterior when `write=True`.
*Writes.* With `write=True`: the decode files (§9.4).
*Raises.* `NumericalError` (non-finite likelihood), `PersistenceError`.

The module-level function `hsmmkit.inference.decode.decode(fit, data, engine=None, *, samples=0, seed=0)` is the
same logic without the configuration: it accepts a `PreparedDataset` (returns one `PosteriorResult`) or a
`SequenceBatch` (returns a list, one per sequence). Pass a configured `engine` to reuse non-default chunking.

**`forecast(fit, data, *, horizon=None, n_sim=None, scenario=None, samples=False, write=False) -> ForecastResult`**
*Purpose.* Monte-Carlo forecast of `horizon` steps from the end of `data`.
*Arguments.* `horizon` and `n_sim` default to `forecast.horizon` and `forecast.n_sim`. `scenario`: a CSV path for
the `scenario` covariate forecaster. `samples`: keep the simulated paths in the output.
*Writes.* With `write=True`: `forecast.parquet`, `forecast.json`, and `forecast_samples.parquet` with `samples`.
*Returns.* A `ForecastResult` (§8.4).
*Raises.* `ConfigError` (invalid horizon, unusable scenario, covariates without a forecaster), `NumericalError`
(non-finite values, or `n_sim · horizon · M > 2·10⁸`).

### 7.7 Simulation

**`simulate(params="config", *, model=None, steps=None, n_paths=1, data=None, write=False) -> SimulationOutput`**
*Purpose.* Synthetic paths from the configured starting values (`params="config"`) or from a fitted model
(`params="model"`, which needs `model=` as a `FitResult` or a bundle path).
*Arguments.* `steps` defaults to the dataset length; `data` supplies `Δ_t` and covariates (default `load_data()`).
*Returns.* A `SimulationOutput` (§8.7).

### 7.8 Online filtering

**`online(fit, *, initial=None, lag=None, nominal_dt=None, group=None) -> OnlineSession`**
*Purpose.* A streaming session with the configured settings: `push` one row at a time, `push_many` a frame, read
`events`, `save`/`load` the state, `forecast` from the current state. See §16.
*Arguments.* `initial`: prepared history for a warm start. `lag`: fixed-lag smoothing delay (default `online.lag`).
`nominal_dt`: grid step for a cold start under a calendar clock. `group`: the initial-distribution group of the stream.
*Raises.* `ConfigError` for an unsupported model (the explicit engine is not supported online).

### 7.9 Model comparison and uncertainty

**`Project.compare(projects, *, allow_mixed=False, reuse=False, metrics=None, offline=False, overrides=None, out_dir=None, write=False) -> DataFrame`** (class method)
*Purpose.* Backtest each configuration (or reuse its stored result) and tabulate them. `projects` may mix `Project`s,
`ProjectConfig`s and config paths; paths are named by file stem, and `overrides` apply to paths only.
*Raises.* `DataError` (exit 3) when the snapshots differ and `allow_mixed` is false.

**`compare_estimators(estimators, data=None, *, write=False, out_dir=None) -> DataFrame`**
*Purpose.* Fit the same configuration with each estimator in `estimators` (for example `["map", "em", "vb"]`), with
the same data and seed. §12.5 describes the table.

**`compare_grid(*, write=False, out_dir=None) -> DataFrame`**
*Purpose.* The model-selection grid of `evaluation.grid` (§15.4).

**`backtest(data=None, hooks=(), *, write=False) -> BacktestResult`**
*Purpose.* Walk-forward backtest (§6.8). `data` takes the **raw** inputs (`load_inputs()`), not a prepared dataset,
because each fold refits the preparation.
*Writes.* With `write=True`: the backtest files and `report.md`. The metadata of the last run is kept in
`last_backtest_meta`.

**`bootstrap(fit, data, *, n_boot=200, refit_from="mle", workers=1, write=False) -> BootstrapResult`**
*Purpose.* Parametric-bootstrap standard errors (§6.11).

**`Project.selftest(*, seed=0, seeds=1, scenarios=None, full=False, device="cpu") -> SelftestResult`** (static method)
*Purpose.* The `selftest` command (§6.12).

### 7.10 Other entry points worth knowing

| Function | Module | Purpose |
|---|---|---|
| `fit(spec, data, cfg, seed, warm_start=None)` | `hsmmkit.estimation` | fit by `cfg.method`; dispatches to the registered estimator |
| `fit_map(...)` | `hsmmkit.estimation` | MAP fit directly |
| `build_model_spec(cfg, data) -> ModelSpec` | `hsmmkit.model.build` | assemble the model from the configuration and the data |
| `load_data(cfg.data, obj=None)` | `hsmmkit.data.sources` | `(ObservationSet, covariates)` from a source |
| `ModelStore.save(fit, path, cfg, data, extensions=…)`, `ModelStore.load(path, config_cls)` | `hsmmkit.persistence.store` | bundle I/O |
| `read_forecast(dir)`, `read_backtest(dir)` | `hsmmkit.persistence.results` | read stored results back, bit for bit |
| `MonteCarloForecaster(spec, space, engine, forecaster, cfg, clock_options=…)` | `hsmmkit.inference.forecast` | `.forecast(fit, data, horizon, n_sim, seed)` |
| `bootstrap_se(fit, data, R, seed, …)`, `bootstrap_lrt(fit0, fit1, data, R, seed, …)` | `hsmmkit.selection` | §15.2 |
| `pseudo_residuals(fit, data)`, `ppc(fit, data, R, seed, statistics=…)` | `hsmmkit.selection` | §15.3 |
| `cross_validate(cfg, raw, splitter, seed, preparer_factory)`, `run_grid(...)` | `hsmmkit.selection` | the engines behind the `Project` methods |
| `ExpandedOnlineFilter(fit)` | `hsmmkit.online` | the streaming filter (§16.1) |

---

## 8. Result objects

All result types are frozen dataclasses or pytrees. Arrays are JAX arrays unless noted; `to_pandas()` and
`to_xarray()` convert them (§17.2).

### 8.1 `FitResult`

| Field | Type | Meaning |
|---|---|---|
| `estimator` | `"map" \| "em" \| "gem" \| "vb" \| "mcmc"` | which estimator produced it |
| `params` | dict of arrays | constrained (natural-scale) parameters, keyed by name, e.g. `emission.mean`, `duration.rate`, `transition.pi_rows` |
| `uparams` | array `(n_free,)` | unconstrained parameter vector (flattened with the parameter manager) |
| `objective` | float | the minimized objective (negative log-posterior for MAP) |
| `loglik` | float | log-likelihood at the returned parameters |
| `restarts` | DataFrame | one row per start: `restart`, `init_method`, `objective`, `loglik`, `n_iter`, `converged`, `wall_s` |
| `converged` | bool | whether the best start converged |
| `n_iter` | int | iterations of the best start |
| `std_errors` | dict or None | standard errors when `estimation.std_errors` is set (MAP) |
| `diagnostics` | dict | restart dispersion, regime occupancy, pseudo-residual tests, timings, and the estimator's own diagnostics |
| `spec` | `ModelSpec` | the model structure |
| `prep_stats` | `PrepStats` | the preparation statistics the model was fitted with |
| `config_resolved` | dict | the resolved configuration |
| `posterior_samples` | ArviZ object or None | MCMC draws (not saved in a bundle) |
| `pruned_states` | tuple of int | VB: regimes with expected occupancy below `estimation.vb.prune_below` |

Properties and methods: `elbo` (VB only: the final ELBO; `None` otherwise), `to_pandas()` (long table
`name, index, value, se`), `to_xarray()`.

### 8.2 `PosteriorResult`

| Field | Shape | Meaning |
|---|---|---|
| `times` | `(T,)` | the time of each observation |
| `filtered` | `(T, N)` | `P(regime_t given y_1:t)` |
| `smoothed` | `(T, N)` | `P(regime_t given y_1:T)` |
| `viterbi` | `(T,)` | the most likely regime path |
| `segments` | list of `(start, end, regime)` | run-length encoding of `viterbi`; `end` inclusive |
| `augmented` | `Posterior` | state-level forward/backward quantities (not saved in files) |
| `loglik` | float | log-likelihood of the data under the model |
| `aic`, `bic`, `icl` | float | information criteria (ICL is `NaN` for several sequences) |
| `path_samples` | `(R, T)` or None | exact posterior regime paths (`samples=R`) |
| `boundary_prob` | `(T,)` or None | probability that a new segment starts at `t` (from the path samples) |
| `pruned_states` | tuple of int | regimes a VB fit reports as unused |

For a batch of sequences, `decode` returns a list of these, one per sequence, each with its original length.

### 8.3 `ScoreResult`

`loglik` (float): total log-likelihood. `per_sequence` (DataFrame): columns `id`, `T`, `loglik`.

### 8.4 `ForecastResult`

| Field | Shape | Meaning |
|---|---|---|
| `origin_time` | datetime64 | the last observed time |
| `horizon_times` | `(h,)` | timestamps of the forecast steps (weekday calendar for `calendar` clocks) |
| `regime_probs` | `(h, N)` | the probability of each regime at each step; rows sum to 1 |
| `samples` | `(n_sim, h, M)` | simulated per-step values |
| `cum_quantiles` | `(h, Q, M)` | quantiles of the **cumulative** value from the origin |
| `mean`, `var` | `(h, M)` | mean and variance of the cumulative value |
| `quantile_levels` | tuple | the levels of `forecast.quantiles` |
| `covariate_forecaster` | str | the forecaster used (`none` without covariates) |
| `seed` | int | the seed; the result is bitwise reproducible per seed |

Methods: `to_pandas(series_names=None, samples=False)`, `to_xarray(...)`, `ForecastResult.from_xarray(ds)`.

### 8.5 `PreparedDataset`

The only object the model consumes. Fields: `times` (datetime64, or int64 step index for `steps` data without
timestamps), `observations` `(T, M)`, `dt` `(T,)` (clock units, > 0), `mask` `(T, M)` (True = observed),
`cov_transition`, `cov_duration`, `cov_emission` (lagged, standardized covariates, or `None`), `cov_names`, `clock`,
`nominal_dt` (median step), `prep_stats`, `snapshot_ids`, and optional `support`, `n_categories`, `labels`,
`boundaries`, `group`. `window(start, end)` slices `[start, end)` without refitting the preparation.

### 8.6 `SequenceBatch`

`sequences` (a tuple of `PreparedDataset`, one per sequence), `bucket_edges`, `ids`. `padded()` gives stacked arrays
of shape `(B, T_max, …)` with padding that does not change results; `unpad` returns the per-sequence arrays.

### 8.7 `SimulationOutput`

`times` `(T,)`, `regimes` `(P, T)`, `phases` `(P, T)` (1-based phase within the regime), `values` `(P, T, M)`,
`segments` (per path, a list of `(start, end, regime)`).

### 8.8 `BacktestResult`

`folds` (the fold table), `metrics` (long table `fold, horizon, metric, value`), `summary` (mean, standard deviation
and count across folds), and `extras` (one frame per origin hook, keyed by hook name). `read_backtest(dir)` restores it with the stored metadata.

### 8.9 Other results

* `CVResult`: `folds` (sizes and fit summary per fold), `scores` (long: `fold, sequence, horizon, metric, value`) and `summary` (mean and standard deviation across folds).
* `BootstrapResult`: `table` (one row per parameter element: `parameter, index, estimate, se, lower, upper,
  hessian_se, ratio`) and `n_failed` (refits excluded).
* `LRTResult`: `statistic`, `p_value` (the bootstrap likelihood-ratio test).
* `ResidualResult`: `table` (per series: `n`, Shapiro–Wilk `W` and `p`, Ljung–Box `p` of `r` and `r²`) and `qq`.
* `PPCResult`: `table` (`statistic, element, observed, rep_mean, rep_lower, rep_upper, p`).
* `OnlineState`, `OnlineSession`, `AlertEvent`: §16.

---

## 9. Output files

Every command writes into the output directory (`--out`, or `project.output_dir`). Tables are parquet with the
schemas shown; `time` columns are UTC `timestamp[ns]`.

### 9.1 Overview

| Command | Files |
|---|---|
| `validate-config` | `config.resolved.yaml` |
| `fit` | `<name>.hsmm/`, `fit_report.json`, `prepared.parquet`, `prep_stats.json`, `provenance.json`, `config.resolved.yaml` |
| `decode` | `posterior.parquet`, `segments.json`, `criteria.json`; with `--samples`: `path_samples.parquet`; with `--augmented`: `augmented.parquet` |
| `forecast` | `forecast.parquet`, `forecast.json`; with `--samples`: `forecast_samples.parquet` |
| `simulate` | `simulation.parquet`, `simulation_segments.json` |
| `stream` | JSON lines on standard output; `--state DIR` holds the saved state |
| `backtest` | `backtest_metrics.parquet`, `backtest_folds.parquet`, `backtest_summary.parquet`, `backtest.json`, `report.md` |
| `cv` | `cv_scores.parquet`, `cv_summary.parquet`, `cv_folds.parquet`, report section |
| `compare` | `compare.parquet`, `compare.md` (default `runs/compare`); grid: `grid.parquet`, `grid.md` |
| `bootstrap` | `bootstrap.parquet`, `bootstrap.md`, report section |
| `selftest` | none |

### 9.2 The model bundle `<name>.hsmm/`

| File | Content |
|---|---|
| `manifest.json` | bundle version (2), package and extension versions, JAX version, backend, devices, creation time, seed, schema version |
| `config.resolved.yaml` | the full resolved configuration |
| `spec.json` | the model structure (`n_states`, `n_series`, `order`, `d_max`, `engine`, family names and classes, `r`), build inputs from the data (covariate names, clock, nominal step) and expected parameter names and shapes |
| `params.safetensors` | constrained parameters (`theta`) and unconstrained `u` (`__u__`), float64 |
| `prep_stats.json` | standardization statistics and covariate transforms and lags |
| `provenance.json` | the data snapshot identifiers |
| `fit_report.json` | objective, log-likelihood, convergence, restart table, diagnostics, standard errors |
| `extensions/<name>.json` | payloads of extension packages (opaque to the core) |

Loading a bundle rebuilds the model from the configuration and checks the stored parameters against it. On the same
backend a reloaded model reproduces the log-likelihood bit for bit. Bundles of version 1 (0.1.x and 0.2.x) still
load; saving always writes version 2. Posterior draws of an MCMC fit are not stored; only the means are.

### 9.3 `forecast.parquet`

Long format; `value` is the cumulative value for `quantile`, `mean` and `var` rows.

| Column | Type | Meaning |
|---|---|---|
| `origin_time` | timestamp | last observed time |
| `horizon_time` | timestamp | time of the forecast step |
| `step` | int64 | 1-based forecast step |
| `kind` | string | `regime_prob`, `quantile`, `mean` or `var` |
| `key` | string | regime index (`regime_prob`), quantile level (`quantile`), series index (`mean`, `var`) |
| `series` | int64 | series index `m` (0 for `regime_prob`) |
| `value` | float64 | the value |

Verified (horizon 10, two regimes, three quantile levels, one series): 70 rows = 20 regime rows + 30 quantile rows +
10 mean + 10 variance rows. `forecast_samples.parquet` (with `--samples`) has `path`, `step`, `series`, `value`.

### 9.4 `posterior.parquet`, `segments.json`, `criteria.json`

`posterior.parquet`: `time`, `filtered_0 … filtered_{N−1}`, `smoothed_0 … smoothed_{N−1}`, `viterbi`. For
`N = 2` this is six columns and `T` rows (verified: 1500 rows). `segments.json`: a list of `{start, end, regime}`
(`end` inclusive; verified). `criteria.json`: `loglik`, `aic`, `bic`, `icl`.

### 9.5 Backtest files

| File | Content |
|---|---|
| `backtest_metrics.parquet` | long: `fold`, `horizon`, `metric`, `value`; a dict-valued metric is spread as `<metric>.<key>` |
| `backtest_folds.parquet` | the fold table: train and test index ranges (the end is exclusive), their timestamps, `fit_time`, and the fit summary (`objective`, `loglik`, `converged`, `n_iter`, `restart_gap`) |
| `backtest_summary.parquet` | `horizon`, `metric`, `mean`, `sd`, `n` across folds |
| `backtest.json` | configuration, seed, snapshot identifiers, number of free parameters, package versions, wall time (read by `compare --reuse`) |
| `report.md` | header, model, fit, diagnostics (with warnings), backtest summary, timings |

A row with `horizon == 0` holds the in-sample criteria of each fold's fit and the metrics that origin hooks add.

### 9.6 `compare.parquet` and `compare.md`

One row per configuration: `config`, `n_free`, `fit_time`, then the in-sample criteria (`bic`, `icl`, at horizon 0),
then `<metric>@h<k>` for each out-of-sample metric and horizon, with its across-fold standard deviation in
`<column>_sd`. `compare.md` shows `mean ± sd` and marks the best value of each metric whose direction is known:
lower is better for `crps`, `rmse`, `mae`, `aic`, `bic`, `icl`; higher is better for `log_score` and
`log_score_mixture`.

### 9.7 Cross-validation and grid files

* `cv_scores.parquet`: `fold`, `sequence`, `horizon`, `metric`, `value`. `cv_summary.parquet`: mean, sd and count
  across folds. `cv_folds.parquet`: sizes, fit time and fit summary per fold.
* `grid.parquet` (§15.4): `cell`, the axis values, `loglik`, `n_free`, `aic`, `bic`, `icl`, `cv_log_score`,
  `cv_crps`, `min_occupancy`, `objective_spread`, `wall_s`, `converged`, `n_iter`, `skipped_reason`, `recommended`.

### 9.8 Bootstrap and simulation files

* `bootstrap.parquet`: `parameter`, `index`, `estimate`, `se`, `lower`, `upper`, `hessian_se`, `ratio`
  (`ratio = se / hessian_se`, when the Hessian is available).
* `simulation.parquet`: `path`, `step`, `time`, `regime`, `phase`, `return` (`return_0 … return_{M−1}` when
  `M > 1`). `simulation_segments.json`: the segments of each path.

---

## 10. Exit codes and errors

| Exit | Error class | Typical cause |
|---|---|---|
| 0 | — | success |
| 1 | `PersistenceError`, or any unexpected error | unwritable output directory, malformed or newer bundle; rerun with `--log-level DEBUG` for the traceback |
| 2 | `ConfigError` | invalid or inconsistent configuration; unknown key; bad option value; a feature not available |
| 3 | `DataError`, `ConstraintError` | too few rows, unusable gaps, snapshots that differ in `compare`, impossible labels or boundaries |
| 4 | `NumericalError` | non-finite values, x64 disabled, `--device gpu` without a GPU, no finite fit, too large a forecast |

Every error message names the configuration path or the array it concerns, for example
`model.duration.r[2]: …`. In Python, all errors derive from `hsmmkit.utils.errors.HsmmkitError` and carry the
`path=` attribute:

```python
from hsmmkit.utils.errors import ConfigError, DataError, NumericalError, PersistenceError

try:
    fit = project.fit(data)
except NumericalError as err:
    print(err)          # message names the restart table to check
```

---

# Part II: Further details

## 11. Model components

### 11.1 Emission families

An emission family defines how an observation is generated given its regime. The core families (verified with the
registry, §Appendix A):

| Family | Support | Parameters | Notes |
|---|---|---|---|
| `gaussian` | `real`, any `M` | `mean`, `scale` (diagonal) or `covariance: full` (Cholesky) | optional `scale_by_dt` and `ito_correction` (scaling with the step size); covariate links on mean and log scale; closed-form M-step; conjugate priors |
| `student_t` | `real` | univariate `m`, `s`, `nu`; or joint `mean`, `scale`/`chol`, `nu` | heavy tails; estimated by MAP or numerical M-steps |
| `poisson` | `count` | rate per unit exposure | exposure is `Δ_t`, so counts scale with the clock |
| `bernoulli` | `binary` | logit link | closed-form M-step |
| `categorical` | `categorical` | softmax probabilities over `n_categories` | category order is arbitrary, so its residuals are only reported |
| `msar` | `real` | Markov-switching autoregression `MS-AR(p)` | `model.emission.ar: {p, form}`; `form: mean_adjusted` (Hamilton) for `p ≤ 2`; own lags are built by the preparer |
| `mixture` | any real base | per-regime finite mixture with `components` copies of `base` | |
| `product` | blocks | independent blocks of series, each with its own family | series with different supports |

Emission parameters use the modes of §5.4. Covariate links go in `model.emission.covariates`: `mean`, `log_scale`,
`drift`, `log_vol`. Each entry is a covariate name; the covariate must be declared in `data.covariates`.

### 11.2 Duration families

| Family | Representation | Explicit engine | Parameters |
|---|---|---|---|
| `geometric` | phase (one phase) | yes | `rate` (per-step exit probability) |
| `negbin` | phase (`r` phases, shifted negative binomial) | yes | `rate`, with `r` phases set in `duration.r` |
| `gamma` | explicit pmf on `1 … d_max` | **required** | `shape`, `scale` |
| `weibull` | explicit | required | `shape`, `scale` |
| `lognormal` | explicit | required | `mu_log`, `sd_log` |
| `poisson` | explicit | required | `kappa` |
| `nonparametric` | explicit | required | `logits` (a free pmf) |

Phase families (`geometric`, `negbin`) run on either engine. Explicit families need `model.engine: explicit`, and
`model.d_max` sets the truncation. The engine warns when more than `10⁻⁶` of the mass is cut or `d_max` is below twice
the mean sojourn.

`model.duration.per_state` gives each regime its own family (for example geometric for one regime and gamma for
another); it requires the explicit engine. `duration_dependent_jumps: true` lets the jump probabilities depend on the
length of the segment being left (explicit engine only). `duration.covariates` links durations to covariates.

Two facts matter for interpretation:

* Parameters are in **clock units**: per step under `steps`, per year (365.25 days) under `calendar`. The library never
  mixes units within one model.
* The explicit engine assumes a regular grid. For an irregular step it substitutes the nominal step and warns; use the
  expanded engine for irregular spacing.

**Expanded or explicit?** Use `expanded` (the default) for geometric and negative-binomial durations and for any
model with covariates on the emission or transition: it is linear in `T`. Use `explicit` when the sojourn law is
not geometric or negative binomial, for example gamma sojourns, per-regime families, left-censoring, or
duration-dependent jumps. Its memory is `T · N · d_max` unless it is chunked (§19.4).

### 11.3 Transitions

`model.transition` decides which regime follows:

* `mode: jump` (default): the probability of jumping to each other regime when a sojourn ends. Rows are a probability
  vector each (softmax of logits).
* `mode: generator`: the transitions are parametrized by continuous-time rates (a generator matrix) instead of jump probabilities.
* `order`: `1` by default; higher orders make the jump depend on the previous regimes (memory tuples).
* `duration_conditioning`: `current` gives one duration parameter per regime; `pair` gives one per ordered pair of regimes,
  so the sojourn law can depend on where the process goes next.
* `covariates`: names of covariates that drive the jump logits (a logit link).
* `prior`: a prior on the jump parameters: `normal`, `lognormal`, `dirichlet` or `lkj`, with `sd`, `alpha` or `eta`.
  `coef_prior_sd` sets the default standard deviation of the covariate coefficients.

### 11.4 Topology and absorbing states

`model.topology` restricts which jumps are allowed:

| Value | Allowed jumps |
|---|---|
| `full` (default) | to any other regime |
| `left_to_right` | to any later regime (`j > i`); the last regime is absorbing |
| `cyclic` | to the next regime, wrapping around |
| `{banded: k}` | to regimes within `k` positions (the distance between `i` and `j` is at most `k`, and `j ≠ i`) |
| `{matrix: [[0/1, …], …]}` | an explicit `N × N` 0/1 matrix with a zero diagonal |

A regime with no allowed target is **absorbing**: it never leaves, and its last segment is right-censored. The
explicit posterior then needs `d_max ≥ T`. `left_censored: true` (explicit engine) treats the first segment as having
started before the data, with a residual-life sojourn; the expanded engine instead uses the stationary initial law.

### 11.5 Initial distributions

`model.initial_state` chooses the law of the first regime: `uniform`, `stationary` (the stationary law of the jump
matrix), or `free` (estimated, a parameter `initial.logits`). `initial_groups: per_group` (with `free`) gives one
initial law per group in `data.sequences.group_by`.

### 11.6 Several sequences

Independent sequences (sessions, subjects, units) of different lengths form a `SequenceBatch`. Name the identifying
column in the source:

```yaml
data:
  source: {kind: parquet, path: data/windows.parquet, observation_columns: [x, y], sequence_column: session_id}
  sequences:
    bucket_edges: [256, 512, 1024]
```

The log-likelihood is the sum over sequences; posteriors, Viterbi paths and segments come back per sequence with their
original lengths. Padding to length buckets bounds recompilation: one compiled program per `(B, T_bucket)` shape, and
padded steps change nothing (padding invariance to `10⁻¹²`). Cross-validation over whole sequences is
`evaluation.cv.splitter: sequence_kfold`.

### 11.7 Supervision: labels and boundaries

`data.labels` gives full or partial knowledge of the regimes:

```yaml
data:
  labels:
    source: column           # or: file
    column: activity          # regime ids 0..N-1; NaN or -1 = unlabelled
    boundaries:
      must_switch_at: [120]         # a regime change between steps 119 and 120
      must_not_switch_at: [40, 41]  # no change at those steps
estimation:
  init: [labels, random]
```

* With `source: file`, the file (parquet or CSV) has `sequence_id` (optional for one sequence), `t` (0-based row within
  the sequence) and `regime` (or `allowed`, a bitmask when `allowed_sets: true`).
* Labels act as a mask on the state paths. A likelihood of zero (for example two must-switch steps closer than the
  minimum duration allows) raises `ConstraintError` with the step; the CLI exits with 3.
* `init: labels` starts the optimizer from the labelled steps: per-regime means and scales, label-change counts for
  the jump matrix, and mean lengths of complete label runs for the durations. Regimes without labels fall back to
  `random`, with a warning.
* A constrained likelihood is a likelihood of the data **and** the constraints. Do not compare it with an
  unconstrained fit.

### 11.8 Covariates

Covariates enter through three **entry points**: `transition`, `duration` and `emission`. Declare them once in
`data.covariates` and then use the name where needed:

```yaml
data:
  covariates:
    - name: vix_log
      source: {kind: csv, path: data/vix.csv, observation_columns: [vix]}
      transform: [log]
      lag: 1                     # the value at step t-1 is used at step t
      missing: ffill
      max_staleness: 5
      use_in: [transition, emission]
model:
  transition:
    covariates: [vix_log]
```

* `lag ≥ 1` keeps the model causal: the covariate row `t` is known at the end of step `t − 1`.
* `transform` is applied before standardization; standardization uses the training window only.
* `missing` says what happens to a missing covariate value: `ffill` carries the last value forward, `drop` removes the row,
  `error` stops. `max_staleness` (default 5) bounds how old a carried-forward value may be.
* Covariates are **not** forecast by the model itself; forecasting needs a covariate forecaster (§14.2).

---

## 12. Estimators

`estimation.method` selects one of five estimators. They share the model, the data contract and the `FitResult`, so a
model fitted by any of them can be decoded, forecast, backtested and saved.

| | MAP (`map`) | EM (`em`) | GEM (`gem`) | VB (`vb`) | MCMC (`mcmc`) |
|---|---|---|---|---|---|
| Returns | one posterior mode | one maximum (of the likelihood, or of the posterior with `use_priors`) | the same, for explicit durations | posterior approximation, posterior means | posterior draws (ArviZ), means and SDs |
| Engine | expanded or explicit | expanded | explicit | expanded | NUTS: both; Gibbs: expanded |
| Needs | differentiable objective | closed-form or ECM-able blocks | non-geometric durations, explicit engine | conjugate blocks (others stay point estimates) | NUTS: priors on every free parameter; Gibbs: all blocks conjugate |
| Cost | one forward-backward pass and its gradient per iteration | one E-step per iteration | one explicit E-step per iteration | one E-step per iteration | NUTS: `2^depth` gradient evaluations per draw |
| Outputs | `std_errors` (optional) | `loglik_trace` | `loglik_trace` | `elbo`, `q_params`, `pruned_states` | `posterior_samples`, `r_hat`, `ess_bulk`, `ess_tail`, divergences |
| Use it when | fast point estimates; you want the Hessian | the model is near-conjugate and you want a monotone route; MAP is slow | sojourns are not geometric or negative binomial | you want uncertainty quickly, or to prune unused regimes | you need honest uncertainty, small samples, or a check on VB |

**Rules of thumb.**

* Start with `map`, the default. Add `restarts` when the likelihood is multimodal. `em` with `tempering` is the alternative
  when MAP's optimizer struggles.
* `vb` reports `pruned_states` (regimes with expected occupancy below `prune_below`). Fit with too many regimes once,
  and read which ones the data do not use.
* `mcmc` with `sampler: gibbs` is fast but needs fully conjugate models; `sampler: nuts` handles everything MAP
  handles. Both need the `bayes` extra.

### 12.1 Configuration

```yaml
estimation:
  method: em
  em:
    tempering: {enabled: true, beta0: 0.3, steps: 10}   # deterministic annealing
    warm_start_from: map
  restarts: 4
```

```yaml
estimation:
  method: mcmc
  mcmc: {sampler: nuts, chains: 4, warmup: 1000, draws: 1000, target_accept: 0.8}
```

`estimation.em.ecm.inner_iter` (default 5) sets the BFGS steps for blocks without a closed-form M-step.
`estimation.vb.prune_below` (default 0.01) and `estimation.vb.max_iter` (default 500) control VB.

### 12.2 Restarts and initialization

Each restart uses a start method and its own seed, `key_for(seed, restart)`. Restarts run in a deterministic order;
the best finite objective wins. If no per-regime location or scale identifies the labelling, the winner is relabelled
by ascending `emission.scale`, with a warning. The available start methods are `random`, `rolling_kmeans` (windows of
the data clustered into regimes; the preset default), `labels` (from supervision) and `lattice_jitter` (a grid of
candidate values from `model.lattice`).

### 12.3 Diagnostics

`fit_report.json` carries the restart table and a `diagnostics` section with warnings where relevant:

* `restart_dispersion`: the two best restarts differ by more than 1 %. The likelihood is multimodal; raise `restarts`.
* `regime_occupancy`: a regime holds less than 2 % of the steps. Too many regimes, or fixed parameters that do not fit.
* `label_switching_risk`: regimes may have been permuted during estimation.
* `pseudo_residuals`, `ppc`: adequacy checks (§15.3).

### 12.4 Choosing among them with data

`compare_estimators` (or `hsmmkit compare CONFIG --estimators map,em,vb`) fits the same configuration with each
estimator on the same data and seed and writes `compare.parquet` and `compare.md`:

| Column | Meaning |
|---|---|
| `estimator` | `map`, `em`, `gem`, `vb` or `mcmc` |
| `loglik` | log-likelihood at the returned parameters |
| `objective`, `elbo` | the minimized quantity; `elbo` for VB only |
| `n_params`, `bic`, `icl` | free parameters and information criteria |
| `wall_s`, `n_iter`, `converged` | cost and convergence |
| `max_abs_dtheta_vs_map` | largest parameter difference from the MAP fit |

### 12.5 Agreement between estimators

The generated parity table (`docs/generated/estimator_parity.md`) checks that the estimators agree where theory says
they must: EM and GEM reach MAP's optimum without priors (log-likelihood relative difference ≤ 10⁻⁶), VB's posterior
means approach MAP for large `T` (relative difference ≤ 2 %), and Gibbs and NUTS agree under identical priors.

---

## 13. Data sources, clocks and preparation

### 13.1 Sources

| Kind | Reads | Notes |
|---|---|---|
| `csv` | a CSV file | header row; `observation_columns`, optional `time_column`, `sequence_column`, `covariate_columns`, `dtype` |
| `parquet` | a parquet file | same options as CSV |
| `numpy` | `.npy` (observations only) or `.npz` with `observations` and optional `times`, `covariates`, `covariate_names`, `sequence_ids` | also accepts an in-memory dict |
| `pandas` | an in-memory DataFrame (Python API only) | `Project.load_inputs(obj=frame)`; YAML without an object is a `ConfigError` |
| `xarray` | an `xarray.Dataset`, or a `.nc`/`.zarr` store | observations are data variables, time and sequence are coordinates; extra `xarray` |

Time columns are parsed as UTC. Timestamps that do not strictly increase raise `DataError`, naming
`data.source.time_column`. A missing column raises `DataError` naming the column. Each source returns an
`ObservationSet` (`series_names`, `times`, `values` `(T0, M)`, `sequence_ids`, `snapshot_id`) and covariate series.

**Snapshot identifiers.** Each source computes a SHA-256 snapshot identifier from its file bytes (or from the columns
and arrays of in-memory data). The identifiers go into `provenance.json`, the bundle, and every result. Two runs with
the same identifiers used the same data.

### 13.2 Clocks

A clock turns the time stamps into the step sizes `Δ_t` that every emission and duration receives, and continues the
grid for forecasts.

| Clock | `Δ_t` | Time column | Parameters are |
|---|---|---|---|
| `steps` (default) | `1` | optional | per step |
| `calendar` | elapsed days / 365.25 | required | per year (365.25 days) |

Applications can register further clocks (§18). A `calendar` grid is flagged irregular when `max Δ_t / min Δ_t > 1.5`
(weekends in daily data trigger this); the explicit engine then uses the nominal step and warns.

### 13.3 Preparation

The `Preparer` turns observations and covariates into a `PreparedDataset`. It is domain-neutral.

* **Observation transforms.** `identity` (default) and `diff` (`y_t = x_t − x_{t−1}`); a transform that drops leading
  rows is handled so that every row has a spacing.
* **Missing observations.** `mask` (default): kept, with `mask = False`; `drop`: rows where the first series is missing
  are removed, together with their covariates; `error`: the first missing value raises `DataError`.
* **Supports.** The family determines the support, and the data are checked against it: `real` (finite),
  `count` (non-negative integers), `binary` (0 or 1), `categorical` (in `[0, n_categories)`). A violation names the row
  and series.
* **Standardization.** Covariates (and, with `standardize_observations` for real data, observations) are standardized
  with the training window's mean and standard deviation. `PrepStats` keeps the statistics, so forecasts and online
  streams use the same scale.
* **Time-less data.** Without timestamps the step index is the time axis; covariates are aligned by row, and lags and
  staleness count rows.

### 13.4 Quality report

`hsmmkit.data.quality` checks duplicated timestamps, gaps larger than 1.5 times the median spacing, outliers
(more than 8 median absolute deviations from the median) and covariate staleness. Applications add their own checks.

---

## 14. Forecasting in depth

### 14.1 The Monte-Carlo forecast

The forecast starts from the filtered regime probabilities at the origin:

1. Run the forward pass on the data; this gives the log-probabilities of the regimes at the last step.
2. Draw `n_sim` starting regimes from those probabilities (for the explicit engine: draw the remaining sojourn of the
   origin segment, conditioned on the time already spent in it).
3. Propagate each path forward for `h` steps: apply the transition matrix of each step (using the covariate values of
   that step), draw the regime, then draw the observation from its emission.
4. Summarize: regime probabilities at each step, quantiles and moments of the cumulative value, and the paths
   themselves.

The result is bitwise reproducible for the same fit, data, horizon, `n_sim` and seed.

### 14.2 Covariate forecasters

When the model conditions on covariates, their future values are needed for `h > 1`. Choose the forecaster with
`forecast.covariate_forecaster.type`:

| `type` | Behaviour | Options |
|---|---|---|
| `freeze` | every future step repeats the last known value | — |
| `scenario` | a user-supplied path for named columns; unmentioned columns freeze | `path` (CSV, in prepared units; a `time`/`date` column is ignored) |
| `bootstrap` | a stationary block bootstrap of historical first differences, cumulated from the last value | `mean_block_length` |
| `ar` | a VAR(1) by least squares on the training window, Gaussian innovations | `diagonal: true` fits each column independently |

Every forecaster works on the union of the covariates the model uses. Without covariates the forecaster is `none`.
With covariates and `h > 1`, a forecaster is required; the last observed covariate row stands in for the first step.

### 14.3 Limits and scale

* `n_sim · h · M > 2·10⁸` raises `NumericalError`. Reduce `forecast.n_sim` or the horizon.
* The explicit engine uses the unchunked forward pass in forecasts, so very long samples (`T · N · D_max > 5·10⁷`) are
  not supported for forecasting.
* A `calendar` forecast uses a weekday calendar: Saturdays and Sundays are skipped, exchange holidays are not.

### 14.4 Reading a forecast

* `regime_probs[k, i]`: the probability that the regime is `i` at step `k`. A quick view of how persistent the current
  regime is.
* `cum_quantiles[k, q, m]`: the `q`-quantile of the **cumulative** value from the origin up to step `k`. For returns,
  this is the distribution of the total return; for a level, the distribution of the value at step `k` relative to the
  origin.
* The fan chart `plot.forecast.fan` draws these quantiles, optionally over the history.

---

## 15. Evaluation, model selection and validation

### 15.1 Backtesting

`evaluation.backtest` describes a walk-forward scheme: an origin moves through the data; at each origin the model is
refitted on the data before it and forecasts are scored over the horizons.

* `scheme: expanding` keeps all data up to the origin; `rolling` keeps a fixed window (`rolling_window_steps`).
* `initial_train_steps` (or `initial_train` in clock units; exactly one), `refit_every_steps`, `horizons`, `embargo_steps` (a gap
  between training and test data).
* A schedule without a single fold is a `ConfigError`: the sample is too short for the training window and the
  longest horizon.

### 15.2 Metrics

The 21 registered metrics, by purpose:

| Purpose | Metrics |
|---|---|
| In-sample information criteria | `aic`, `bic`, `icl` |
| Regime structure | `regime_occupancy`, `regime_persistence` |
| Predictive quality | `log_score`, `log_score_mixture`, `crps`, `pit_coverage`, `rmse`, `mae` |
| Segmentation against labels | `boundary_precision`, `boundary_recall`, `boundary_f1`, `hausdorff`, `covering`, `hamming_matched`, `confusion_matched`, `balanced_accuracy` |
| Clustering against labels | `ari`, `nmi` |

Segmentation metrics need reference labels, taken from `evaluation.labels` (a path to a ground-truth label source) or from the
data labels. `boundary_tolerance` (default 5 steps) sets how close a detected boundary must be to a reference boundary.
`crps` and the log-scores are computed from the predictive distribution at each origin.

### 15.3 Standard errors and tests: the parametric bootstrap

The Hessian standard errors and the χ² likelihood-ratio test are unreliable for these models, because regime visits
are few and parameters often sit near a boundary. The parametric bootstrap replaces them by simulation:

```python
from hsmmkit.selection import bootstrap_se, bootstrap_lrt

res = bootstrap_se(fit, data, R=200, seed=0)
res.table          # parameter, index, estimate, se, lower, upper, hessian_se, ratio
res.n_failed       # refits that failed or did not converge

lrt = bootstrap_lrt(fit_n2, fit_n3, data, R=99, seed=0)
lrt.statistic, lrt.p_value     # p = (1 + #{D_r >= D}) / (R + 1)
```

`bootstrap_se` simulates `R` datasets with the same lengths, steps and covariate paths from the fitted parameters, and
refits each. The standard error is the sample standard deviation of the refitted parameters; the interval is the 2.5th
to 97.5th percentile range. Refits that land in a permuted labelling are relabelled towards the fit. The bootstrap is
deterministic per seed and identical with any number of workers. Supported for `map`, `em` and `gem` fits without
autoregressive emissions.

`bootstrap_lrt` tests nested models (for example two versus three regimes). The null is refitted from its optimum; the
alternative from its optimum and from the configured start methods, which protects against a poor local optimum in
the larger model. Use it instead of the χ² approximation whenever the models differ in regime count, or a tested
parameter lies on the boundary.

### 15.4 Model selection grid

`hsmmkit compare CONFIG --grid` fits the configured model on every cell of `evaluation.grid`:

```yaml
evaluation:
  cv: {splitter: sequence_kfold, folds: 5, seed: 7}
  grid:
    n_states: [2, 3, 4]
    duration: [geometric, negbin]
    r_same_for_all: [2, 3]
    estimator: [map, em]
    parallel: {backend: process, workers: 4}
```

* Cells are the Cartesian product of the axes. A cell that cannot be built or fitted (for example gamma durations on the
  expanded engine) is skipped with the reason in `skipped_reason`; the others run.
* Changing `n_states` resizes the per-regime lists of the base configuration by interpolation.
* **Recommendation.** The lowest BIC; ties within `10⁻⁹` go to the highest cross-validated log score. The `recommended`
  column marks the cell.
* `min_occupancy` (the smallest mean smoothed regime probability) close to zero flags an unused regime.
* Each cell has its own seed, so a cell's result does not depend on the order or the worker it ran on.

### 15.5 Cross-validation

`evaluation.cv` with `splitter: sequence_kfold` (needs a sequence column; whole sequences are assigned to folds,
deterministically per seed, and with `data.sequences.group_by` whole groups stay together) or `walk_forward`
(one sequence, the same calendar scheme as the backtest). The preparation is fitted on the training part of each fold,
so nothing of the test data reaches the fit. Scores per test sequence: `log_score` (the out-of-sample log-likelihood
per observed step), `crps` (the one-step predictive CRPS, `NaN` for the explicit engine), and the posterior metrics
on the decoded test data.

### 15.6 Adequacy: pseudo-residuals and posterior predictive checks

```python
from hsmmkit.selection import pseudo_residuals, ppc

res = pseudo_residuals(fit, data)     # res.table, res.qq
chk = ppc(fit, data, R=200, seed=0, statistics=("acf_abs", "sojourn_mean", "kurtosis"))
```

* **Pseudo-residuals.** For each series, the one-step predictive distribution gives a residual that should be standard
  normal if the model is right. For discrete families the mid-distribution residual is used. Judge them by the QQ data,
  the Shapiro–Wilk `W` and the Ljung–Box tests on `r` (serial dependence left in the mean) and `r²` (left in the variance).
* **Posterior predictive checks.** `R` datasets are simulated from the fitted model; for each statistic, the observed
  value is compared with its distribution across replicates, giving a two-sided `p`. The default statistics are the
  autocorrelation of `|y|` (clustering of large values), the mean decoded sojourn per regime, and the excess kurtosis.
  Statistics are a registry kind; applications add their own.

### 15.7 Validation and `selftest`

The estimators are validated by **parameter recovery**: simulate from known parameters, fit, and compare with tolerances.
The recovery scenarios R1 to R11 are in `hsmmkit.estimation.recovery` and `recovery_ext`, with deterministic generators.

| Scenario | Data | Model | Estimator | Checked |
|---|---|---|---|---|
| R1 | `dt`-scaled Gaussian | Part I recovery model | MAP | σ within 10 % relative; means within 2 standard errors; mean sojourn within 25 % |
| R7 | 3-dimensional, 50 sequences | full-covariance Gaussian, negative binomial `r = 2` | MAP, EM | covariance entries within 15 % (large entries), means, mean sojourn |
| R8 | daily counts | Poisson, gamma durations | GEM | rates, mean sojourn |
| R9 | one series | MS-AR(2), mean-adjusted | MAP | AR coefficients within 2 standard errors |
| R10 | 60 sessions, 30 % labelled | left-to-right, absorbing last regime, per-regime durations | GEM with labels | means, σ, mean sojourn |
| R11 | one series | Gaussian, 4 configured regimes for 3 true ones | VB | exactly one regime pruned |

Each category must pass in at least 4 of 5 seeds. The full suites are marked `slow` and run on a schedule in CI; the
default `selftest` is a smoke test with reduced sizes.

`hsmmkit selftest` decides on two things only: every fitted value is finite, and two fits with the same seed give a
bitwise-identical parameter vector. A finite fit whose estimates miss a tolerance still passes (its rows say `no`); the
tolerances are enforced by the recovery suites.

---

## 16. Online filtering and streaming

### 16.1 The filter

`ExpandedOnlineFilter(fit)` updates the filtered regime probabilities one observation at a time, with the same
arithmetic as the offline forward pass.

```python
from hsmmkit.online import ExpandedOnlineFilter, load_state, save_state

filt = ExpandedOnlineFilter(fit)            # fit: an expanded-engine FitResult
state = filt.start(history)                 # warm start from prepared history
for y, dt, z in stream:                     # y: (M,), NaN = not observed; z: lagged covariate rows
    state, filtered = filt.update(state, y, dt, z)     # filtered: (N,)
save_state(state, "run/state")
state = load_state("run/state", fit)        # PersistenceError if the state belongs to another fit
```

* **Equality with offline results.** The streaming step is the same code as the offline forward pass, so the filtered
  probabilities and the running log-likelihood `log_norm` equal the offline results bitwise on the same backend for the
  tested families (a vectorized transcendental can differ in the last bits for some families).
* **Covariates.** `z` maps `"transition"`, `"duration"` and `"emission"` to the rows already lagged and standardized.
  `OnlineCovariatePreparer` applies the stored transforms, lags and standardization to raw values.
* **Time.** `update_from_time(state, time, y, z)` computes `Δ_t` from the last time of the state.
* **State.** `OnlineState` holds the log-probabilities, `log_norm`, the step counter, the last time, alert flags, and a
  fingerprint of the model (a state cannot be resumed by a different fit).
* **Forecasting.** `filt.forecast(state, horizon, n_sim, data, ...)` samples from the current filtered distribution.
  With the same seed it equals the offline forecast bitwise.

Limits: the explicit engine is not supported online (`ConfigError`); the filter compiles its step once per instance
(about 0.13 ms per step at 12 states on a cloud CPU).

### 16.2 Alerts

`online.alerts` rules are evaluated after each step, in Python:

```yaml
online:
  alerts:
    - name: turbulent_on
      regime: 1
      p_on: 0.8          # fires when P(regime 1) >= 0.8
      p_off: 0.4         # clears when it drops below 0.4: no flapping around p_on
      use: filtered
    - name: about_to_end
      regime: 1
      remaining_duration_below: 5    # expected remaining steps in the current sojourn
      p_min: 0.5
```

Each step can produce `AlertEvent` objects (`time`, `t`, `rule`, `kind` `on` or `off`, `regime`, `value`, `threshold`),
which are JSON-serializable. `use: smoothed` takes the fixed-lag marginal and needs `online.lag > 0`.

### 16.3 Fixed-lag smoothing

`online.lag = L` (or `lag=` in Python) keeps a fixed-size buffer of the last `L + 1` steps. Each update then also
returns the smoothed regime probabilities of step `t − L`, given the data up to `t`. The result equals the offline
smoother on the same prefix to `10⁻¹²`. Memory is `O(L · (S + K))`.

### 16.4 Online parameter updates

```yaml
online:
  em:
    enabled: true
    kappa: 0.6          # step size t^(-kappa); 0.5 < kappa <= 1
    burn_in: null       # observations before updates start (default max(500, 25 × free parameters))
    update_every: 1
    components: [emission, duration, transition]
```

The filter re-estimates the parameters while it streams (Cappé and Moulines' recursion). `kappa` sets how fast it forgets:
a smaller value follows drift sooner but is noisier; `kappa = 1` never forgets and suits stationary streams. Only
closed-form updates are applied (Gaussian, Poisson, Bernoulli, categorical, MS-AR emissions; geometric and fixed-`r`
negative binomial durations; jump probabilities). Other components keep their fitted values, with a warning naming
any dropped component. `OnlineSession.snapshot_fit()` returns the current parameters as a `FitResult`.

### 16.5 The streaming session

```python
session = project.online(fit)                       # OnlineSession
for row in rows:                                    # dict-like rows with the observation columns
    out = session.push(row)                         # {"t", "time", "filtered", "smoothed_lag", "events"}
frame_out = session.push_many(df)                   # DataFrame: t, time, filtered_<i>, n_events
session.save("run/state"); session.load("run/state")
session.forecast(horizon)
```

The `hsmmkit stream` command uses the same session, so its output and the Python output are identical. Covariates are
dated by row: leading rows without a covariate value are skipped, as the offline preparer skips them.

---

## 17. Interoperability

### 17.1 scikit-learn

```python
from hsmmkit.interop.sklearn import HSMM

model = HSMM(n_states=3, emission="gaussian", duration="negbin", r=3, random_state=0,
             **{"estimation.restarts": 4})
model.fit(X, lengths=[300, 450, 250])      # X: (sum T_b, M); lengths keyword-only
model.predict(X, [300, 450, 250])          # Viterbi regimes
model.predict_proba(X, filtered=True)      # smoothed by default
model.score(X)                             # total log-likelihood (GridSearchCV default scorer)
```

The estimator follows scikit-learn conventions (`clone`, `GridSearchCV`, `Pipeline`). Differences from `hmmlearn`,
which matter when migrating: `lengths` is keyword-only in `fit` and `score`; the data are not standardized for you; and
cross-validation of sequences needs contiguous folds. Fitted attributes: `result_`, `config_`, `spec_`, `means_`,
`transmat_`.

### 17.2 pandas and xarray

Every result has `to_pandas()` (no extra) and `to_xarray()` (extra `xarray`):

| Object | `to_pandas()` | `to_xarray()` |
|---|---|---|
| `PosteriorResult` | long table `time, sequence, state, filtered, smoothed, viterbi` | `filtered`, `smoothed` `(sequence, time, state)`, `viterbi` `(sequence, time)` |
| `ForecastResult` | `horizon, time, series, quantile, value` | `samples`, `regime_probs`, `cum_quantiles` |
| `FitResult` | `name, index, value, se` | one variable per parameter |
| `BacktestResult`, `CVResult` | the stored tables | `metrics (fold, horizon, metric)` |

`from_xarray` reconstructs posteriors and forecasts bitwise. The augmented posterior is not stored in these objects.

### 17.3 `hmmlearn` import

```python
from hsmmkit.interop.hmmlearn import from_hmmlearn, spec_of

cfg, theta = from_hmmlearn(fitted_gaussian_hmm)      # GaussianHMM or CategoricalHMM
spec = spec_of(cfg, n_series)                        # then decode or score with hsmmkit
```

A fitted `hmmlearn` model becomes an hsmmkit model with geometric durations; the log-likelihood matches to `10⁻⁸`
relative. The conversion is one way; hsmmkit does not export to `hmmlearn`.

### 17.4 Plotting

`hsmmkit.plot` (extra `plot`) has side-effect-free helpers. Every helper has the form `fn(result, …, ax=None)` and
returns the axes; a figure is created only when `ax` is `None`.

| Helper | Draws |
|---|---|
| `regimes.observations(post, data, series=0)` | observations shaded by the Viterbi regime |
| `regimes.probabilities(post, kind="smoothed")` | stacked regime probabilities |
| `regimes.segments(post)` | segments as bars; boundary-probability band when path samples exist |
| `durations.pmf(fit)`, `durations.hazard(fit)` | sojourn pmf and hazard |
| `forecast.fan(fc, series=0, history=…)` | fan chart of the cumulative quantiles |
| `diagnostics.pit`, `diagnostics.qq`, `diagnostics.restarts`, `diagnostics.trace`, `diagnostics.panel` | diagnostic plots; `panel` returns a 2×2 figure |

The palette is colour-blind safe. Importing `hsmmkit` never imports matplotlib.

---

## 18. Extending hsmmkit

### 18.1 The rule

Applications **register components** and **subclass configuration sections and `Project`**. They never patch core
objects or change what a core key means. The neutral-name and dependency rules of the core are enforced by tests.

### 18.2 Plug-in packages

A package contributes components through entry points, with no change to hsmmkit itself:

```toml
# pyproject.toml of the plug-in
[project.entry-points."hsmmkit.emission"]
vonmises = "hsmmkit_vonmises.family:VonMisesFamily"
```

The group is `hsmmkit.<kind>`, where kind is one of `emission`, `duration`, `metric`, `source`, `clock`, `transform`,
`init`, `preset`, `splitter`, `estimator` or `ppc_statistic`. The entry-point name is the name used in the configuration.

* Discovery happens on first use, never at import.
* A name offered twice is a `ConfigError` naming both providers.
* A plug-in whose import fails shows in `hsmmkit plugins list` and raises a `ConfigError` only when a configuration uses it.

Start from the scaffold:

```bash
hsmmkit new-family ring --kind emission --dir .
cd hsmmkit-ring && pip install -e . && pytest
```

The generated placeholder family and its contract tests pass as generated; replace the placeholder following the
`TODO` comments.

### 18.3 Contract suites

`hsmmkit.testing` (public, stable from 0.3.0) holds the suites a component must pass:

| Suite | Checks |
|---|---|
| `family_contract` (`FamilyCase`) | density against a reference, sampling moments, step scaling, support validation, covariate links, parameter round trip, optional hooks |
| `duration_contract` (`DurationCase`) | pmf mass, mean against `mean_sojourn`, hazard rebuilds the pmf, survival, phase chain against `log_pmf` |
| `metric_contract` (`MetricCase`) | declared name, needs and aggregation; determinism; NaN inputs |
| `source_contract`, `clock_contract` | source and clock behaviour |

Each check is a plain function in `CHECKS` that raises `AssertionError` with a readable message, so a failing
component can be inspected without pytest.

### 18.4 Applications

An application builds its own command-line tool and project class:

```python
from hsmmkit.cli.app import build_app, register_exit_code

app = build_app(name="mytool", config_cls=MyConfig, project_cls=MyProject, extra_commands=[add_my_command])
register_exit_code(MyProviderError, 5)     # the most specific registered class wins
```

`MyProject` subclasses `Project` and overrides the hooks it needs: `config_cls`, `_load_raw` (the data source),
`_hooks` (origin hooks for backtests), `_report_sections`, `_extensions` (bundle payloads) and `needs_network`.
The `regimekit` package (market-regime detection) is such an application: it adds a market-data provider, a trading
clock, and position-based evaluation.

---

## 19. Reproducibility, devices and limits

### 19.1 Determinism

* Every random quantity derives from the configured seed: `key_for(seed, *ids)` for JAX keys and `derive_seed(seed, *ids)`
  for integer seeds. Restarts, bootstrap replicates, grid cells, cross-validation folds and forecast paths each have their own ids.
* The same configuration, data snapshot, seed and backend give **bitwise** identical results. A bundle reloaded on the same
  backend reproduces the log-likelihood exactly.
* Results can differ across backends (CPU versus GPU, or different JAX versions) in the last bits. The manifest records them.

### 19.2 Devices

`estimation.device` (or `--device`) selects `cpu`, `gpu` or `auto`. `auto` uses a GPU when JAX finds one and the CPU
otherwise. `gpu` without a GPU backend fails with `NumericalError` (exit 4). CUDA wheels exist for Linux only; on
Windows use WSL2. Nothing requires a GPU.

### 19.3 Compilation

The likelihood and decoding functions are compiled. Each distinct array shape compiles once: multi-sequence data are
padded to length buckets (`data.sequences.bucket_edges`) so that the number of compiled programs stays small. The first
call of a fit is slower because of compilation.

### 19.4 Memory

| Engine or operation | Memory |
|---|---|
| expanded forward-backward, MAP, EM, VB | `O(T · S)`; never `(T, S, S)` |
| explicit engine | `O(T · N)` for the segment recursion; a `(T, N, d_max)` table is used when `T · N · d_max ≤ 5·10⁷`, otherwise the computation is chunked (`estimation.chunk_size`) |
| forecast | `n_sim · h · M ≤ 2·10⁸` |
| NUTS | `O(T · S)` per chain plus the draws |

### 19.5 Limits

* Engines: the explicit engine is not supported for online filtering or for the simulation command.
* Autoregressive (MS-AR) emissions are not supported by the parametric bootstrap.
* Forecasting with the explicit engine uses the unchunked forward pass, so very long samples are not supported.
* Irregular steps with the explicit engine are approximated by the nominal step, with a warning.
* Online EM supports only closed-form components.

---

## 20. Troubleshooting

| Message (abridged) | Cause | Fix |
|---|---|---|
| `no prepared dataset at … and --offline forbids fetching one` | the data cache is empty and the run is offline | run once without `--offline` |
| `model.duration.r[2]: …` | a configuration path is wrong or inconsistent | check the key named |
| `unknown ... ; registered: …` | a family, metric, init or source name is not registered | use one of the listed names (Appendix A), or install the plug-in |
| `not available before <ticket>` | a feature is gated (none remain in 0.5.0) | — |
| `NumericalError: x64 disabled` | JAX was initialized in 32-bit mode before hsmmkit | import `hsmmkit` first |
| `--device gpu` fails | no CUDA backend | use `--device cpu` or `auto`, or install the `gpu` extra on Linux |
| `n_sim * horizon * M > 2e8` | forecast too large | reduce `forecast.n_sim` or the horizon |
| `restart_dispersion` warning | the likelihood is multimodal | raise `estimation.restarts`; compare the restart table |
| `regime_occupancy` warning | a regime holds under 2 % of the steps | fewer regimes, or fewer fixed parameters |
| `ConstraintError` at a step | the labels or boundaries cannot be satisfied (for example two must-switch steps closer than the minimum sojourn) | relax the boundaries or check the labels |
| backtest: no fold | the sample is shorter than the training window plus the longest horizon | shorten `initial_train_steps`, `refit_every_steps` or `horizons` |
| `compare` exits 3 with different snapshots | the runs used different data | use the same data or pass `--allow-mixed` |
| `PersistenceError` on load | malformed or newer bundle, or an extension package is missing | check the bundle version and install the extension |

**Sojourn estimates look unstable.** Mean sojourn and jump probabilities need many regime visits: a few hundred visits
for a 25 % relative error. `selftest` is a smoke test, not a precision check.

**Getting more detail.** `--log-level DEBUG` prints the traceback for unexpected errors. Every command logs
structured events on standard output (§6, global options).

---

# Appendices

## Appendix A: Registered components

These are the names registered in the core (`hsmmkit plugins list`, and the registries at run time). Use them in
configurations; an unknown name fails validation and lists the registered names.

| Kind | Names |
|---|---|
| Emission families | `bernoulli`, `categorical`, `gaussian`, `mixture`, `msar`, `poisson`, `product`, `student_t` |
| Duration families | `gamma`, `geometric`, `lognormal`, `negbin`, `nonparametric`, `poisson`, `weibull` |
| Estimators | `map`, `em`, `gem`, `vb`, `mcmc` |
| Start methods (`estimation.init`) | `random`, `rolling_kmeans`, `labels`, `lattice_jitter` |
| Data sources (`data.source.kind`) | `csv`, `parquet`, `numpy`, `pandas`, `xarray` |
| Clocks (`data.clock`) | `steps`, `calendar` |
| Observation transforms | `identity`, `diff` |
| Covariate transforms | `log`, `diff`, `pct`, `zscore` |
| Covariate forecasters | `freeze`, `scenario`, `bootstrap`, `ar` |
| Splitters (`evaluation.cv.splitter`) | `sequence_kfold`, `walk_forward` |
| Metrics (`evaluation.metrics`) | `aic`, `bic`, `icl`, `regime_occupancy`, `regime_persistence`, `log_score`, `log_score_mixture`, `crps`, `pit_coverage`, `rmse`, `mae`, `boundary_precision`, `boundary_recall`, `boundary_f1`, `hausdorff`, `covering`, `hamming_matched`, `confusion_matched`, `balanced_accuracy`, `ari`, `nmi` |
| Posterior-predictive statistics | `acf_abs`, `kurtosis`, `sojourn_mean` |
| Presets | `core/segmentation_gaussian_ltr`, `core/two_regime_gaussian`, `core/counts_poisson_hazard`, `core/msar2_hamilton` |

Family capabilities (from the generated families table): the emission families `gaussian`, `poisson`, `bernoulli`,
`categorical`, `msar`, `mixture` and `product` have closed-form M-steps and conjugate priors; `student_t` is estimated by
MAP or numerical M-steps. Phase durations (`geometric`, `negbin`) run on both engines; explicit durations need the
explicit engine.

---

## Appendix B: Documentation gaps

While writing this manual the code and the documentation were compared. The code is the reference below; the pages
listed should be corrected.

| Where | What it says | What the code does |
|---|---|---|
| `docs/guide/project.md` (example) | `p.fetch()`, and `Project.fetch_inputs()` | the methods are `load_data()` and `load_inputs()` |
| `docs/guide/cli.md` and `docs/generated/cli.md` | the generated reference omits `stream` | `hsmmkit stream` exists and is documented in `cli.md` |
| `docs/guide/cli.md` / `validate-config` docstring | `config.resolved.yaml` written "alongside" the configuration | written into the output directory |
| `docs/guide/forecasting.md` | `Δ` is `1/252` for a `trading` clock; `future_grid(…, bars_per_day)` | the core ships only `steps` and `calendar`; the trading clock belongs to an application |
| `docs/guide/contracts.md` | the `trading` clock and its `Δ_t` formula | as above |
| `docs/guide/outputs.md` | `strategy.parquet`, `evaluation.strategy`, the `sharpe`, `hit_rate` and `max_drawdown` metrics | not in the core configuration or metric registry; they belong to applications |
| `docs/guide/outputs.md` | `output.write` "is not consulted" for backtests | consistent with the code: the backtest always writes its files |
| `docs/guide/core/online.md`, `docs/guide/cli.md` | `stream` writes JSON lines | log lines share standard output with the JSON; pass `--log-level WARNING` for clean output |

These are documentation issues only; no code was changed to prepare this manual.

---

## Appendix C: Verification log

Commands and checks run against commit `c4306f7`, in a scratch copy of the repository with its environment synced
from the lock file (no change to the repository). All ran to completion.

| Check | Result |
|---|---|
| `hsmmkit --help`, `presets list` | options and commands as in §6; four presets |
| `presets write core/two_regime_gaussian`, `validate-config` | valid; summary as shown in §4.1 |
| `fit` | converged, log-likelihood 4616.32, 155 iterations, bundle and report written |
| `decode` | `posterior.parquet` (1500 rows, six columns), `segments.json`, `criteria.json` |
| `decode --samples 5` | `path_samples.parquet` written |
| `forecast --samples` | 70-row `forecast.parquet`, 10 000-row `forecast_samples.parquet` |
| `simulate --params model` | `simulation.parquet`, `simulation_segments.json` |
| `stream --every 100` on 400 rows | JSON lines at rows 100, 200, 300, 400 |
| `stream` with `--log-level WARNING` | standard output holds only the JSON records |
| `simulate --params model` shapes | `times (T,)`, `regimes` and `phases (P, T)`, `values (P, T, M)` |
| `bootstrap --R 4` | six-row `bootstrap.parquet` with the listed columns |
| `plugins list --kind emission` | eight core families |
| `config-schema` | schema written with the top-level sections |
| `selftest` | passed in about 90 seconds (finite fits, identical fits) |
| Python `Project` workflow (§4.2) | load, fit, decode, forecast, save, reload: values as stated |
| Segmentation quickstart (§4.3) | 50 sequences; GEM converged; 50 posteriors |
| Registry queries (Appendix A) | names as listed |
| `backtest` on the two-regime example | 17 folds converged; `backtest_metrics.parquet` (68 rows), `backtest_folds.parquet` (17 rows), `backtest_summary.parquet`, `backtest.json` and `report.md` with the keys listed in §9.5 |

Not run in this check: `cv`, `compare` (all modes), `selftest --full`, the recovery suites, the plotting helpers, and the scikit-learn estimator.

---

## Appendix D: Glossary

**Bundle**: a saved model directory `<name>.hsmm/`. **Clock**: the rule that turns observation times into step sizes.
**Covariate**: an external series that can drive transitions, durations or emissions, lagged so that it is known in
advance. **Engine**: the inference algorithm (expanded or explicit). **Estimator**: the method that fits parameters.
**Emission**: the law of an observation given its regime. **Explicit engine**: segment-level recursion for arbitrary
duration pmfs. **Expanded engine**: regimes unrolled into phases; geometric and negative-binomial sojourns are phase
chains. **FFBS**: forward filtering backward sampling, an exact sampler of regime paths. **Filtered probability**:
the regime probabilities given data up to the current step. **Fixed-lag smoothing**: regime probabilities for a past
step, given data up to the present by a fixed delay. **Pseudo-residual**: a standardized one-step prediction error
used to check the model. **Regime**: one of the hidden states. **Segment**: a maximal run of one regime. **Smoothed
probability**: regime probabilities given all data. **Sojourn**: the time spent in one regime before jumping.
**Support**: the kind of observation a family models (real, count, binary, categorical). **Topology**: the set of
allowed jumps. **Viterbi path**: the single most likely regime sequence.
