# Command line reference (generated)

Generated from the Typer application by `scripts/gen_cli_reference.py`; do not edit. Run
`uv run python scripts/gen_cli_reference.py` to refresh it (CI checks that it is current).
Global options go before the command: `hsmmkit [OPTIONS] COMMAND [ARGS]`.
Exit codes: 0 ok, 1 unexpected, 2 configuration, 3 data or constraint, 4 numerical.

## Global options

| Name | Kind | Default | Help |
|---|---|---|---|
| `--out` | option | `None` | Output directory (overrides project.output_dir). |
| `--offline` | option | `False` | Do not access the network (ignored by sources that have none). |
| `--device` | option | `None` | cpu\|gpu\|auto (overrides estimation.device) |
| `--seed` | option | `None` | Overrides project.seed. |
| `--log-level` | option | `None` | Overrides project.log_level. |
| `--install-completion` | option | `None` | Install completion for the current shell. |
| `--show-completion` | option | `None` | Show completion for the current shell, to copy it or customize the installation. |

## Commands

### `hsmmkit backtest`

Walk-forward backtest: metrics, folds, the hooks' frames and `report.md` in the output dir.

| Name | Kind | Default | Help |
|---|---|---|---|
| `CONFIG_PATH` | argument | required |  |

### `hsmmkit bootstrap`

Parametric-bootstrap standard errors: `bootstrap.parquet` and a `## Bootstrap` report section.

| Name | Kind | Default | Help |
|---|---|---|---|
| `CONFIG_PATH` | argument | required |  |
| `--model` | option | required | Model bundle directory. |
| `--R` | option | `200` | Bootstrap replicates. |
| `--refit-from` | option | `mle` | mle (warm start) or init (init methods). |
| `--workers` | option | `1` | Processes for the replicates. |

### `hsmmkit compare`

Backtest several configs and tabulate them (`compare.parquet`, `compare.md` in the output dir).

| Name | Kind | Default | Help |
|---|---|---|---|
| `CONFIGS` | argument | required | Two or more configuration files (one file with --estimators). |
| `--estimators` | option | `` | Comma-separated estimators (map,em,gem,vb,mcmc): fit ONE config with each. |
| `--grid` | option | `False` | Grid model selection over `evaluation.grid` for ONE config. |
| `--allow-mixed` | option | `False` | Compare runs on different data snapshots. |
| `--metric` | option | `[]` | Only these metrics (repeatable). |
| `--reuse` | option | `False` | Use a config's stored backtest instead of re-running. |

### `hsmmkit config-schema`

Write the JSON-Schema of the configuration (or of `--config-class`) to `out_path`.

| Name | Kind | Default | Help |
|---|---|---|---|
| `OUT_PATH` | argument | required |  |
| `--config-class` | option | `None` | dotted path of a ProjectConfig subclass |

### `hsmmkit cv`

Cross-validation (`evaluation.cv`): `cv_scores`, `cv_summary` and a `report.md` section.

| Name | Kind | Default | Help |
|---|---|---|---|
| `CONFIG_PATH` | argument | required |  |

### `hsmmkit decode`

Decode a fitted model against `config_path`'s data: filtered/smoothed/Viterbi/segments/IC.

| Name | Kind | Default | Help |
|---|---|---|---|
| `CONFIG_PATH` | argument | required |  |
| `--model` | option | required | Model bundle directory. |
| `--augmented` | option | `False` | Also write augmented.parquet. |
| `--samples` | option | `0` | Posterior path samples (FFBS): path_samples.parquet, boundary_prob. |

### `hsmmkit fit`

Load the data, fit, and write the model bundle, `fit_report.json` and `config.resolved.yaml`.

| Name | Kind | Default | Help |
|---|---|---|---|
| `CONFIG_PATH` | argument | required |  |

### `hsmmkit forecast`

Monte-Carlo forecast from the end of `config_path`'s data: regime probabilities, quantiles.

| Name | Kind | Default | Help |
|---|---|---|---|
| `CONFIG_PATH` | argument | required |  |
| `--model` | option | required | Model bundle directory. |
| `--horizon` | option | `None` | Steps ahead (default forecast.horizon). |
| `--n-sim` | option | `None` | Simulated paths (default forecast.n_sim). |
| `--scenario` | option | `None` | Scenario CSV of future covariates. |
| `--samples` | option | `False` | Also write forecast_samples.parquet. |

### `hsmmkit new-family`

Generate an installable plug-in package `hsmmkit-NAME` whose contract tests pass out of the box.

| Name | Kind | Default | Help |
|---|---|---|---|
| `NAME` | argument | required |  |
| `--kind` | option | `emission` | emission or duration. |
| `--dir` | option | `.` | Parent directory of the new package. |

### `hsmmkit plugins`

Components contributed by installed plug-in packages.

#### `hsmmkit plugins list`

List components: kind, name, distribution, version, status (plug-in modules are imported).

| Name | Kind | Default | Help |
|---|---|---|---|
| `--kind` | option | `None` | Only this registry kind (e.g. emission). |

### `hsmmkit presets`

Preset configurations with synthetic data.

#### `hsmmkit presets list`

List the registered presets.

#### `hsmmkit presets show`

Print the YAML of preset NAME.

| Name | Kind | Default | Help |
|---|---|---|---|
| `NAME` | argument | required |  |

#### `hsmmkit presets write`

Write preset NAME (YAML and, if it has one, its synthetic data files) into DIRECTORY.

| Name | Kind | Default | Help |
|---|---|---|---|
| `NAME` | argument | required |  |
| `DIRECTORY` | argument | required |  |
| `--seed` | option | `0` |  |

### `hsmmkit selftest`

Fit simulated data twice on this backend; exit 4 unless the fits are finite and reproducible.

| Name | Kind | Default | Help |
|---|---|---|---|
| `--full`, `--quick` | option | `False` | --quick (default): R1 and R7; --full: R1-R11, all at the quick size. |
| `--scenario` | option | `[]` | R1 ... R11 (repeatable); overrides --quick. |
| `--seeds` | option | `1` | Consecutive seeds per scenario. |

### `hsmmkit simulate`

Simulate regime/observation paths from the configured (or a fitted) model.

| Name | Kind | Default | Help |
|---|---|---|---|
| `CONFIG_PATH` | argument | required |  |
| `--params` | option | `config` | 'config' (init values) or 'model'. |
| `--model` | option | `None` | Model directory for --params model. |
| `--steps` | option | `None` | Steps per path (default: dataset length). |
| `--n-paths` | option | `1` | Number of simulated paths. |

### `hsmmkit stream`

Stream rows through the online filter: JSONL of filtered / smoothed probabilities and events.

| Name | Kind | Default | Help |
|---|---|---|---|
| `CONFIG_PATH` | argument | required |  |
| `--model` | option | required | Model bundle directory. |
| `--input` | option | `-` | CSV file, or - for stdin. |
| `--follow` | option | `False` | Tail a growing file (poll 0.5 s). |
| `--state` | option | `None` | State directory: resume if it exists, save on exit. |
| `--emit` | option | `filtered,smoothed,events` | Fields to emit. |
| `--every` | option | `1` | Emit every k-th row (events always). |
| `--strict` | option | `False` | A malformed row is an error (exit 3). |

### `hsmmkit validate-config`

Validate `config_path`, print a summary, and write the resolved config alongside it.

| Name | Kind | Default | Help |
|---|---|---|---|
| `CONFIG_PATH` | argument | required |  |
