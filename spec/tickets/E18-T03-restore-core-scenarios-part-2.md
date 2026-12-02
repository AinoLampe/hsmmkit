# E18-T03 - Restore core scenarios, part 2: forecasting, backtesting, comparison and metrics

| Repo | Size | Requirements | Milestone | Concept refs |
|---|---|---|---|---|
| hsmmkit | M | Part I overview section 4.7 and 4.8 (coverage gates, tests per ticket); CLAUDE.md section 3.9 | post-0.5.0 (follow-up of the extraction; not part of the Part II index of `10-OVERVIEW`) | Part I E-tickets named below; `spec/STATUS.md` Blocked / needs owner (coverage gate) |

## Goal
Bring back the scenario tests of the Monte-Carlo forecaster, the walk-forward backtest, `compare` and the metric registry so that `inference/forecast.py`, `evaluation/{backtest,compare,report,metrics}` are covered again.

## Context (self-contained)
The extraction (E10-T08, CLAUDE.md section 3.9) dropped about 50 test modules of `RegimeDetectionAndForecast` because they needed the finance package (Appendix A configs, providers, strategies). About 25 of them tested core behaviour through finance fixtures; the code under test lives in `hsmmkit` and is now less covered. The first full CI run (2026-12-02) measured 86.9 % total coverage and set the global gate to 85 % until these scenarios are restored (`pyproject.toml`, `spec/STATUS.md` -> Blocked / needs owner).

**Where the originals are.** Every module named below exists in the repository `RegimeDetectionAndForecast` at the extraction baseline commit `42528543b9f0a4b7856e72c809016aee5b12a3e9` (the E10-T07b merge commit), under the given path. Read them there (clone, or `git show 42528543b9f0a4b7856e72c809016aee5b12a3e9:tests/<path>` in an attached copy); do not edit that repository.

**How to port.** Keep the assertions, tolerances and the structure of each test; replace the finance fixture (Appendix A config, price series, `FinanceProject`, providers) with the core fixtures: `tests/helpers/core_config.py` (`core_raw`, `simulate_values`, `observations`), `tests/helpers/em_models.py`, `tests/helpers/engine_fixtures.py` (`make_scenario`, `fit_of`), or a new helper next to them. A scenario that is only meaningful with finance data (providers, strategies, the `trading` clock, GBM alias, cache, `fetch`) is **not** ported. Rename functions with the ticket prefix (`test_e18_t0N_...`), no network, `tmp_path` only, synthetic fixtures (NFR-08). Never loosen a tolerance, add retries or skip a test to get green (CLAUDE.md section 6). If a ported test exposes a defect in `src/`, fix it in the same ticket and say so in STATUS.

**Scenarios to restore (original path under `tests/` at the baseline commit - what it covers):**
- `unit/test_e6_t04a_paths.py` - the path sampler: shapes, determinism, regime frequencies against the filtered posterior (the explicit-engine part is covered by `tests/integration/test_e18_explicit_forecast.py`)
- `unit/test_e6_t04b_forecast.py` - forecast aggregation: quantiles, moments, `ForecastResult` contract, covariate handling
- `integration/test_e6_t04b_determinism.py` - same `(fit, data, horizon, n_sim, seed)` gives the same forecast bitwise; seeds are independent
- `unit/test_e7_t02a_folds.py` - fold scheduler: expanding / rolling windows, embargo, origins
- `integration/test_e7_t02b_backtest.py` - the walk-forward runner end to end: metrics table, folds, warm starts
- `integration/test_e7_t02b_lookahead.py` - no look-ahead: the forecast at an origin is the same whether or not later rows exist
- `unit/test_e7_t02b_config.py and unit/test_e7_t02b_preparer_train_start.py` - backtest configuration validation and the train-window start of the preparer (`test_e7_t02b_padding_and_warm_start.py` is already in the repository)
- `unit/test_e7_t01_metrics.py` - the metric registry and the predictive metrics (`tests/unit/test_e5_t04_predictive_metrics.py` covers PIT; port the rest: log score, CRPS, RMSE/MAE, coverage)
- `unit/test_e7_t04_compare_report.py and integration/test_e7_t04_cli.py` - `compare` across configurations, `compare.parquet` / `compare.md`, `report.md`, the `backtest` and `compare` commands
- `unit/test_e4_t06b_chunking.py` - explicit-engine chunking: chunked and unchunked results agree (loglik, viterbi; posterior collapsed over elapsed)

## Creates
- `tests/unit/test_e18_t03_*.py`, `tests/integration/test_e18_t03_*.py` (names as needed)
- `changelog.d/E18-T03.misc.md`

## Acceptance criteria
1. `inference/forecast.py` and `inference/covariate_forecasters.py` reach >= 90 % line coverage; `inference` stays >= 85 % (it is 90.9 % after E18's explicit-forecast tests).
2. `evaluation/backtest.py` >= 90 %, `evaluation/compare.py` >= 85 %, `evaluation/report.py` >= 85 %; `evaluation` >= 88 % as a package.
3. The look-ahead scenario passes with its original tolerance (bitwise equality of the filtered state at an origin).
4. Each scenario named above is ported (`test_e18_t03_` prefix) or listed in STATUS with the reason it is not.
5. `uv run nox -s lint types tests` is green locally and in CI.

## Tests
Ported scenario tests as listed; one mutation check per area (a deliberately wrong index in the fold scheduler, a one-step look-ahead in the backtest) must make a test fail.

## Out of scope
- Strategies and costs (`regimekit` only).
- The explicit predictive extension (E18-T01).

## Connections
- Depends on: E18-T02 (not strictly; may run in parallel)
- Blocks: E18-T04
- Relates to: E6-T04a/b, E7-T01...T04, E4-T06b
