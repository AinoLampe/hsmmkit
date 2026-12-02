# E18-T02 - Restore core scenarios, part 1: bundles, Project and the command line end to end

| Repo | Size | Requirements | Milestone | Concept refs |
|---|---|---|---|---|
| hsmmkit | M | Part I overview section 4.7 and 4.8 (coverage gates, tests per ticket); CLAUDE.md section 3.9 | post-0.5.0 (follow-up of the extraction; not part of the Part II index of `10-OVERVIEW`) | Part I E-tickets named below; `spec/STATUS.md` Blocked / needs owner (coverage gate) |

## Goal
Bring back the scenario tests of model persistence, the `Project` facade and the CLI with neutral fixtures, so that `persistence/`, `project.py` and `cli/` are covered again.

## Context (self-contained)
The extraction (E10-T08, CLAUDE.md section 3.9) dropped about 50 test modules of `RegimeDetectionAndForecast` because they needed the finance package (Appendix A configs, providers, strategies). About 25 of them tested core behaviour through finance fixtures; the code under test lives in `hsmmkit` and is now less covered. The first full CI run (2026-12-02) measured 86.9 % total coverage and set the global gate to 85 % until these scenarios are restored (`pyproject.toml`, `spec/STATUS.md` -> Blocked / needs owner).

**Where the originals are.** Every module named below exists in the repository `RegimeDetectionAndForecast` at the extraction baseline commit `42528543b9f0a4b7856e72c809016aee5b12a3e9` (the E10-T07b merge commit), under the given path. Read them there (clone, or `git show 42528543b9f0a4b7856e72c809016aee5b12a3e9:tests/<path>` in an attached copy); do not edit that repository.

**How to port.** Keep the assertions, tolerances and the structure of each test; replace the finance fixture (Appendix A config, price series, `FinanceProject`, providers) with the core fixtures: `tests/helpers/core_config.py` (`core_raw`, `simulate_values`, `observations`), `tests/helpers/em_models.py`, `tests/helpers/engine_fixtures.py` (`make_scenario`, `fit_of`), or a new helper next to them. A scenario that is only meaningful with finance data (providers, strategies, the `trading` clock, GBM alias, cache, `fetch`) is **not** ported. Rename functions with the ticket prefix (`test_e18_t0N_...`), no network, `tmp_path` only, synthetic fixtures (NFR-08). Never loosen a tolerance, add retries or skip a test to get green (CLAUDE.md section 6). If a ported test exposes a defect in `src/`, fix it in the same ticket and say so in STATUS.

**Scenarios to restore (original path under `tests/` at the baseline commit - what it covers):**
- `integration/test_e8_t01_bundle.py` - save / load round trip of a fitted model (`.hsmm`), manifest, bitwise `u` and `loglik`, bundle-version handling
- `integration/test_e8_t02_parity.py` - `Project` against the library calls: the facade and the functional API give the same results
- `integration/test_e10_t07a_bundle_v2.py` - bundle format v2: extension data, `ModelStore` suffix option, reading a v1 bundle
- `integration/test_e1_t02b_cli.py` - `validate-config`, resolved-config dump, exit codes for config errors
- `integration/test_e6_t02_decode.py` - `decode` API and CLI: posterior files, `augmented` output, errors
- `integration/test_e6_t05_cli.py` - `forecast` and `simulate` CLI and their writers (`forecast.json`, samples, scenarios)
- `integration/test_e5_t05b_selftest.py` - `selftest` command wiring (the E14-T06 selftest tests already cover R7-R11; port only what they do not)
- `integration/test_e8_t03_e2e.py` - fit -> decode -> forecast -> backtest end to end on one configuration (synthetic, offline)

## Creates
- `tests/integration/test_e18_t02_{bundle,bundle_v2,project_parity,cli_validate,decode,forecast_simulate_cli,selftest_wiring,e2e}.py` (names as needed)
- `docs`: none; `changelog.d/E18-T02.misc.md`

## Acceptance criteria
1. `persistence/results.py` and `persistence/store.py` reach >= 85 % line coverage in the fast suite (CI, Part I per-package rule for the package as a whole: `persistence` >= 85 %).
2. `project.py` reaches >= 80 % and `cli/app.py` >= 90 %; no previously covered module drops.
3. Each scenario named above is either ported (test names start `test_e18_t02_`) or listed in STATUS as finance-only with the reason.
4. The round-trip and determinism checks keep their original tolerances (bitwise `u`, `loglik`; Part I Appendix D).
5. `uv run nox -s lint types tests` is green locally and in CI.

## Tests
Ported scenario tests as listed; each new test fails when the behaviour it guards is broken (check once by mutating the code under test locally).

## Out of scope
- The `fetch` command, provider and cache tests, strategies (`regimekit` only).
- Raising the gate (E18-T04).

## Connections
- Depends on: E17-T04 (merged state of `main`)
- Blocks: E18-T04
- Relates to: E18-T03, E10-T07a/b, E8-T01/T02
