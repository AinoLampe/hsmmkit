# E18-T04 - Restore core scenarios, part 3: data layer, config, model units; ratchet the coverage gate back to 90 %

| Repo | Size | Requirements | Milestone | Concept refs |
|---|---|---|---|---|
| hsmmkit | M | Part I overview section 4.7 and 4.8 (coverage gates, tests per ticket); CLAUDE.md section 3.9 | post-0.5.0 (follow-up of the extraction; not part of the Part II index of `10-OVERVIEW`) | Part I E-tickets named below; `spec/STATUS.md` Blocked / needs owner (coverage gate) |

## Goal
Bring back the remaining neutral scenario tests (preparer, schema and YAML, lattice, explicit durations, multi-series data, quality report), cover the reduced fast versions of the slow-only code, and raise `fail_under` from 85 back to 90.

## Context (self-contained)
The extraction (E10-T08, CLAUDE.md section 3.9) dropped about 50 test modules of `RegimeDetectionAndForecast` because they needed the finance package (Appendix A configs, providers, strategies). About 25 of them tested core behaviour through finance fixtures; the code under test lives in `hsmmkit` and is now less covered. The first full CI run (2026-12-02) measured 86.9 % total coverage and set the global gate to 85 % until these scenarios are restored (`pyproject.toml`, `spec/STATUS.md` -> Blocked / needs owner).

**Where the originals are.** Every module named below exists in the repository `RegimeDetectionAndForecast` at the extraction baseline commit `42528543b9f0a4b7856e72c809016aee5b12a3e9` (the E10-T07b merge commit), under the given path. Read them there (clone, or `git show 42528543b9f0a4b7856e72c809016aee5b12a3e9:tests/<path>` in an attached copy); do not edit that repository.

**How to port.** Keep the assertions, tolerances and the structure of each test; replace the finance fixture (Appendix A config, price series, `FinanceProject`, providers) with the core fixtures: `tests/helpers/core_config.py` (`core_raw`, `simulate_values`, `observations`), `tests/helpers/em_models.py`, `tests/helpers/engine_fixtures.py` (`make_scenario`, `fit_of`), or a new helper next to them. A scenario that is only meaningful with finance data (providers, strategies, the `trading` clock, GBM alias, cache, `fetch`) is **not** ported. Rename functions with the ticket prefix (`test_e18_t0N_...`), no network, `tmp_path` only, synthetic fixtures (NFR-08). Never loosen a tolerance, add retries or skip a test to get green (CLAUDE.md section 6). If a ported test exposes a defect in `src/`, fix it in the same ticket and say so in STATUS.

**Scenarios to restore (original path under `tests/` at the baseline commit - what it covers):**
- `unit/test_e2_t07_preparer.py` - `Preparer` fit / transform: train-window statistics, lags, standardization, masks (the core part of the Part I preparer)
- `unit/test_e1_t02a_schema.py and unit/test_e1_t02b_yaml.py` - config schema validation and YAML round trip: `extra="forbid"`, paths in errors, migration hook, resolved dump (neutral configs only)
- `unit/test_e3_t06_lattice.py` - lattice grids, ordering helpers and post-sort of states
- `unit/test_e3_t04_explicit_durations.py` - explicit duration families: pmf, hazard, mean sojourn, `init_from_mean_sojourn` (the duration contract suite covers some; port the closed-form and edge cases)
- `unit/test_e9_t01_product_emission.py and unit/test_e9_t01_multiseries_data.py` - `ProductEmission` / multi-series data: independence given the regime, masks, the primary grid
- `finance/test_e10_t05_quality_finance.py` - the neutral half: the data-quality report (`data/quality.py` is 0 % covered); the finance half stays out

## Creates
- `tests/unit/test_e18_t04_*.py`, `tests/property/` where the original was a property test
- a fast, reduced test of `presets/fixtures.py` generators and of `estimation/recovery_ext.py` (R7-R11 at `T` of a few hundred, no accuracy claim) so that the slow-only code is executed in the fast suite
- `pyproject.toml`: `fail_under = 90` (only if the measured total allows it, see AC1)
- `spec/STATUS.md`, `changelog.d/E18-T04.misc.md`

## Acceptance criteria
1. `data/quality.py` >= 85 %, `model/lattice.py` >= 85 %, `presets` >= 85 %, `estimation/recovery_ext.py` >= 70 % in the fast suite.
2. The measured global coverage of the CI `test` job is >= 90 % (after E18-T02 and E18-T03): then `fail_under` is set back to 90 and the comment above it in `pyproject.toml` is removed. If the total is below 90 %, the ticket lists the files that hold the gap, writes tests for the largest ones and only then sets the gate to the highest value the suite supports, never lower than 85 %; the shortfall is a STATUS entry for the owner.
3. Each scenario named above is ported (`test_e18_t04_` prefix) or listed in STATUS with the reason it is not.
4. Every tracked package (`model`, `engine`, `estimation`, `inference`, `data`, `evaluation`) stays >= 85 % in `scripts/check_package_coverage.py`.
5. `uv run nox -s lint types tests` is green locally and in CI.

## Tests
Ported scenario tests as listed; fast reduced tests of the generators and the extended recovery harness (they assert that the pipeline runs and returns finite values, not recovery accuracy: that is the slow suite).

## Out of scope
- Provider, cache and strategy tests (`regimekit` only).
- Raising the per-package gate above 85 %.

## Connections
- Depends on: E18-T02, E18-T03
- Blocks: none
- Relates to: E14-T06 (slow recovery suite), E10-T05
