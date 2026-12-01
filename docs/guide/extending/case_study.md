# Case study: the finance application

<!-- Implements: FR-G07, FR-G08, FR-G09, FR-EM06, NFR-18 -->

`regimekit` is the market-regime application built on `hsmmkit`. It depends on the library through its public API
only; the library never imports it (FR-G08). What it adds shows every extension point at work:

| Extension point | What `regimekit` contributes |
|---|---|
| **Clock** | `trading`: `Delta_t = 1 / (252 H)` years for `H` bars per day, registered under the name `trading` (the only place that constant lives) |
| **Source** | kind `provider`: market-data providers behind one protocol with a parquet cache and snapshot identifiers for offline replay |
| **Transform** | observation transforms such as log returns, applied by the generic preparer |
| **Families** | `gbm` (a `gaussian` with `dt` scaling and an Ito correction, registered under its own name), Ornstein-Uhlenbeck with exact discretization and a Merton jump-diffusion |
| **Origin hooks** | the walk-forward backtest calls hooks at every forecast origin; the application's hook accounts position-based strategies and costs and returns its frames under `extras` |
| **Config** | `FinanceConfig` subclasses the neutral `ProjectConfig` (schema version 2) and migrates its own version-1 files automatically (ADR-0016) |
| **CLI and project** | the application builds its command line with `build_app` (adding `fetch` and the provider exit code 5) and subclasses `Project` |
| **Bundles** | the model bundle keeps the application's suffix and records its schema and extension data |
| **Presets** | finance presets are registered under the application's namespace |

The split kept every numerical result: the golden values of the last release before the split are asserted bitwise
in the application, and the library's own golden tests were carried over unchanged (FR-G09, the extraction kept the
git history of every module taken over). The `downstream` CI job installs the application's current main branch
against the library's head every night (NFR-18).

Writing your own extension follows the same pattern, usually with fewer pieces: register the components,
subclass the config sections you need, and run the contract suites ([plug-ins](plugins.md)).
