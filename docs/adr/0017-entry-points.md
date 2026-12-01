# ADR-0017: Entry-point plug-ins and the `hsmmkit.testing` public contract

Status: accepted (E16-T04).
Implemented by: E16-T04, E16-T06.

## Context

Third-party packages (and the finance application) must be able to contribute components by installation alone,
without patching `hsmmkit` objects (D24, FR-PL01). A plug-in author needs a way to prove compliance (FR-PL02) and
a fast start (FR-PL03).

## Decisions

1. **Discovery through Python entry points.** The groups are `hsmmkit.<kind>` for the kinds `emission`,
   `duration`, `metric`, `source`, `clock`, `transform`, `init`, `preset`, `splitter`, `estimator`,
   `ppc_statistic`. The entry-point name is the component name; the value `module:object` is the component (a
   class, function, factory or metric object). The plug-in module exposes the object and does **not** call
   `register`. `covariate_forecaster` is not a plug-in kind in 0.4.0.
2. **Lazy, on first use.** `Registry._discover` scans the groups at the first `get` / `names` / `entries` / `has` call,
   never at `import hsmmkit` (a broken installation must not break the import). Scanning imports nothing: `names` lists a plug-in without importing its module;
   `get` imports it once; `entries` imports every plug-in of the kind and leaves out the ones that fail to load.
3. **No silent override.** A name offered by two distributions, or by a distribution and a core component, is a
   conflict of that name only: requesting it raises a `ConfigError` naming both distributions (or the
   distribution and `hsmmkit.core`), `plugins list` shows `conflict: ...`, every other name keeps working. The
   `[tool.hsmmkit] override` table of the concept is **not supported** in 0.4.0, so duplicates are always errors.
4. **Failures are reported against the distribution.** A plug-in whose import raises is listed by
   `hsmmkit plugins list` with the status `failed to load: <reason>` and raises a `ConfigError` naming its
   distribution and version only when it is used.
5. **Contract suites are public API.** `hsmmkit.testing` exports `family_contract`, `duration_contract`,
   `metric_contract`, `source_contract` and `clock_contract`; their `CHECKS`, case dataclasses and
   `pytest_generate_tests` / `test_*_contract` hooks are semver-stable from 0.3.0 (NFR-14; ADR-0025 states the policy).
6. **Scaffold without a template engine.** `hsmmkit new-family NAME [--kind emission|duration]` renders the tree
   `hsmmkit/templates/family-plugin/` (`.tmpl` files, a `__pkg__` directory) with plain `{{variable}}`
   substitution. The ticket text names `copier`; a new (even optional) dependency for filling four variables is not
   justified, so none is added. The tree is not a `copier` template (no `copier.yml`). The name must not already be
   registered for the kind.

## Consequences

- An installed plug-in is available to configs, `plugins list` and the contract suites with no change in `hsmmkit`.
- The CI job `plugin` builds the example plug-in (`examples/plugins/hsmmkit-vonmises`) into a wheel, installs it into a fresh
  environment next to `hsmmkit`, runs its contract suite and a `fit` / `decode` run.
- Plug-in code runs with the user's privileges at the first registry use: install plug-ins from trusted sources only.
