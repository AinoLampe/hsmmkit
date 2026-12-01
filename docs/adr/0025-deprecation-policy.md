# ADR-0025: Deprecation policy and semantic-versioning scope from 0.3.0

Status: accepted (E17-T03).
Implemented by: E17-T03.

## Context

Plug-in authors (entry points, `hsmmkit.testing`) and applications (the finance application is the first) build
on `hsmmkit`. They need to know what is stable, how long a feature is kept after it is announced for removal and
how the announcement reaches them. Before 1.0 semantic versioning permits breaking minor releases; the library
gives up part of that freedom from 0.3.0 on, in exchange for plug-ins that survive upgrades.

## Decision

1. **Public API** (stable under this policy): everything exported from `hsmmkit.__all__`; the module
   `hsmmkit.testing` (contract suites, case dataclasses, `CHECKS`, pytest hooks); the protocols `EmissionFamily`,
   `DurationFamily`, `Source`, `Clock`, `Metric`, `Splitter`, `Estimator`, `OnlineFilter`, `ObservationTransform`
   and `OriginHook`; `PreparedDataset` and `SequenceBatch`; the registry API (`hsmmkit.plugins`); the keys of the
   configuration schema; the CLI commands and options; the model bundle format.
2. **Semantic versioning from 0.3.0.** A breaking change of the public API happens only in a minor release
   (before 1.0) or a major release (from 1.0) and only after a deprecation cycle. Additions are not breaking: a
   new optional protocol method, a new config key with a default, a new check in a contract suite that every
   component following the documented protocol passes.
3. **Two-minor deprecation cycle.** A feature deprecated in `0.y` is removed no earlier than `0.(y+2)`. From
   1.0 it is removed no earlier than the next major release.
4. **Announcement.** The deprecated feature emits a `DeprecationWarning` that names the removal version and the
   replacement (`hsmmkit.utils.deprecation.deprecated` for callables, `warn_deprecated` for keys and options) and
   gets a row in `docs/guide/deprecations.md` (item, deprecated in, removed in, replacement) in the same change.
   A changelog fragment of kind `removal` accompanies the removal itself.
5. **Enforcement.** `tests/unit/test_e17_t03_deprecations.py` fails when a registered deprecation is past its
   removal version, when the removal version violates the two-minor rule, or when a registered deprecation has no row in
   the table (or the row disagrees on the versions); for the `mcmc` extra it also checks that the alias is
   absent from `pyproject.toml`.
6. **Experimental areas** are named as such in their documentation (the factorial prototype) and are outside this
   policy.

## Consequences

- Plug-in authors can pin `hsmmkit>=0.y,<0.(y+1)` and rely on a warning one release ahead of every removal.
- Maintainers pay for each deprecation twice (the shim and its test) and plan removals on the release calendar.
- The `mcmc` extra (a pure alias of `bayes`, deprecated in 0.1.0 before this policy took effect) is removed in
  0.5.0. By ticket decision (E17-T03) the removal is already in the tree, i.e. earlier than the table's removal
  version for any 0.2.x-0.4.x release; it predates the policy and the alias carried no runtime signal.
