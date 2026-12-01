# Stability and deprecation policy

<!-- Implements: NFR-07, NFR-14 -->

From 0.3.0 the following follow semantic versioning: the module `hsmmkit.testing` (the contract suites, their case
dataclasses, `CHECKS` and pytest hooks), the protocols of emission and duration families, metrics, sources and
clocks, `PreparedDataset` and `SequenceBatch`, and the registry API (`hsmmkit.plugins`). Breaking changes of these
happen only in a major release (before 1.0: a minor release) and are announced one release ahead with a
`DeprecationWarning` that names the removal version. Every deprecation is listed in
[Deprecations](../deprecations.md) with its replacement.

Additions (a new optional protocol method, a new check in a contract suite that a conforming component passes)
are not breaking. A contract suite never adds a check that a component following the documented protocol would
fail without a deprecation period.

Plug-ins should declare a compatible range (`hsmmkit>=0.y,<0.(y+1)` before 1.0) and run the contract suites in
their own CI; the example plug-in (`examples/plugins/hsmmkit-vonmises`) and the scaffold of
`hsmmkit new-family` do this. The nightly `downstream` job runs the finance application's suite against the
current `hsmmkit`, so a change that breaks it is fixed or comes with an adaptation there.
