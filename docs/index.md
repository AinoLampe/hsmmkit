# hsmmkit

<!-- Implements: NFR-16, NFR-18 -->

A domain-neutral JAX library for **hidden semi-Markov models**: regime detection with explicit sojourn-time
distributions, structured state spaces, covariate-driven transitions, probabilistic forecasting, walk-forward
evaluation and a model bundle. The core knows no application domain: data enters through sources (`numpy`,
`pandas`, `csv`, `parquet`, `xarray`), time through clocks, and applications extend it through registries.

**Getting started**: [install](guide/install.md), the [quickstart](guide/quickstart.md) and the
[concepts](guide/concepts.md). **Core guide**: sources, clocks, families, durations and topology, supervision,
several sequences, estimators, model selection, online inference, interoperability and plotting.
**Extending**: [plug-ins](guide/extending/plugins.md), sources, clocks, metrics, presets and the
[case study](guide/extending/case_study.md) of the finance application. **Math**: the [governing
formulas](math/parameters.md) with a symbol-to-code table per page. **Tutorials**: [segmentation and
counts](tutorials/index.md), executed in CI. **Reference**: the [API](api/index.md), the
[architecture decisions](adr/index.md), [deprecations](guide/deprecations.md) and the releases.
`regimekit` (market-regime detection and forecasting) is an example extension built on top of `hsmmkit`.
