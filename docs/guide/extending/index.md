# Extending: registering a component

Every named component is registered in `hsmmkit.plugins.REGISTRY` under a *kind* and a *name*:

| Kind | Components today |
|---|---|
| `emission` | `gaussian`, `student_t`, `poisson`, `bernoulli`, `categorical`, `msar`, `mixture`, `product` |
| `duration` | `geometric`, `negbin`, `poisson`, `gamma`, `weibull`, `lognormal`, `nonparametric` |
| `metric` | the metrics of `hsmmkit.evaluation.metrics` |
| `init` | `rolling_kmeans`, `lattice_jitter`, `random`, `labels` |
| `covariate_forecaster` | `freeze`, `scenario`, `bootstrap`, `ar` |
| `source` | `numpy`, `pandas`, `csv`, `parquet`, `xarray` |
| `clock` | `steps`, `calendar` |
| `transform`, `preset`, `splitter`, `estimator`, `ppc_statistic` | `identity`/`diff`, the core presets, `sequence_kfold`/`walk_forward`, `map`/`em`/`gem`/`vb`/`mcmc`, `acf_abs`/`sojourn_mean`/`kurtosis` |

Register a component with the decorator; the name is the one used in the configuration file:

```python
from hsmmkit.plugins import register


@register("init", "my_start")
def my_start(data, spec, key): ...
```

`provenance` (shown in error messages) defaults to the origin of the calling module (`hsmmkit.core`, or the extension's top-level package). Registering a name twice raises a `ConfigError`
that names both provenances; an unknown name raises a `ConfigError` listing every registered name.

Registration happens when the defining module is imported. Reading the registry never writes, so no locking is
needed. Extensions register components; they do not patch core objects.

## Configuration versions

The core configuration (`hsmmkit.config.schema.ProjectConfig`, schema version 1) has no application vocabulary.
Applications extend the core schema
by subclassing its sections and registering migrations per `SCHEMA_ID` (ADR-0016).

## In this section

[Emission families](families.md) and the contract suites; [plug-ins](plugins.md) (entry points, scaffold, CI);
[sources](sources.md), [clocks](clocks.md), [metrics](metrics.md), [presets](presets.md);
[stability and deprecation policy](stability.md); the [case study](case_study.md) of the finance application.

<!-- Implements: FR-G05, FR-G06 -->
