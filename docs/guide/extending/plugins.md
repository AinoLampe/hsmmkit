# Plug-in packages

<!-- Implements: FR-PL01, FR-PL02, FR-PL03, FR-EM08 -->

An installed package contributes components through **entry points**; `hsmmkit` itself is not modified
(ADR-0017). `emission`, `duration`, `metric`, `source`, `clock`, `transform`, `init`, `preset`, `splitter`,
`estimator` and `ppc_statistic` components can come from plug-ins.

## Entry points

```toml
# pyproject.toml of the plug-in
[project.entry-points."hsmmkit.emission"]
vonmises = "hsmmkit_vonmises.family:VonMisesFamily"
```

The group is `hsmmkit.<kind>`, the entry-point name is the name used in the configuration, and the value
`module:object` is the component. The module only defines the object: it does not call `register`.

- Discovery happens when the registry is first used (never at `import hsmmkit`). Listing names imports nothing;
  the module is imported when the component is first requested.
- A name offered twice (two distributions, or a distribution and a built-in) is a `ConfigError` naming both.
  There is no override mechanism.
- A plug-in whose import fails shows `failed to load: ...` in `hsmmkit plugins list` and raises a `ConfigError`
  naming its distribution only when a configuration uses it.

```console
$ hsmmkit plugins list --kind emission
emission  gaussian  hsmmkit           0.4.0  core
emission  vonmises  hsmmkit-vonmises  0.1.0  loaded
```

## Start from the scaffold

```console
$ hsmmkit new-family ring --kind emission --dir .
$ cd hsmmkit-ring && pip install -e . && pytest
```

The generated package (`hsmmkit-ring`, entry point `ring`, class `RingFamily`) works as generated: a placeholder
implementation (independent Gaussians for `emission`, the geometric law for `duration`) whose contract tests
pass. Replace the placeholder following the `TODO` comments and keep the tests green.

## Prove compliance: the contract suites

`hsmmkit.testing` is public API, semver-stable from 0.3.0:

| Suite | Case | Checks |
|---|---|---|
| `family_contract` | `FamilyCase(name, factory, theta_factory, data_factory, ...)` | density vs reference, sampling moments, `dt` scaling, support validation, covariate links, parameter round trip, optional hooks, clocks |
| `duration_contract` | `DurationCase(name, factory, ...)` | pmf mass, mean vs `mean_sojourn`, hazard rebuilds the pmf, survival (`tail_mass`), phase chain vs `log_pmf` |
| `metric_contract` | `MetricCase(name, metric, ctx_factory)` | declared `name`/`needs`/`aggregate`, deterministic, NaN inputs |
| `source_contract`, `clock_contract` | see their modules | |

```python
from hsmmkit.testing import duration_contract
from hsmmkit.testing.duration_contract import (  # noqa: F401  (pytest collects these)
    DurationCase,
    pytest_generate_tests,
    test_duration_contract,
)

duration_contract.register_case(DurationCase(name="my-duration", factory=MyDuration))
```

Every check is also a plain function (`duration_contract.CHECKS`) that raises `AssertionError` with a readable
message, so a failing component can be inspected without pytest.

## The example: von Mises

`examples/plugins/hsmmkit-vonmises` is a circular emission (`mean`, `kappa`; `scale_by_dt: false`; no `cdf`, so
pseudo-residuals and PIT diagnostics are skipped for it, and no closed-form M-step). Two hooks matter for a
family without a `scale` parameter: `default_sort_name(theta)` names the parameter that orders the regimes when no
spec is fixed or ordered (label switching), and a missing `cdf` is reported as "no PIT diagnostics" in
the fit report instead of failing.
CI (job `plugin`) builds the wheel, installs it into a fresh environment and runs its contract suite and a `fit` /
`decode` run on a config that names `emission.family: vonmises`.
