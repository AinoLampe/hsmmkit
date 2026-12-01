# Families (generated)

Generated from the registry by `scripts/gen_families_table.py`; do not edit. Run
`uv run python scripts/gen_families_table.py` to refresh it (CI checks that it is current).
The capability columns say what the estimators can use: a family without a closed-form M-step is estimated by
numerical M-steps (ECM) or by MAP; without a conjugate prior it is not available to VB and blocked Gibbs.

## Emission families

| Name | Class | Support | M-step | Conjugate prior | Scales with `dt` | Provenance |
|---|---|---|---|---|---|---|
| `bernoulli` | `BernoulliFamily` | binary | yes | yes | - | hsmmkit.core |
| `categorical` | `CategoricalFamily` | categorical | yes | yes | - | hsmmkit.core |
| `gaussian` | `GaussianFamily` | real | yes | yes | - | hsmmkit.core |
| `mixture` | `MixtureFamily` | real | yes | yes | - | hsmmkit.core |
| `msar` | `MSARFamily` | real | yes | yes | - | hsmmkit.core |
| `poisson` | `PoissonFamily` | count | yes | yes | yes | hsmmkit.core |
| `product` | `BlockProductEmission` | real | yes | yes | - | hsmmkit.core |
| `student_t` | `StudentTFamily` | real | - | - | - | hsmmkit.core |

`product` and `mixture` have a capability when every block / component has it; `student_t` is estimated by MAP or numerical M-steps.

## Duration families

| Name | Class | Representation | Explicit engine | Provenance |
|---|---|---|---|---|
| `gamma` | `GammaDuration` | explicit | yes | hsmmkit.core |
| `geometric` | `GeometricDuration` | phase | yes | hsmmkit.core |
| `lognormal` | `LogNormalDuration` | explicit | yes | hsmmkit.core |
| `negbin` | `NegBinDuration` | phase | yes | hsmmkit.core |
| `nonparametric` | `NonparametricDuration` | explicit | yes | hsmmkit.core |
| `poisson` | `PoissonDuration` | explicit | yes | hsmmkit.core |
| `weibull` | `WeibullDuration` | explicit | yes | hsmmkit.core |
