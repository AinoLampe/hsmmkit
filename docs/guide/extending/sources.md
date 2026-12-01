# Sources

A **source** reads observations (and optional covariate series) into an `ObservationSet`. The core registers
`numpy`, `pandas`, `csv`, `parquet` and `xarray` (the last needs the `xarray` extra). A source is a registered
object (kind `source`, entry-point group `hsmmkit.source`) with a `name`, an `options_model` (a pydantic model
that validates `data.source`) and `load(opts, obj=None)`:

```python
from pydantic import BaseModel, ConfigDict

from hsmmkit.data.contracts import ObservationSet


class MyOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str
    observation_columns: list[str]


class MySource:
    name = "mysource"
    options_model = MyOptions

    def load(
        self, opts: MyOptions, *, obj: object | None = None
    ) -> tuple[
        ObservationSet, list[ObservationSet]
    ]: ...  # read opts.path; return the observations and the covariate series (possibly none)
```

The returned `ObservationSet` carries `values (T, M)`, `series_names`, optional `times`, `source` and
`sequence_ids`; time-less data are valid under the `steps` clock. Run `hsmmkit.testing.source_contract.check_source`
with a `SourceCase` (factories for the options and an in-memory object on the synthetic fixture) to prove the
contract. Sources of other kinds (a provider with a cache, a database) register under their own name and are
selected with `data.source.kind`.
