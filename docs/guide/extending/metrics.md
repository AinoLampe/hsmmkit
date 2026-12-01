# Metrics

A **metric** (kind `metric`, entry-point group `hsmmkit.metric`) is a named callable over a context that declares
what it needs. Register a function with the decorator:

```python
from hsmmkit.evaluation.metrics.registry import metric


@metric("my_score", {"forecast"}, better="higher")
def my_score(**ctx):
    forecast, realized = ctx["forecast"], ctx["realized"]
    return float(...)
```

`needs` names the context entries the metric reads (`forecast`, `realized`, `horizon`, `posterior`, `fit`,
`labels`, or the name of an origin hook's frame); a runner skips a metric whose needs it cannot supply. A metric
returns a float or a dict of named floats; `aggregate="rms"` makes a runner combine per-origin values by their
root mean square; `better` tells `compare` which direction ranks best. Through an entry point the object is a
metric instance (for example `FunctionMetric(name, needs, fn)`) exposed under the metric name.

The contract suite `hsmmkit.testing.metric_contract` checks the declaration (`name`, `needs`, `aggregate`),
determinism and the behaviour on NaN input; register a `MetricCase(name, metric, ctx_factory)` and import
`pytest_generate_tests` and `test_metric_contract`.
