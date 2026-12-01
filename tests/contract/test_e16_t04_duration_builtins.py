"""E16-T04 AC5: every built-in duration family passes the duration contract suite."""

from __future__ import annotations

from hsmmkit.model.duration.gamma import GammaDuration
from hsmmkit.model.duration.geometric import GeometricDuration
from hsmmkit.model.duration.lognormal import LogNormalDuration
from hsmmkit.model.duration.negbin import NegBinDuration
from hsmmkit.model.duration.nonparametric import NonparametricDuration
from hsmmkit.model.duration.poisson import PoissonDuration
from hsmmkit.model.duration.weibull import WeibullDuration
from hsmmkit.testing import duration_contract
from hsmmkit.testing.duration_contract import (  # noqa: F401
    DurationCase,
    pytest_generate_tests,
    test_duration_contract,
)

for _name, _factory in {
    "geometric": GeometricDuration,
    "negbin": lambda: NegBinDuration(r=(2, 3)),
    "gamma": GammaDuration,
    "weibull": WeibullDuration,
    "lognormal": LogNormalDuration,
    "poisson": PoissonDuration,
    "nonparametric": lambda: NonparametricDuration(d_max=600),
}.items():
    duration_contract.register_case(DurationCase(name=_name, factory=_factory))
