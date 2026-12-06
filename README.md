# hsmmkit

A domain-neutral JAX library for **hidden semi-Markov models**: regime detection and segmentation with explicit
sojourn-time distributions, structured state spaces (topology, absorbing and censored states), covariate-driven
transitions, several observation sequences, labels and boundaries as supervision, probabilistic forecasting,
online filtering with alerts, and estimators that are peers behind one interface (MAP, EM, generalized EM,
variational Bayes, MCMC).

```bash
pip install hsmmkit                       # core (CPU)
pip install "hsmmkit[plot,sklearn,xarray]"   # optional integrations
pip install "hsmmkit[bayes]"              # NumPyro / ArviZ sampling
conda install -c conda-forge hsmmkit      # Linux and macOS, once the feedstock exists; Windows: pip or WSL2
```

```bash
hsmmkit presets list
hsmmkit presets write core/segmentation_gaussian_ltr work/ && cd work
hsmmkit fit segmentation_gaussian_ltr.yaml
hsmmkit selftest                          # fits simulated data twice on your backend
```

Python 3.13 or newer. The documentation (`docs/`, built with `uv run nox -s docs`) has a quickstart, the core
guide, the math pages with a symbol-to-code table each, a guide for writing plug-ins (entry points, contract
test suites, a scaffold: `hsmmkit new-family`) and two executed tutorials (segmentation, reliability counts).

The library knows no application domain; applications extend it by registering components. `regimekit`
(market-regime detection and forecasting) is an example extension built on top of it.

Licensed under the Apache License 2.0. Development conventions: [CONTRIBUTING.md](CONTRIBUTING.md) and
[CLAUDE.md](CLAUDE.md).
