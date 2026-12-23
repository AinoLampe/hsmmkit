# Architecture decisions

Each ADR records a decision, its context, and its consequences, per the format in the repository's
`CONTRIBUTING.md`. Numbers 0001–0010 are the Part I baseline; 0012–0013 record the Part
II amendments folded into the baseline (overview §8). 0011 (safetensors bundle format) is written by E8-T01; 0014+ (reserved for
Part II, or raised during implementation) are added by the tickets that need them.

| ADR | Decision |
|---|---|
| [0001](0001-continuous-time-parameters-discrete-inference.md) | Continuous-time parameters, discrete-time inference |
| [0002](0002-license-and-data-redistribution.md) | Apache-2.0 license; provider data never redistributed |
| [0003](0003-jax-equinox-optax-stack.md) | JAX + Equinox + Optax stack; no TFP |
| [0004](0004-generic-engine-structured-state-index.md) | One generic engine over a structured state index |
| [0005](0005-map-lbfgs-primary-estimator.md) | MAP via L-BFGS is the primary estimator |
| [0006](0006-shifted-negbin-phase-expansion.md) | Shifted negative-binomial phase expansion |
| [0007](0007-explicit-duration-regular-grid.md) | Explicit-duration engine requires a regular grid |
| [0008](0008-approx-inference-plugin.md) | Approximate-inference plug-in interface; structured mean-field for factorial models |
| [0009](0009-pydantic-v2-yaml-config.md) | pydantic v2 + YAML configuration |
| [0010](0010-typer-cli-pandas-pyarrow.md) | typer CLI; pandas in the data layer; pyarrow parquet |
| [0011](0011-safetensors.md) | safetensors for the model bundle (new runtime dependency) |
| [0012](0012-core-profile-split.md) | Core/profile split (superseded by 0014) |
| [0013](0013-three-clocks.md) | Three clocks, including `steps` (amended by 0015) |
| [0014](0014-two-repo-split.md) | Two repositories: `hsmmkit` library and `regimekit` application (accepted) |
| [0015](0015-clock-registry.md) | Clock registry; `trading` in the finance application |
| [0016](0016-config-extension.md) | Registries and config subclassing instead of the `profile` key |
| [0017](0017-entry-points.md) | Entry-point plug-ins (lazy discovery, no override) and the public `hsmmkit.testing` contract suites (accepted) |
| [0018](0018-estimator-peers.md) | EM / GEM / VB / MCMC as peers of MAP behind one `Estimator` interface (accepted) |
| [0019](0019-supervision-masks.md) | Supervision (labels, boundaries) as engine masks |
| [0020](0020-hungarian.md) | Vendored Hungarian algorithm instead of scipy at run time |
| [0021](0021-multi-sequence.md) | Multi-sequence data: `vmap` over single-sequence engines, length buckets |
| [0022](0022-in-scan-emissions.md) | Recurrent emissions (carry) and the annualization exception |
| [0023](0023-endogenous-covariates.md) | Endogenous covariates as emission channels (accepted) |
| [0024](0024-arviz-numpyro.md) | ArviZ as the Bayesian output format; NumPyro the only sampler backend in 0.x (accepted) |
| [0025](0025-deprecation-policy.md) | Deprecation policy and semantic-versioning scope from 0.3.0: two-minor cycle, `DeprecationWarning`, table (accepted) |
| [0026](0026-online-em.md) | Online EM: Cappé–Moulines recursion on the expanded engine, closed-form components, `kappa = 0.6` (accepted) |
| [0027](0027-hdp-hsmm.md) | HDP-HSMM (weak limit): design spike, no-go before 0.5.0, go afterwards (accepted) |
| [0028](0028-map-objective-without-jacobian.md) | The MAP objective has no change-of-variables term; only MCMC samples the density of `u` (accepted) |
| [0029](0029-restart-dispersion-in-nats.md) | Restart dispersion is an absolute gap in nats, not a relative one (accepted) |
| [0030](0030-randomized-pit-for-discrete-supports.md) | Randomized PIT for the pseudo-residuals and the fit-report PIT of discrete supports (accepted) |
