# Concepts

<!-- Implements: FR-G01, FR-G02, FR-G03, FR-G05 -->

A **hidden semi-Markov model** (HSMM) describes a sequence `y_1, ..., y_T` as emitted by a hidden *regime* that
stays in one of `N` states for a random *sojourn* and then jumps to another. `hsmmkit` is neutral about what the
regimes mean: activities of a sensor wearer, health states of a machine, phases of a process.

| Concept | Meaning | Where |
|---|---|---|
| **Regime** | one of `N` hidden states, with its own emission law and sojourn law | `model.n_states` |
| **Segment** | a maximal run of one regime, `(start, end, regime)` with `end` inclusive | `PosteriorResult.segments` |
| **Emission** | the law of the observation given the regime (Gaussian, Poisson, MS-AR, mixtures, ...) | `model.emission`, [families](core/families.md) |
| **Duration** | the law of the sojourn length (geometric, negative binomial, gamma, nonparametric, ...) | `model.duration`, [durations](core/durations_topology.md) |
| **Transition** | which regime follows (`pi_ij`), optionally restricted by a topology and driven by covariates | `model.transition`, `model.topology` |
| **Clock** | the step size `Delta_t` of each row and the grid of a forecast | `data.clock`, [clocks](core/clocks.md) |
| **Support** | the kind of observation: `real`, `count`, `binary`, `categorical` | declared by the family |
| **Engine** | the inference algorithm: `expanded` (phase-expanded chain) or `explicit` (segment recursion) | `model.engine`, [math](../math/engines.md) |
| **Estimator** | how parameters are fitted: `map`, `em`, `gem`, `vb`, `mcmc` | `estimation.method`, [estimators](../guide/estimators.md) |

Structure lives in builders, never as special cases inside the engines; every parameter goes through one
parameter manager (`ParamSpec`), which is how the same engine serves MAP, EM, variational Bayes and sampling.

## Domain neutrality and extension

The library references no prices, symbols, providers or calendars. Applications register components (emissions,
durations, metrics, sources, clocks, transforms, inits, presets) and may subclass configuration sections, but they
never patch core objects ([extending](extending/index.md)). The configuration has no `profile` key.

## Index and range conventions

Code index `t` (0-based) is math step `t + 1`. Segments `(start, end, regime)` have an inclusive `end`; windows,
folds and slices have an exclusive `end`. A covariate row `t` is the lagged value usable at step `t`.
