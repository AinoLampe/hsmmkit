# Roadmap

<!-- Implements: NFR-16 -->

What comes after 0.5.0, in rough order of readiness. Nothing here is promised for a date; each item names the
decision or ticket that records its current state.

| Topic | State | Where |
|---|---|---|
| **Factorial / coupled regimes** (several chains with a joint emission) | A prototype exists as an experimental module outside the stable API; the design record is ADR-0008. The state space of a product chain grows with the product of the chain sizes; the approximate-inference plug-in interface is the route for larger models | ADR-0008, `hsmmkit.statespace.factorial` |
| **Markov-switching GARCH and other in-scan emissions** | Recurrent emissions are supported by the engine (ADR-0022); concrete volatility families belong to applications (the finance application ships an MS-GARCH spike) | ADR-0022 |
| **Endogenous covariates** | Design settled (ADR-0023): covariates that depend on past observations enter as emission channels; implemented for the autoregressive emission | ADR-0023, `msar` |
| **Online EM** | Shipped as an option of the online filter (Cappé-Moulines recursion on the expanded engine, closed-form components; ADR-0026). Open: drift alerts on the parameters, online EM for the explicit engine | ADR-0026, `docs/math/online.md` |
| **HDP-HSMM** (weak-limit, infinitely many regimes) | Design spike done; **no-go before 0.5.0, go afterwards** as a separate epic with the interface changes listed in the ADR | ADR-0027 |
| **Explicit-engine online filtering** | The online filter needs the expanded engine; a filter over `(regime, elapsed)` states would bring alerts and fixed-lag smoothing to explicit models. The explicit engine also assumes a regular grid (ADR-0007) | `docs/guide/core/online.md` |
| **Calendar clock units** | The `calendar` clock counts years of 365.25 days; clocks with other year conventions are registered by applications. A day-based clock unit is under consideration (Part II section 19, item 20) | [clocks](guide/core/clocks.md) |
| **A `polars` source** | A plug-in example for the source protocol; no core dependency is planned | [sources](guide/extending/sources.md) |
| **Predictive checks for explicit models with covariates** | The one-step predictive distribution (PIT, pseudo-residuals) of the explicit engine covers constant jumps and durations; left-censoring, covariates and duration-dependent jumps are open (ticket E18-T01) | [model adequacy](guide/core/adequacy.md) |

See also the [deprecations](guide/deprecations.md) and the [release notes](releases/0.5.0.md).
