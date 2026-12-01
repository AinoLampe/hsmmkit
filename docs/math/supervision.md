# Supervision as engine-level masks

<!-- Implements: FR-SV01, FR-SV02, FR-SV03 -->

Labels and known boundaries restrict the state paths the engines sum over (ADR-0019). Nothing about the model
changes: the masks are dynamic arrays (`-\infty / 0`), not static configuration, so a labelled and an unlabelled
fit share one compiled program.

## Partial labels

A label set `\mathcal{L}_t \subseteq \{1..N\}` per step (all regimes when the step is unlabelled) multiplies the
emission term: the log-emission of regime `i` at step `t` becomes

$$
\tilde\ell_{t,i} = \ell_{t,i} + \log \mathbf{1}[\, i \in \mathcal{L}_t \,].
$$

The forward-backward recursions, the Viterbi path and the E-step then give the *constrained* posterior
`P(z_t = i \mid y_{1:T}, \mathcal{L})` and the likelihood `p(y_{1:T}, z_t \in \mathcal{L}_t \; \forall t)`: a likelihood of
the data **and** the labels, which must not be compared with an unconstrained one. In the explicit engine a
segment `(s, d, j)` is allowed only if every step it covers admits `j`.

## Boundaries

`must_switch_at = t` forces `z_{t-1} \neq z_t` (a segment starts at `t`); `must_not_switch_at = t` forces
`z_{t-1} = z_t`. In the expanded engine this masks the transition matrix `A_t` of that step (the diagonal in the
first case, the off-diagonal blocks and phase advances out of the last phase in the second); in the explicit
engine it restricts the segment starts and ends. A constraint set with zero likelihood (for example two must-switch
steps closer than the minimum duration of a negative-binomial regime) raises `ConstraintError` with the step.

## Label-informed initialization

`init: labels` fits the emission parameters of regime `i` to the labelled steps with `z_t = i`, the jump matrix to
the label-change counts, and the duration parameters to the lengths of the *complete* label runs (runs touching the
start or end of a sequence are censored). Regimes without a label fall back to the `random` init.

## Symbols and code names

| Math | Code |
|---|---|
| `\mathcal{L}_t` | `PreparedDataset.labels (T, N)` bool |
| boundary sets | `PreparedDataset.boundaries`, `data.labels.boundaries` |
| masks | `engine.constraints.explicit_constrain`, `boundary_code` |
| infeasible constraints | `ConstraintError` (CLI exit code 3) |
| label init | `estimation.init: labels` |
