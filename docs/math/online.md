# Online inference

<!-- Implements: FR-ON01, FR-ON02, FR-ON03, FR-ON04, FR-ON05, NFR-14, NFR-15 -->

## Filtering

The online filter keeps the scaled forward vector of the expanded chain, `\alpha_t(s) = P(s_t = s \mid y_{1:t})` up
to the running normalizer, and updates it with the *same* step as the offline scan:

$$
\log\alpha_t = \log\bigl(\mathrm{softmax}(\log\alpha_{t-1})^\top A_t\bigr) + \ell_t, \qquad
\log p(y_{1:t}) = \log p(y_{1:t-1}) + \log\!\sum_s \bigl(\cdots\bigr).
$$

A step costs `O(S^2)` with `S` expanded states and the result is equal to the offline filter bitwise on the same
backend (NFR-15). Filtered regime probabilities collapse the expanded state over phases and memory.

## Fixed-lag smoothing

With lag `L` a ring buffer of the last `L + 1` emission terms, `dt` and forward vectors gives
`P(z_{t-L} \mid y_{1:t})` by a backward pass of length `L`: cost `O(L S^2)`, memory `O(L S)`. The value equals the
offline smoother run on the prefix `y_{1:t}` (to `10^{-12}`), not the smoother of the whole series.

## Alerts

A probability rule with hysteresis fires `on` when `P(z_t = i) \ge p_{on}` and `off` when it falls below `p_{off}`
(`p_{off} < p_{on}`). A remaining-duration rule uses the expected remaining sojourn of the current segment,

$$
E[\text{remaining}] = \frac{\Delta}{a(t)} \sum_{c} P(\text{phase } c \mid i)\,(r_i - c + 1),
$$

for phase-type durations with `r_i` phases and advance probability `a(t)`. It counts the steps the segment still
occupies **including the current step `t`** (at a regime's entry it is the mean sojourn; the number of future steps
after `t` is one less; geometric: `1/a`). `a(t)` is the per-state advance probability exactly as `A_t` uses it
(`statespace.transitions.state_advance_prob`): an absorbing regime (E12-T03) has `a = 0` and an expected remaining
duration of `+\infty`, so a remaining-duration rule never fires for it (ST-75).

## Recursive EM

Cappé–Moulines online EM keeps running expected sufficient statistics with step `g_t = t^{-\kappa}`
(`\kappa = 0.6` by default) and re-estimates closed-form components after a burn-in (ADR-0026):

$$
\rho_t(j) = \sum_i \phi_t(i \mid j)\,\bigl[(1 - g_t)\,\rho_{t-1}(i) + g_t\, s(i, j, y_t)\bigr], \qquad
S_t = \sum_j \alpha_t(j)\,\rho_t(j).
$$

## Symbols and code names

| Math | Code |
|---|---|
| `\log\alpha_t` | `OnlineState.log_alpha` |
| filter step | `online.filter.ExpandedOnlineFilter.update` (`OnlineFilter`) |
| lag `L`, ring buffer | `online.lag`, `online.buffer.RingBuffer` |
| `P(z_{t-L} \mid y_{1:t})` | `smoothed_at`, `OnlineSession.push` -> `smoothed_lag` |
| alert rules | `online.alerts`, `AlertEvent` |
| `\kappa`, `S_t` | `online.em.kappa`, `online.em.OnlineEM` |
