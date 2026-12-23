# Batches of sequences

<!-- Implements: FR-SQ01, FR-SQ02, FR-SQ03, FR-SQ04, NFR-12 -->

`B` independent sequences are padded to length buckets and processed by one compiled program per `(B, T_{bucket})` shape (ADR-0021).

## Batches of sequences and initial-distribution groups

For $B$ independent sequences the objective is
$J(u) = -\sum_b \ell_b(\theta(u)) - \log p(\theta) - \log|\det J|$ (`BatchedEngine.loglik` sums
`batched_loglik`, E12-T01b). The pooled data-driven inits (`rolling_kmeans`) compute the rolling scale inside each
sequence, so a window never straddles a boundary, and count sojourn runs and jump transitions per sequence.

With `initial_state: free` the initial law is a free parameter `initial.logits` over the $S_1$ first-phase states
($S_1 - 1$ free coordinates per row).
`initial_groups: per_group` gives it one row per group, $\rho^{(g)}$, and sequence $b$ starts from the row of its
group; `FitResult.diagnostics["initial_groups"]` lists the group names (sorted, the order of
`SequenceBatch.group_names`) and `Project.score` maps a new batch's groups to rows, with the mean of the rows as
fallback (and a warning) for a group the fit has not seen. A `B = 1` batch without groups is fitted as the single
sequence it holds, so its `uparams` equal the single-sequence fit bit for bit.

## Batched engines (`hsmmkit.engine.batch`)

`batched_loglik`, `batched_forward_backward` and `batched_viterbi` run over a `PaddedBatch` (E12-T01a) by `jax.vmap`
of a per-sequence recursion: one compiled program per `(B_pad, T_bucket)` shape. Padded steps (`valid == False`)
have emission log-density 0 and an identity transition in the expanded engine (so `alpha` is constant on the
padding, `beta` is 0 and `logsumexp alpha_{T_max}` is the sequence's log-likelihood). In the explicit engine the
cumulative emission sums are constant on the padding and the right-censored final segment ends at the true length
`T_b` (`_Inputs.length`). Empty padding sequences contribute exactly 0. `BatchedPosterior.unpad()` returns one
`Posterior` per real sequence; `decode(fit, SequenceBatch)` returns one `PosteriorResult` per sequence.
The single-sequence engine methods are unchanged (no `B = 1` detour); the batched results equal them
(log-likelihood `<= 1e-10` relative, posteriors `<= 1e-12`). Not combined with duration-dependent jumps.

## Symbols and code names

| Math | Code |
|---|---|
| sequence `b`, length `T_b` | `SequenceBatch.sequences`, `lengths` |
| bucket `T_{bucket}` | `data.sequences.bucket_edges`, `PaddedBatch` |
| `\ell_b` | `engine.batch.batched_loglik` |
| initial group `\rho^{(g)}` | `model.initial_groups: per_group`, `initial.logits` |
