# Several sequences

<!-- Implements: FR-SQ01, FR-SQ02, FR-SQ03, FR-SQ04 -->

Independent sequences (sessions, units, subjects) of different lengths form a `SequenceBatch`. Name the column
that identifies them in the source:

```yaml
data:
  source: {kind: parquet, path: data/windows.parquet, observation_columns: [x, y], sequence_column: session_id}
  sequences:
    group_by: null                 # optional column: the initial-distribution group of each sequence
    bucket_edges: [256, 512, 1024] # sequences are padded to the next edge
model:
  initial_state: free
  initial_groups: shared           # or per_group
```

`fit`, `decode`, `score` and `simulate` accept a batch; the log-likelihood is the sum over sequences, posteriors,
Viterbi paths and segments come back **per sequence with their original lengths** (`decode` returns a list of
`PosteriorResult`). Padding to length buckets bounds recompilation: one program per `(B, T_bucket)` shape, and the
padded steps change nothing (padding invariance to `10^-12`). `initial_groups: per_group` fits one initial
distribution per group; `Project.score` falls back to the mean of the groups, with a warning, for an unseen group.

Cross-validation over whole sequences is `evaluation.cv.splitter: sequence_kfold`
([model selection](model_selection.md)); the math is in [batches of sequences](../../math/batching.md).
