# Segmentation and clustering metrics

<!-- Implements: FR-EV01, FR-EV02 -->

Both families compare a decoded regime path `q^{pred}_{1:T}` with reference labels `q^{true}_{1:T}`.

## Boundary metrics

The boundary set of a path is `B(q) = \{ t \ge 1 : q_t \ne q_{t-1} \}`. With a tolerance `\tau` a predicted boundary
`p` matches a true boundary `b` when `|p - b| \le \tau` (one-to-one matching, `count_matches`), and with `m` matches

$$
P = \frac{m}{|B(q^{pred})|}, \qquad R = \frac{m}{|B(q^{true})|}, \qquad F_1 = \frac{2PR}{P + R}.
$$

Both sets empty scores `(1, 1, 1)`. The Hausdorff distance between the boundary sets is

$$
d_H = \max\Bigl(\max_{p} \min_{b} |p - b|,\; \max_{b} \min_{p} |p - b|\Bigr),
$$

`0` if both are empty and `NaN` if exactly one is. The covering of the true segmentation by the predicted one is

$$
C = \frac{1}{T} \sum_{A \in \mathrm{segs}(q^{true})} |A| \, \max_{B \in \mathrm{segs}(q^{pred})} \frac{|A \cap B|}{|A \cup B|},
$$

where segments are runs by position. Per-sequence values are combined by the length-weighted mean.

## Partition metrics

The adjusted Rand index and the normalized mutual information (arithmetic-mean normalization) are invariant to
relabelling. `hamming_matched` is the accuracy after the optimal one-to-one matching of predicted to true ids
(Hungarian algorithm, vendored, ADR-0020); `confusion_matched` is the matched confusion matrix as fractions of the
steps.

## Symbols and code names

| Math | Code |
|---|---|
| `B(q)`, `\tau` | `boundaries`, `evaluation.boundary_tolerance` (default 5) |
| `P, R, F_1` | metrics `boundary_precision`, `boundary_recall`, `boundary_f1` |
| `d_H` | metric `hausdorff` |
| `C` | metric `covering` |
| ARI, NMI | metrics `ari`, `nmi` |
| matched accuracy, confusion | metrics `hamming_matched`, `confusion_matched`; `evaluation.metrics.matching.hungarian` |
