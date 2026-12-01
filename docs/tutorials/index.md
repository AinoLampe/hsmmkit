# Tutorials

Two end-to-end workflows that use `hsmmkit` without any finance concept. Each is a percent-format Python script
(`# %%` cells, markdown cells as `# %% [markdown]` comments) that starts from a preset, runs on a CPU and
asserts its own key numbers, so it fails loudly when the library drifts. Run them with

```console
$ uv run nox -s tutorials            # both; about 10 minutes on a laptop CPU
$ python docs/tutorials/counts.py    # one
```

CI runs them nightly and on pull requests that touch `docs/tutorials/` or the presets. Figures are written to
the tutorial's temporary working directory and are not committed.

## Segmentation of labelled sessions (`docs/tutorials/segmentation.py`)

`presets write core/segmentation_gaussian_ltr` gives 3-dimensional sensor windows of 50 sessions with a
left-to-right structure of four regimes and 40 % of the labels. The tutorial uses the first 24 sessions cropped
to 250 steps and

1. fits the preset with **GEM** and **labels** (explicit gamma / geometric / nonparametric durations, full
   covariance Gaussians) on 20 sessions;
2. decodes four held-out sessions with **FFBS** paths (`samples=200`) and scores the segmentation: boundary F1
   within 5 steps, covering and the adjusted Rand index (all >= 0.8 asserted; the run reaches about 1.0);
3. draws the observations with regime shading, the segments with the boundary uncertainty strip and the regime
   probabilities (`hsmmkit.plot`);
4. cross-validates over whole sequences (`sequence_kfold`, 3 folds);
5. streams a held-out session through the online filter with fixed-lag smoothing and the regime-3 **alert** rule
   (the online filter needs the expanded engine, so this step refits the same left-to-right structure with
   negative-binomial sojourns).

## Counts and reliability (`docs/tutorials/counts.py`)

`presets write core/counts_poisson_hazard` simulates 30 units observed daily for 150 days: normal, degraded,
then failed (absorbing). The tutorial

1. fits the preset (Poisson counts per year of exposure, gamma sojourns, topology matrix with an absorbing last
   state, MAP) and checks that the event rates (1, 4 and 12 per day) are recovered within 15 %;
2. computes the **expected remaining duration** of a unit's current state from the elapsed-time posterior and the
   sojourn pmf, for the units still running at day 70;
3. computes mid-distribution **pseudo-residuals** (the explicit engine's one-step predictive regime distribution
   is used);
4. estimates **bootstrap standard errors** of the log-rates by parametric simulation from the explicit model.

## Finance tutorial

The tutorial for market regimes (providers, the trading clock, strategies) belongs to the documentation of the
finance application; the [case study](../guide/extending/case_study.md) shows how it is built on `hsmmkit`.
