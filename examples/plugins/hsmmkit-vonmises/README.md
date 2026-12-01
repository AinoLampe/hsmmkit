# hsmmkit-vonmises

A von Mises emission (angles in radians, circular data) as an `hsmmkit` plug-in: installing the package makes
`model.emission.family: vonmises` available; nothing in `hsmmkit` is patched.

```yaml
model:
  emission:
    family: vonmises
    params:
      mean:  {mode: free, init: [-1.0, 1.0]}   # location in radians, per regime
      kappa: {mode: free, init: [2.0, 4.0]}    # concentration, per regime
```

Observations are angles; `support` is `real` with the domain note that values are interpreted modulo
`2 pi` (the density is periodic). `scale_by_dt` is `False`. There is no `cdf` (pseudo-residuals are skipped
for this family) and no closed-form M-step (use `estimation.method: map`).

Run the contract suite of `hsmmkit.testing`: `pytest --pyargs hsmmkit_vonmises`.
