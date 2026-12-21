# ADR-0028: The MAP objective has no change-of-variables term

Status: accepted (audit ticket ST-66). Supersedes the objective formula of E5-T01 / concept §4.8 for point
estimators.

## Context

Every parameter is optimized in an unconstrained coordinate `u` with `theta = g(u)` (bijectors). E5-T01 defined
the MAP objective as

    J(u) = -loglik(theta) - log p(theta) - log|det dtheta/du|

and stated that its minimizer is the MAP estimate in `theta`. That is not so: the extra term turns `J` into the
negative log-density of `u`, whose mode is a different point and depends on the parametrization. With the shipped
bijectors the term is a hidden prior:

* `positive` (`softplus`): `log sigmoid(u)`, pulling every scale, rate and duration parameter upwards;
* `simplex_ref` (`softmax` with a reference category): `sum_k log p_k`, an implicit `Dirichlet(2, ..., 2)` on every
  jump row and on the initial distribution, also when the user configured no prior.

So MAP without priors (`mode: none` everywhere, `use_priors: true`) was not the MLE, a jump probability of 0 could
never be the optimum of a free row, and the same objective was reused by ECM blocks, the GEM Newton steps and the
point blocks of VB.

## Decision

* Point estimators (MAP, ECM, GEM, VB point blocks) minimize `J(u) = -loglik(theta(u)) - log p(theta(u))`. The
  minimizer `u*` maps to the mode of `p(theta | y)` for every bijector, because a mode is invariant under a
  bijection when the density is not transformed.
* The change-of-variables term stays available as `make_objective(..., log_det_jacobian=True)`; only the MCMC
  estimator uses it (NUTS samples `u`, so it needs the density of `u`).
* `Bijector.log_det_jac` and `ParamManager.log_det_jac` are unchanged (MCMC and the bijector tests use them).
* Whoever wants the old shrinkage must configure it as a visible prior (for example `DirichletPrior(alpha=2)` on
  the jump rows).

## Consequences

* MAP estimates change slightly for every default fit; the change shrinks with `T`. Fits that relied on the
  implicit Dirichlet(2) to keep jump rows away from 0 may now reach a boundary; a configured Dirichlet prior
  restores the old behaviour explicitly.
* `FitResult.objective` of MAP fits no longer contains `-log|J|`; it is comparable across bijectors.
* Golden fit values that depend on the MAP optimum were regenerated with the owner's approval (session of
  2026-12-21).
