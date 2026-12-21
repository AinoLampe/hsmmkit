# Model selection and diagnostics

<!-- Implements: FR-EV03, FR-EV04, FR-EV05, FR-EV06 -->

## Information criteria

With `\ell` the maximized log-likelihood, `p` the number of free entries of `u` and `T` the number of observed
steps:

$$
\text{AIC} = 2p - 2\ell, \qquad \text{BIC} = p \log T - 2\ell, \qquad \text{ICL} = \text{BIC} + 2 H(\gamma)
$$

where `H(\gamma) = -\sum_t \sum_i \gamma_{t,i} \log \gamma_{t,i}` is the entropy of the smoothed posterior over the
regimes `i` (the phases of the expanded engine and the elapsed times of the explicit engine are summed out first:
they belong to the duration representation, not to the classification): ICL penalizes models whose regimes overlap,
and it is the same for both engines and for any phase count when the regime posterior is the same. All three are
computed by `decode` and by the `aic`, `bic`, `icl` backtest metrics (lower is better). The number of regimes and the phase counts `r_i` are
hyperparameters, chosen by these criteria and by the out-of-sample scores, not by gradient.

## Out-of-sample criteria

The per-horizon log score and CRPS of the walk-forward backtest are the primary selection criteria (see
[Evaluation](evaluation.md)); `hsmmkit compare` tabulates them for several configurations on one data
snapshot.

## Diagnostics emitted with every fit

| Diagnostic | Meaning | Automatic warning |
|---|---|---|
| `regime_occupancy` | mean smoothed probability per regime | a regime below 2 %: misspecified fixed parameters or too many states |
| `posterior_mean_duration`, `_ratio` | mean sojourn per regime on the Viterbi path (steps in the regime / completed sojourns; the right-censored last segment adds steps but no sojourn), and its ratio to the fitted untruncated mean sojourn (in steps) | `None` and a warning for a regime with fewer than 3 completed sojourns |
| `pit_hist`, `pit_ks_statistic`, `pit_ks_pvalue` | histogram and KS test of the one-step probability integral transform, uniform when calibrated | none (reported) |
| `ljung_box` | autocorrelation of the normal-score PIT residuals at lags 10 and 20 | none (reported) |
| `ordering_check`, `label_switching_risk` | the `sigma` ordering holds; risk if it does not and no identifiability guard is configured | none (reported) |
| `restart_dispersion` | absolute gap (nats) between the two best restart objectives | gap above 2 nats: likely multimodality (ADR-0029) |
| `timings` | wall time in total and per restart | none |

Hessian standard errors (`estimation.std_errors`, in `u`, mapped to `\theta` by the delta method) are separate
from the diagnostics; where the Hessian is not positive definite no standard errors are reported.

## Selection tools (E14)

**Splitters.** `sequence_kfold` holds out whole sequences (grouped K-fold over the sequence ids), `walk_forward`
re-uses the expanding-window schedule; both yield `(train, test)` index sets behind one `Splitter` interface, and
the cross-validated log score of a fold is the held-out log-likelihood `\log p(y_{test} \mid \hat\theta_{train})`.

**Grid.** `evaluation.grid` evaluates the cross product of `n_states`, `r`, emission and duration families and
estimators; cells are ranked by BIC, ties by the cross-validated score.

**Parametric bootstrap.** For a fit `\hat\theta` draw `R` datasets `y^{(r)} \sim p(\cdot \mid \hat\theta)`, refit each,
and report the sample standard deviation of the refitted parameters. For nested models `M_0 \subset M_1` the
likelihood-ratio statistic `\Lambda = 2(\ell_1 - \ell_0)` is compared with its bootstrap distribution under `M_0`:
`p = (1 + \#\{\Lambda^{(r)} \ge \Lambda\}) / (R + 1)`. The usual `\chi^2` limit does not hold for mixture-like
models (a regime that disappears is on the boundary of the parameter space), which is why the p-value is simulated.

**Pseudo-residuals.** With the one-step predictive distribution `F_t(y) = \sum_i P(z_t = i \mid y_{1:t-1}) F_{t,i}(y)`
the residuals `r_t = \Phi^{-1}(F_t(y_t))` are standard normal under a correct model; discrete data use the
randomized PIT `u_t = F_t(y_t - 1) + V_t (F_t(y_t) - F_t(y_t - 1))` with `V_t \sim U(0, 1)` i.i.d. (Dunn & Smyth 1996;
Brockwell 2007; seeded, ST-77, ADR-0030), which is exactly `U(0, 1)` at the true parameters (the mid-distribution
value `\tfrac12(F_t(y_t) + F_t(y_t - 1))` is under-dispersed and only returned for plots), a full-covariance Gaussian
uses the Rosenblatt transform, and a block product gets per-column marginal residuals. Shapiro-Wilk and Ljung-Box
tests summarize them; the fit report's PIT/KS diagnostic uses the same randomized PIT.

**Posterior predictive checks.** A statistic `T(y)` (`acf_abs`, `sojourn_mean`, `kurtosis`, or a registered one) is
compared with its distribution over datasets simulated from the fit; the p-value is the share of replicates at
least as extreme.

## Symbols and code names

| Math | Code |
|---|---|
| `\ell` | `FitResult.loglik` |
| `p` | `ParamManager.n_free` |
| `\gamma` | smoothed expanded posterior `(T, S)` (`Posterior`) |
| AIC, BIC, ICL | `engine.criteria.information_criteria`; exposed as `PosteriorResult.aic`, `.bic`, `.icl` (`inference.results`) |
| diagnostics | `hsmmkit.estimation.report.diagnose` |
| splitters | `selection.splitters`, registry kind `splitter` |
| grid | `selection.grid.run_grid`, `Project.compare_grid` |
| bootstrap | `selection.bootstrap.bootstrap_se`, `bootstrap_lrt` |
| residuals, PPC | `selection.pseudo_residuals.pseudo_residuals`, `selection.ppc.ppc` |
