# Changelog

## [0.5.0] - unreleased

Every specification reads a `Table` through named roles, `fit(&data)`, and keeps its slice and bound-data forms under `engine`. Setters take the names of the workspace's one vocabulary. A fit that did not converge is refused with the fit inside, `FitError::Refused`, unless its `policy` accepts it. Errors carry core's `Concept` codes, results keep their fields private behind accessors, and the prelude holds core's prelude and the crate's own types.

To upgrade, put the data in a `Table` (`Table::builder().col("name", values)`), set the columns and options with the specification's setters, and call `fit(&data)`; code that passes slices calls the same names under `engine`. Where a fit came back with a convergence flag, match `FitError::Refused` to read it, or accept it ahead with `policy(FitPolicy::strict().accept_non_convergence())`. Compare error codes with `Concept` values rather than strings, and read results through their accessors.

- Every estimator is a specification on a table: `Aipw::new(estimand, family)`, `Ipw`, `Gps`, `Cbps`, `EntropyBalance`, `Tmle`, `TmleSurvival`, `GFormula`, the IV estimators and the mediation estimators.
- Nuisance models take `nuisance_policy`; `ResponseWeighting` takes `policy` and `nuisance_policy` and is refused with its weights inside.
- `balance` and `missing` are `balancing` and `missing_data`. `EfficientOptions::new` takes the outcome family, Gaussian or binomial.
- Re-exports the design module of epistat-linalg in place of its `Factor`, and `SandwichType` and `Vcov`, which the IV specifications take.
- The covariates of the mediation estimators and `TmleSurvival`, and the endogenous regressors and instruments of the IV estimators, code each factor and bool against its reference level, as R's formulas do with an intercept: a bool covariate is one column, not a pair aliased with the models' intercept.
- `GFormula` reads bool baseline, time-varying and outcome columns as 0 and 1.
- `GFormula` regimes take dynamic rules, `RegimeAction::Dynamic` with a `RegimeValue` for where a condition on the history holds and where it does not, as gfoRmula's dynamic interventions.
- `CrossFit::new(folds, family)`, cross-fitted predictions from a table with the learners given to `fit`; its `CrossFitFit::input()` and `fold()` feed `Aipw::fit_predictions`, `Tmle::fit_predictions` and `Tmle::fit_cross_validated`. `cross_fit` stays in `engine` for designs built by hand.
- `Gcomputation::by(column)` standardises within each level of a column as well, from the one outcome model, with the influence-function standard errors of the overall means (`stdGlm` with `subsetnew` per level); `GcomputationFit::subgroups()`.
- `TmleSurvival::new(horizon_index)`: the interval form is the setter `interval`, read by the table door, which refuses a specification without it.
- Results move in the last bits, because the crate's maths goes through epistat-kernels, which gives the same bits on every platform.

## [0.1.0] - unreleased

First release of `epistat-causal`: augmented inverse probability weighting, targeted maximum likelihood estimation, entropy balancing, the covariate balancing propensity score and the parametric g-formula, with variances that do not depend on the number of threads.

### Added

- The feature `parallel`, on by default, which passes `parallel` on to the epistat crates this one builds on. Without it faer runs on one thread.
- `aipw`: augmented inverse probability weighting for binary and continuous outcomes, for the ATE, ATT and ATC as a difference and a ratio of treatment-specific means. `AipwOptions` takes the estimand, the level and a propensity truncation as `ProbabilityBounds`, the bounds type of `epistat-stats`, re-exported here. The core takes predictions of the outcome and propensity models, and a wrapper fits logistic or generalised linear models and gives the variance that accounts for their estimation.
- `tmle`: targeted maximum likelihood estimation for binary and bounded continuous outcomes as the `tmle` package does it, with logistic fluctuation for the ATE and the one-step estimator for the ATT and ATC. `tmle::survival` estimates the risk by a time with right censoring in discrete time, with iterated logistic fluctuation of the hazards of each arm.
- `balance`: entropy balancing, which matches the means (and with `balance_columns` the higher moments and products) of the target group exactly, and CBPS, just or over identified with a fixed or continuously updated weighting matrix. Both give outcome means, their difference or a weighted regression, with the variance of the stacked estimating equations, valid with clusters.
- `gformula`: the parametric g-formula for time-varying treatments and confounders on person-period data, as `gfoRmula::gformula`, with logistic and linear covariate models, lags, cumulative averages, interactions and restrictions, survival outcomes with a competing event or a binary or continuous outcome at the end of follow-up, and static, scheduled, threshold and dynamic strategies. It gives risks or means, their ratios and differences, Monte Carlo standard errors and a bootstrap over persons. Every strategy is simulated from the same per-person draws. `PersonPeriods` takes the data keyed by `Panel`, and `GFormulaOptions::new(seed)` has no default seed.
- Estimators of a contrast return the two means, their difference and ratio as `Contrast`, and the influence functions of both means on the per-unit scale as `Influence`. Standard errors are those of `Influence::variance` under the cluster rule of each estimator's R reference: AIPW, the balancing weights and the survival TMLE use the `n` divisor without clusters and `G / (G - 1)` with `G` clusters, and TMLE uses `tmle`'s `n - 1` divisor. With fewer than two clusters the standard error, interval and p-value are `None`.
- `Error` with `Classify` and stable `causal.*` codes, and a `Model` enum that names the model that failed. Weights, clusters, `Level`, `Estimand` and `Bootstrap` are the shared types of the epistat crates. Results do not depend on the number of threads.
- CBPS's two-step estimator fixes its weighting matrix where `CbpsOptions::start` says: `TwoStepStart::Package`, the default, at the logistic fit scaled by the factor in `[0.8, 1.1]` that minimises the continuously updated objective, as `CBPS::CBPS` does, or `TwoStepStart::Logistic` at the polished logistic fit. `Cbps` reports the factor (`start_scale`), `J` with the fixed matrix (`objective_fixed`, also when just identified) and the change in the linear predictors that one more Newton step would make (`newton_step`). This is the one CBPS of the workspace: `epistat-matching`'s propensity scores call it.
- Not included: continuous and multi-valued treatments, non-parametric CBPS, categorical and truncated covariates in the g-formula, restrictions on its outcome model and hazard ratios.
- Each error variant's documentation starts with its code, such as `causal.no_rows`, and a test checks that every code is named.
- `aipw_glm` and `tmle_survival_glm` refuse data without persons with `InputError::Empty` for `treatment`, as `aipw` and `tmle_survival` do, before any model is fitted.
- `epistat_causal::prelude`, a compiled example of `aipw_glm` and a "From R" table in the crate documentation, and a README example that is compiled as a doctest.
- The types of other epistat crates and of faer that the public signatures name are re-exported from the crate root, wrapped errors under a crate-named alias such as `GlmError`, so a caller needs no second dependency to use them.
- The periods of the g-formula are `u32`: `Term::PeriodIs`, the lags of `Term::Lag` and `Term::LaggedCumulativeAverage`, `Rule::periods` and `History::period`. `History::value`, `current`, `lag`, `cumulative_average` and `lagged_cumulative_average` return `Option<f64>`, `None` for a value not yet simulated or a later period, and a simulated course's probabilities and values are `None` before the end of an outcome measured at the end. A restriction or dynamic rule reads `h.current(v).is_some_and(|x| x > 0.5)` where it compared a NaN. Data with more than `u32::MAX` periods are refused.
- `tmle_survival` with fewer than two clusters no longer fails with `Error::Invalid`: its standard errors are `None`, as in the other estimators, and the stopping rule of its targeting takes each person as a cluster, as survtmle does.
- `AipwOptions::clamp_predictions` and `TmleOptions::clamp_predictions`, off by default: a given prediction of a binary outcome outside `[0, 1]` is moved to the nearer bound and counted in `Aipw::n_clamped` and `Tmle::n_clamped`, where it is otherwise refused.

### Results

No released result changes.
