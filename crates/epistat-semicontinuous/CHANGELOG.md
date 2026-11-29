# Changelog

## [0.1.0] - unreleased

First release of `epistat-semicontinuous`, which continues `semicontinuous_models` (last release 0.9.0 on crates.io). Replace `semicontinuous_models` with `epistat-semicontinuous` in `Cargo.toml`. The entry points, options and error type are new.

### Added

- The feature `parallel`, on by default, which passes `parallel` on to the epistat crates this one builds on. Without it faer runs on one thread.
- `two_part::fit`, `two_part::bootstrap`, `percentile_intervals` and `summary`: the two-part model, a logit for any positive outcome and a gamma regression with log link for the positive ones, with case weights, ridge and elastic-net penalties and warm starts. The result holds each part as a `PartFit` with its coefficients, covariance, standard errors and dispersion, and a coefficient table through `Tidy`; `wald_intervals` of 0.x is gone, as the table gives the Wald intervals. Bootstrap draws are a `Matrix` with one row per replicate. Compact designs in `prepared`, a supported API, refit one design under many weight vectors for a fractional-random-weight bootstrap.
- `Variance` chooses the standard errors of every fit: `Auto` (the default: the sandwich when the data carry clusters or sampling weights, model-based otherwise), `ModelBased`, `Sandwich` or `None`. It replaces 0.x's `robust_se` and `compute_covariance`. Model-based tables use a t reference on the residual degrees of freedom, as `summary.glm` does.
- `Separation` chooses what a two-part fit does when the logit separates: `Refuse` (the default, `Error::Separation`) or `InterceptOnly`, the fallback 0.x took silently.
- `CostData` takes `CaseWeights`, so prior, frequency and sampling weights are told apart. A zero weight takes its row out of the fit.
- `tweedie::fit`: the Tweedie GLM with log link by quasi-likelihood, in agreement with R's `glm` and `statmod::tweedie`.
- `lognormal::fit`: log-normal regression with Duan's smearing retransformation, by weighted least squares with weighted smearing when the data carry weights. Its prediction is the mean of the positive outcome, `mean_positive`.
- `mtp::fit`: the marginalised two-part model for panels, fitted by MCMC with correlated subject effects.
- `compare::compare`, `cross_validate` and `select`: in-sample metrics, AIC and BIC, K-fold cross-validation and the Park test, over a `Candidate`. Each information criterion names its `Likelihood`. Folds keep a cluster whole by default (`FoldRule::Clusters`); `FoldRule::Rows` gives row folds. A Tweedie power that is not finite is refused with `Error::Input`.
- `ModelFitMetrics::r2` is `Option<f64>`, `None` where the outcome does not vary. The cross-validated `r2` is the mean over the folds where it is defined, as caret's `na.rm = TRUE`, and `None` when no fold has one; the other metrics average over every fold. `CrossValidation::constant_folds` and `ModelComparison::constant_folds` count the folds whose held-out outcome is constant. The ranking guard judges a score without `r2` by its RMSE being finite.
- `CostData` and `LongitudinalData`, checked views of the columns built with `CostData::builder(x, y)`. Bad input is `Error::Input(InputError)`.
- Each fit returns the model with its report. A relaxed ridge ladder for fits that fail is opt-in and reported, and an intercept-only logit is reported as `AllPositive`, `AllZero` or `Separable`. Undefined quantities (AIC, BIC, outcome shares, the Park test, MTP summaries) are `Option`.
- `Error` with `Classify` and stable `semicontinuous.*` codes. Intervals are `epistat_core::Interval` and levels are `Level`. `MtpOptions`, `CompareOptions` and `CrossValidationOptions` are built with `new(seed)`, with no default seed.
- Results do not depend on the number of threads. No computation uses fused multiply-add, as in the other epistat crates; between platforms the last bits can differ through libm and the vector instructions faer selects.
- Each error variant's documentation starts with its code, such as `semicontinuous.singular`, and a test checks that every code is named.
- `epistat_semicontinuous::prelude`, a compiled example of the two-part model and a "From R" table in the crate documentation, and a README example that is compiled as a doctest. `Model` is sealed: the three fitted models of the crate implement it.
- The types of other epistat crates and of faer that the public signatures name are re-exported from the crate root, wrapped errors under a crate-named alias such as `LinalgError`, so a caller needs no second dependency to use them.
- A converged fit whose covariance is undefined stands: when the information matrix at the estimate has no inverse, the two-part, Tweedie and log-normal fits return their coefficients with `covariance` `None` and every standard error `None`, as the `Variance` documentation states. The model-based covariance is not stabilised for this.
- A section of the crate documentation, "Settings of the earlier releases", with a compiled example that sets the variance, separation and fold choices of `semicontinuous_models` 0.x explicitly.

- The logit and gamma parts of the two-part model and the log-normal regression are fitted by `epistat_glm::Glm`: R's `glm.fit` iteration, step halving and convergence rule, on a design whose non-intercept columns are centred. Their model-based covariances are glm's, at the working weights of the last iteration as `summary.glm`, and their sandwiches glm's `Fit::sandwich` without a small-sample factor. The gamma part starts from the intercept-only model when it has no warm start. An aliased column has the coefficient 0, as in R's predictions, and the fit then has no covariance.
- `TwoPartOptions::tolerance` is glm's `epsilon` on the relative change of the deviance, default `1e-8`; `deviance_tolerance`, `max_step_halvings` and `min_weight` are gone, and `min_prevalence` bounds the intercept-only prevalence. `LogNormalOptions` loses `max_iterations`, `tolerance` and `l2_penalty_exclude_intercept`. Set the remaining fields with `..Default::default()`.
- No penalty touches the intercept: `Regularization::Ridge`, `ElasticNet` and `BayesianRidge` lose `exclude_intercept`, and a penalty on a design whose first column is not constant is refused with `Error::Unsupported`.
- An elastic-net two-part fit and an intercept-only logit part have no covariance, as glmnet reports none. The binomial elastic net is glm's `ElasticNet`; the gamma part's runs glm's iteration with Gaussian elastic-net steps.
- `Error::Glm` holds a refusal of epistat-glm, such as a response outside its family's support, and `GlmError` is re-exported.
- The Tweedie model is fitted by `epistat_glm::Glm` with `Family::Tweedie`, as the two-part model's parts are: R's `glm.fit` iteration and convergence rule on the centred design, from the intercept-only model when it has no warm start. A zero outcome at power 2 enters the deviance as in `statmod::tweedie`'s quasi-likelihood, `2 ln(10 mu)`, where 0.x took the deviance as infinite. `TweedieOptions::tolerance` is glm's `epsilon`, default `1e-8`; `min_weight` and `l2_penalty_exclude_intercept` are gone, and the ridge never touches the intercept. `TweedieScratch` is gone and `tweedie::fit` takes no scratch: drop the last argument. The Tweedie sandwich retries a failed factorisation with linalg's ridged LU, from `1e-10` growing tenfold eight times. The log-skew-normal likelihood of `mtp` takes `epistat_stats::dist::normal::log_cdf`, which is not floored at `ln(1e-12)`.
- The gamma and Tweedie fits, the two-part model's gamma part and the compact fits of `prepared` stop only when glm's coefficient rule holds as well as the deviance rule, both at `tolerance`: the largest change of a coefficient on the centred design, scaled by its column's weighted standard deviation, `max_j s_j |b_j - b_j,old| / (s_j |b_j| + 1)`, is below it. They end within about `tolerance` of their maximum, where the deviance rule alone stopped them about `sqrt(tolerance n)` standard errors short, and take a few more iterations. The logit and log-normal fits keep the deviance rule. A `tolerance` below about `1e-13` may not be reached in rounding and is then `Error::NotConverged`.
- `CounterfactualDesign::new(x, y, exposure_column, tolerance)` builds the exposed and unexposed designs from a design and an outcome; `build_counterfactual_input`, which read them through closures over the caller's rows, is gone. Build the design with `epistat_linalg::design::from_columns` or `Mat::from_fn` and pass it.
- `CostDataBuilder::names` names the columns of the design, and the coefficient tables of the two-part, Tweedie and log-normal fits use the names, `x0`, `x1`, ... without them. Names that are not one per column are refused with `InputError::Length`.

### Results

These results differ from `semicontinuous_models` 0.x.

The R-squared of an outcome that does not vary. `semicontinuous_models` reported it as 0 and averaged that 0 into the cross-validated R-squared, which pulled the mean toward 0 and could carry a fit that failed on the other folds past the ranking guard. A cross-validation with a constant held-out fold now has a different `r2` and can rank differently; one without such a fold gives the same bits.

The model-based covariance of the two-part model's gamma part is the inverse information times the Pearson dispersion, as R's `summary.glm` reports it. 0.x reported it at unit dispersion, so its standard errors grow by the square root of the dispersion.

The model comparison. The log-normal models the mean of the positive outcome, not the mean of every outcome, so it no longer enters the rankings of the models of the mean (`in_sample`, `cv_summary`, `cv_ranking`). It is scored on the positive rows and reported apart in `ModelComparison::lognormal`, and its criteria come from its own likelihood over those rows. Folds keep clusters whole when the data have them. A comparison that included the log-normal, or ran on clustered data, ranks differently from 0.x.

The weighted log-normal fit. 0.x refused weights there; the fit now uses them, with weighted smearing.

The warm start of `two_part::fit` is used on unweighted data. 0.x ignored it there and started cold, so a warm-started fit of unweighted data can differ from 0.x in the last bits and can take fewer iterations.

Fused multiply-add. 0.x rounded each product and sum once with `mul_add`; every product is now rounded before it is added, as in R, so every result differs from 0.x in its last bits.

The two-part and log-normal fits. The logit and log-normal converge by glm's rule on the deviance where 0.x stopped on the change of the coefficients, and the gamma and Tweedie fits by that rule and glm's coefficient rule at `1e-8`, where 0.x stopped at `1e-6`. Their estimates differ from 0.x at about 0.x's convergence tolerance, nearer the maximum, and their iteration counts differ. The logit's model-based covariance is that of `summary.glm`, at the working weights of the last iteration.
