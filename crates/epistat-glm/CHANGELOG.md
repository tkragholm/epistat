# Changelog

## [0.5.0] - unreleased

Every specification reads a `Table` through named roles, `fit(&data)`, and keeps its slice and bound-data forms under `engine`. Setters take the names of the workspace's one vocabulary. A fit that did not converge is refused with the fit inside, `FitError::Refused`, unless its `policy` accepts it. Errors carry core's `Concept` codes, results keep their fields private behind accessors, and the prelude holds core's prelude and the crate's own types.

To upgrade, put the data in a `Table` (`Table::builder().col("name", values)`), set the columns and options with the specification's setters, and call `fit(&data)`; code that passes slices calls the same names under `engine`. Where a fit came back with a convergence flag, match `FitError::Refused` to read it, or accept it ahead with `policy(FitPolicy::strict().accept_non_convergence())`. Compare error codes with `Concept` values rather than strings, and read results through their accessors.

- `Glm::binomial(Link::Logit)` and the other families, `NegBin`, `Gee`, `Ordinal`, `Multinom`, `ElasticNet`, `Feols`, `Within`, `ConditionalPoisson`, `QuantReg`, `Firth`, `Hurdle`, `ZeroInfl` and the tests are specifications.
- `vcov(Vcov)` replaces `robust` and `sandwich`; `exposure` adds the log of a column as offset; Gee's `wave` is `period`.
- A multinomial fit's long table has a `level` column; its coefficient names stay `class:column`.
- `ResponseModel::fit` takes a `FitPolicy` and is refused with the model inside. `Influence` is `InfluenceMeasures`.
- Separation is checked for the log-link count families as well as the binomial: Poisson, quasi-Poisson, negative binomial, Tweedie with power in $[1, 2)$, and the count parts of `Hurdle` and `ZeroInfl`. A separated fit is refused as `fit.separation`, with the fit inside, unless `FitPolicy::accept_separation()` accepts it. A converged fit whose estimates bound the separating directions away is passed without the linear programme, so the check costs about 1% of a fit of 2,500 rows and 501 columns. A ridge fit is checked only for an intercept at the bound, since the penalty keeps every other coefficient finite.
- `Glm::separation(&data)` checks a table for separation before a fit, as `detectseparation`; `separation_data` is its engine form.
- The `GlmFit` methods that took a `GlmData` take the fit's table: `sandwich`, `robust_coefficients`, `robust_coefficients_with`, `glance_with`, `wald_test`, `linear_hypothesis`, `linear_combinations`, `goodness_of_fit`, `pearson_chi_square`, `hosmer_lemeshow` and `wild_bootstrap`, with the covariance chosen by `Vcov` and the clusters and sandwich form from the specification. The forms on a `GlmData` are the same names with `_data`. `GlmFit::on_table` calls any engine method on the fit's table.
- `FirthFit::likelihood_ratio_test`, `profile_interval`, `profile_intervals`, `flic` and `flac` take the fit's table and coefficient names; the forms on a `GlmData` end in `_data`, and `FirthFit::on_table` binds a table as the fit did.
- `GlmFit::robust_covariance` is the sandwich formed at the fit. The coefficients as numbers are `estimates()`, the workspace's name; `coefficients()` is the table, from `Tidy`.
- `Hurdle` and `ZeroInfl` take `exposure`, the log of a column as offset of the count part.
- `propensity::WeightSummary` is `epistat_stats::weighted::WeightSummary`, whose `effective_sample_size` is an `Option`.
- Results move in the last bits, because the crate's maths goes through epistat-kernels, which gives the same bits on every platform.

## [0.3.0] - unreleased

Models take their data as one checked value instead of five loose arguments, errors are one type with stable codes, and covariances are `Covariance` values. The crate adds negative binomial and quasi families, sandwich covariances, GEE, ordinal regression, attributable fractions, models fitted to rows formed block by block, and fixed-effects least squares.

### Breaking changes

- `AfOptions`, `Glm`, `Gee`, `NegBin`, `ElasticNet`, `Absorb`, `Ordinal`, `Multinom` and `Feols` have a hidden field, so a literal ends in `..Default::default()` or `..Glm::new(family, link)` and the like; a new option is then not a breaking change.
- `GlmError`, `ElasticNetError` and `MultinomError` are replaced by `epistat_glm::Error`, a non-exhaustive enum. Its variants include `Input` (wrapping `epistat_core::InputError`), `Response { row, value }`, `NotConverged`, `Aliased { column }`, `Singular`, `Separation`, `StepHalving`, `NoValidStart`, `ConstantResponse` and `Solve`. Match on `Error` or read `code()` through `epistat_core::Classify`.
- `Glm::fit(&data)`, `ElasticNet::fit(&data)` and `Multinom::fit(&data)` take a `GlmData` or `MultinomData`, built with `GlmData::builder(x, y).case_weights(CaseWeights::new(w)?).offset(o).start(s).build()?`. The five-argument forms are `fit_slices`, deprecated.
- Penalty factors of the elastic net are the field `ElasticNet::penalty_factor`, an `Option<Vec<f64>>`, and no longer an argument of `fit`. `ElasticNet` is no longer `Copy`.
- The elastic net's defaults are glmnet's. `ElasticNet::scaling` defaults to `ResponseScaling::Glmnet`, which divides the Gaussian ridge term by the weighted standard deviation of the response and refuses a constant response with `Error::ConstantResponse`. The new field `ElasticNet::penalty_scaling` defaults to `PenaltyFactors::Glmnet`, which rescales the penalty factors to sum to the number of columns other than an unpenalised constant column, as `glmnet` rescales `penalty.factor`; a factor of 0 stays 0. To keep the objective of 0.2, set `scaling: ResponseScaling::None` and `penalty_scaling: PenaltyFactors::AsGiven`. Binomial fits, and fits whose factors are all 1 or are 0 for the intercept and 1 elsewhere, are unchanged by the factors.
- `Fit::covariance` and `MultinomFit::covariance` are `epistat_core::Covariance`, in place of `Vec<Option<f64>>` and `Vec<f64>`. Use `covariance.get(i, j)` or `standard_errors()`.
- `MultinomFit::coefficient`, `row_probabilities` and `linear_predictor` return `Option`, and `standard_errors` returns `Vec<Option<f64>>`, with `None` where the value is undefined.
- `Link`, `Family`, `ResponseScaling`, `Fit`, `ElasticNetFit`, `MultinomFit`, `ParkTest` and `ClassicParkTest` are `#[non_exhaustive]`. A `match` on `Family` or `Link` needs a wildcard arm, and results are read, not built with a struct literal.
- `Family` has three new variants, `NegativeBinomial`, `QuasiPoisson` and `QuasiBinomial`.
- `Fit` has a new field `residual_df`.
- The crate depends on `epistat-core` and `epistat-inference`, and its minimum supported Rust version is 1.100, up from 1.85.
- `Glm::fit`, `Glm::fit_rows`, `Gee::fit` and the models built on them refuse a family with a link it does not take, `Error::Unsupported`: the logit, probit and complementary log-log links with the Poisson, quasi-Poisson, negative binomial, gamma and Tweedie families. `Family::supports` and `Family::canonical_link` give the table. A 0.2 caller that fitted such a pair gets an error in place of a fit.
- A nonzero `Glm::ridge`, which spares the first column as the intercept, refuses a design whose first column is not constant with the new `Error::NotIntercept` (`glm.not_intercept`).
- `FixedEffects::new` refuses a factor whose largest code is `absorb::MAX_CODES_PER_ROW` (4) times the input rows or more, and at least `absorb::MIN_CODE_LIMIT` (4,096), with `InputError::TooLarge`, where a raw identifier such as a personal number made it allocate a table as long as the code and abort. Code such identifiers with `epistat_core::Codes::from_labels` first.
- `GeeFit::covariance` is the model-based covariance, which was `naive_covariance`, and the robust one is `GeeFit::robust_covariance`, which was `covariance`, as `covariance` and `robust_covariance` mean in every other fit. `standard_errors()` stays robust. A reader of `covariance` now gets the naive covariance: rename it to `robust_covariance`.
- `Demeaned::columns`, a faer `Mat`, is private; `Demeaned::column(j)`, `n_columns` and `n_rows` read it without a copy, so no result field ties a caller to faer's version. A caller replaces `out.columns.col_as_slice(j)` by `out.column(j)`.
- `ParkTest::standard_error` and `ClassicParkTest::standard_error` are `se`, the name every result uses for a standard error. A 0.2 caller renames the field.
- `ordinal::BrantTest` holds its tests as `epistat_core::Test`, which `epistat_inference::wald::wald` now returns: `omnibus.statistic` and `p_value` are `Option`s and `df` is an `Option<f64>`.
- `feols::Ssc` has a hidden field, so a literal ends in `..Default::default()`; a new option is then not a breaking change.

### Added

- `Glm::halve_rising_deviance` adds a ridge's penalty to the deviances it compares, so it can be used with a ridge.
- `Glm::sufficient_decrease` halves a step that gives less than a share of the decrease in deviance its slope promises, Armijo's rule. A gamma model with an outcome many times its fitted mean in a rare level takes a step that is far too long and still lowers the deviance, and does not come back within the iterations. `fit::promised_decrease` and `fit::falls_short` are its parts.
- `fit::kept_columns`, the columns of a design that a fit without a ridge keeps, for a caller that refits one design under many weights.
- `park::modified_park_test_from` and `ParkStart`: the modified Park test from the fit without `ln μ`, for squared residuals on which the gamma fit from R's start diverges. Checked against R's fit from the same start (`tests/data/park_start.R`).
- The feature `parallel`, on by default, which turns on threads in `epistat-linalg` and `epistat-inference`. Without it faer runs on one thread, the results have the same bits and the crate builds for WebAssembly.
- `epistat_glm::prelude`, a compiled example and a "From R" table in the crate documentation, and a README example that is compiled as a doctest.
- `GlmData`, `GeeData`, `OrdinalData` and `MultinomData`, with builders, which check lengths, finiteness and weights once.
- `Glm::coefficient_tolerance`, by default `None`: when set, a fit converges only when the change of the coefficients, `fit::coefficient_change` under the column scales of `fit::column_scales`, is also below it. The default keeps R's rule on the deviance alone. The coefficient rule only extends the iteration: a fit whose deviance rule holds in its last iteration is converged after `max_iterations`. `fit::converges` is that rule, for fitters that take the steps on their own.
- `Glm::linear_predictor` and `Glm::predict`, `Fit::full_rank`, which returns the coefficients or an error when a column is aliased or the fit did not converge, and `Link::inverse_and_derivative`.
- `NegBin` and `NegBinFit`, the negative binomial model with an estimated or fixed `theta` (`ThetaRule`), and the quasi-Poisson and quasi-binomial families.
- `robust_covariance` and `SandwichType` (`Unadjusted`, `Hc1`, `Hc3`, `ClusterCount`, named by the factor computed, with a table against `sandwich::vcovHC`, `vcovCL` and Stata; `Hc0` and `Cr1` are deprecated constants for the first and last), sandwich covariances of a fit, and `risk_regression` with `RiskScale`, risk ratios by a Poisson model with a log link and risk differences by a binomial model with an identity link.
- `between_within`, the within-family estimator.
- `Gee`, `GeeFit`, `Correlation`, `Association` and `RobustVariance`, generalised estimating equations with four working correlations.
- `Ordinal`, `OrdinalFit` and `OrdinalLink`, ordinal regression with partial proportional odds, and `brant`, the Brant test.
- `attributable::attributable_logistic`, attributable fractions from logistic models, with `Design`, `IntervalScale` and `AfOptions`.
- `Glm::fit_rows`, `Rows`, `RowsFit` and `Block`, models fitted to rows formed block by block, with the same bits as `Glm::fit` on the matrix those rows make. `Block::cluster` holds `u32` codes, as `epistat_inference::Clusters` does.
- `Feols`, `FeolsFit`, `FixedEffects`, `Absorb`, `Demeaned` and `FixedEffectValues`, least squares with absorbed fixed effects solved by conjugate gradients, with the covariances of `Vcov`, `Ssc`, `KFixef` and `GDf`.
- `Tidy` for `Fit`: the coefficient table of `epistat_stats::coefficients` with the fit's column names, on the scale of its link (log odds, log risk, log rate or log mean ratios, so `exp()` gives the ratios), referred to t on the residual degrees of freedom when the dispersion is estimated, as `summary.glm`; and `glance` with the deviance, residual degrees of freedom, iterations and convergence. `Fit::glance_with(&data)` adds R's `logLik`, `AIC` and `BIC` for the Gaussian, binomial and Poisson families.
- `GlmDataBuilder::case_weights(CaseWeights)` and `GlmData::weight_kind`. `Glm::fit` counts frequency weights as repeated rows, so the residual degrees of freedom are `sum(w) - rank` and the dispersion, standard errors and likelihood are those of the expanded data; under sampling weights the fit's `covariance` is undefined, `Tidy` refuses a model-based table and defaults to the robust one, and `Fit::sandwich` gives the standard errors. `NegBin`, `ElasticNet` and `attributable_logistic` refuse the two new kinds with `Error::Unsupported`. `Fit::weight_kind` reports the kind.
- `case_weights(CaseWeights)` on the builders of `GeeData`, `OrdinalData` and `MultinomData`, for prior weights checked where they are built; their `build` refuses frequency and sampling weights with `Error::Unsupported`.
- `.names(&[..])` on the builders of `GlmData`, `GeeData`, `OrdinalData` and `MultinomData`, checked to be one per column and distinct, and `Fit::names`, `Fit::position` and `Fit::coefficient(name)`.
- `Fit::sandwich(&data, clusters, kind)` and `Fit::robust_coefficients`, the sandwich from the fit's own family and link, refusing data whose linear predictor or deviance differ from the fit's with the new `Error::OtherData` (`glm.other_data`); `robust_covariance` took the model and data again and checked only their lengths.
- `Fit::require_converged`, `Fit::model` and `Fit::n_used`; `Fit` is `#[must_use]` with a message naming `converged`.
- `Tidy` for `GeeFit` (robust by default, as `geeglm`), `NegBinFit` (AIC counting `theta`, as `glm.nb`), `OrdinalFit` (thresholds, coefficients and category-specific terms in the covariance's order), `MultinomFit` (terms `class:column`), `FeolsFit` (the iid covariance on `n - K` degrees of freedom) and `ElasticNetFit` (coefficients without standard errors). The fits keep the names of their data's columns.
- `require_converged` on `GeeFit`, `NegBinFit`, `OrdinalFit`, `MultinomFit`, `ElasticNetFit` and `RowsFit`, each `#[must_use]` with a message naming `converged`.
- `ElasticNet` implements `Default` (the Gaussian lasso without a penalty) for struct literals that name `lambda` and `alpha`, and `ElasticNet::lasso` and `ElasticNet::ridge` take one number each; `ElasticNet::new(family, lambda, alpha)`, whose two numbers swap without an error, is deprecated. Its documentation names the defaults that differ from glmnet: no standardisation, no response scaling, penalty factors not rescaled, `lambda` per observation.
- `Mat`, `MatRef` and `from_columns` re-exported from `epistat-linalg`, so a caller needs no other crate to build a design.
- `FeolsFit::residuals_by_row`, the residuals at the input rows with `None` where a row did not enter.
- `expit`, re-exported from `epistat_stats::logistic`.
- `Error`, which implements `Classify`.
- The types of other epistat crates and of faer that the public signatures name are re-exported from the crate root, wrapped errors under a crate-named alias such as `LinalgError`, so a caller needs no second dependency to use them.
- Each error variant's documentation starts with its code, such as `glm.separation`, and a test checks that every code is named.
- `Family::Tweedie { power: 2.0 }` accepts a response of 0, as `statmod::tweedie(var.power = 2)` does, with the unit deviance `2 ln(10 mu)` for a zero; `Family::Gamma` still refuses it. Above 2 a zero is still refused.
- `within::Within`, the weighted linear model with a fixed effect per cluster, or one common intercept, solved from the normal equations of the within-centred columns with aliased columns dropped, and the pairs cluster bootstrap of its coefficients from per-cluster sums of the normal equations' terms. Centring and point totals use fixed-point sums and the per-cluster sums are correctly rounded (`epistat_stats::sum::exact_by_group`), so neither the fit nor its replicates depend on row order.
- `Error::Sum`, a fixed-point sum that met a term or reached a total it cannot hold.
- `Fit::scores` and `Fit::bread`, the per-observation score contributions and the bread of a fit, as `sandwich::estfun` and `sandwich::bread`.
- `calibration`, with `hosmer_lemeshow`, `Fit::hosmer_lemeshow` and `calibration_line`: the Hosmer-Lemeshow test with its table of observed and expected events by group of risk, as `ResourceSelection::hoslem.test`, and the calibration intercept and slope of `rms::val.prob`.
- `Fit::add1` and `stepwise`, with `step` and `eliminate`: single-term additions as R's `add1`, selection by AIC, BIC or another penalty backward, forward or both ways as `step`, and backward elimination by p-value, for prediction and description.
- `wild`, the wild cluster bootstrap of a linear restriction `a'β = r` for few clusters, as `boottest` and `fwildclusterboot` compute it: `FeolsFit::wild_bootstrap` with absorbed fixed effects, nested in the clusters or not, and `Fit::wild_bootstrap` for least squares. The null is imposed or not, the weights are Rademacher, Webb, Mammen or normal, every pattern is used once when the Rademacher or Webb patterns are no more than the replicates, and the p-value is symmetric or equal-tailed, with the interval that inverts the test. Each replicate is five numbers from which the statistic at any `r` follows without a refit. Checked against refits in R of every pattern, with fixed effects as dummies, and against `fwildclusterboot` 0.14.3, whose bootstrap statistics agree to 1e-14. Its p-value counts only replicates beyond the observed statistic, so with every pattern used and the null imposed it is `2/2^G` below this one, which counts the pattern of ones and its negative.
- `selection_bootstrap::bootstrap_selection`, a caller's selection procedure rerun on bootstrap resamples, with how often each term is selected and the draws of a named coefficient.
- `design`, with `Design`, `indicators` and `Baseline`: a design of numeric columns, factors or set ids coded by indicators with a reference level, and interactions, with the column names and term labels of `model.matrix`.

### Deprecated

Deprecated items are removed in 0.4.0.

- `GlmError`, `ElasticNetError` and `MultinomError`, use `Error`.
- `Glm::fit_slices`, use `GlmData::builder` and `Glm::fit`.
- `ElasticNet::fit_slices`, use `GlmData::builder`, set `ElasticNet::penalty_factor` and call `ElasticNet::fit`.
- `Multinom::fit_slices`, use `MultinomData::builder` and `Multinom::fit`.
- `weights(&[f64])` on the builders of `GlmData`, `GeeData`, `OrdinalData` and `MultinomData`, use `case_weights(CaseWeights::new(w)?)`, which checks the weights once where they are built and refuses a column of zeros.
- `robust_covariance`, use `Fit::sandwich`, which takes the model from the fit and checks that the data are those it was fitted to.
- `SandwichType::Hc0` and `SandwichType::Cr1`, use `SandwichType::Unadjusted` and `SandwichType::ClusterCount`.
- `ElasticNet::new(family, lambda, alpha)`, whose two numbers swap without an error, use a struct literal that names `lambda` and `alpha` with `..ElasticNet::default()`, or `ElasticNet::lasso` or `ElasticNet::ridge`. The controls are the same.
- Deprecated items are hidden from the documentation, and each deprecation note names the release that removes the item, 0.4.0.

### Results

Sums in the attributable fractions, the Park tests, ordinal regression, the tidy tables, the rank screen, the absorbed-effects solver and the `Feols` influence function run over eight fixed lanes, so those results move in the last bits: attributable fractions by up to 12 units in the last place, and absorbed-effects fits by about 2e-10 relative. A sparse two-way `Absorb` on the test design takes 160 conjugate-gradient iterations where it took 151. The elastic net's results change through the new defaults listed under Breaking changes, and a Tweedie fit with power 2 now accepts a zero response. The test for aliased columns in `Glm::fit` is now settled from the Cholesky factor of the first information matrix where a derived bound allows it, and falls back to the earlier Gram-Schmidt test near the tolerance. It makes the same decisions, and the coefficients do not change.

`Glm::fit` and the fits built on it move in the last bits, because the links' exponentials and the deviances' logarithms are those of `epistat_kernels::math`: on the test fits the coefficients move by about 1e-15 relative. The negative binomial's theta moves in the last bits as well, because its score and information are summed over fixed blocks of 4,096 rows, by at most 3e-14 relative on the benchmark.

## [0.2.0] - 2026-11-22

- Added the complementary log-log and probit links, checked against R's `glm`.
- Added the multinomial logit, which agrees with `nnet::multinom`.
- Added weights, links and refitting for propensity scores.
- The elastic net is fitted from weighted moments of the design when there are few columns, and the folds of the cross-validated fit run at the same time.

## [0.1.1] - 2026-11-19

- Added the elastic net, checked against `glmnet`, and the modified and classic Park tests.

## [0.1.0] - 2026-11-19

- First release: generalised linear models fitted by iteratively reweighted least squares as R's `glm.fit` does, with Tweedie families checked against `statmod`, and aliased columns reported as R does.
