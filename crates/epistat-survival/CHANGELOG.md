# Changelog

## [0.5.0] - unreleased

Every specification reads a `Table` through named roles, `fit(&data)`, and keeps its slice and bound-data forms under `engine`. Setters take the names of the workspace's one vocabulary. A fit that did not converge is refused with the fit inside, `FitError::Refused`, unless its `policy` accepts it. Errors carry core's `Concept` codes, results keep their fields private behind accessors, and the prelude holds core's prelude and the crate's own types.

To upgrade, put the data in a `Table` (`Table::builder().col("name", values)`), set the columns and options with the specification's setters, and call `fit(&data)`; code that passes slices calls the same names under `engine`. Where a fit came back with a convergence flag, match `FitError::Refused` to read it, or accept it ahead with `policy(FitPolicy::strict().accept_non_convergence())`. Compare error codes with `Concept` values rather than strings, and read results through their accessors.

- `Surv::right("time", "status")` names the outcome; `Cox`, `Survfit`, `FineGray`, `AalenJohansen`, `Multistate` and the other methods are specifications on it.
- New specifications: `CoxphResponse`, `CloneCensorWeight` and `Initiators`. Curves and tests read as core's `Curve` and `Test`.
- `Initiators::interaction` adds the follow-up time by the assigned treatment to the outcome model, R's `assigned_treatment:followup_time`, and `first_period` and `last_period` set the periods in which trials start, as `initiators` does.
- `InitiatorsFit::weight_summary` summarises the weights of the rows of the trials in the outcome model.
- `CloneCensorWeight::interaction` adds the follow-up time by each strategy's indicator to the outcome model, and `strategy_terms` gives each strategy's model of the deviation its own terms, for a term that is constant on one strategy's rows at risk.
- `IptwKm::fit_periods` reads several rows per person, such as one per person and month, with each row weighted by its person's propensity weight matched by `id` against the table of the persons; `censoring_model` and `censoring_terms` add censoring weights from a Kaplan-Meier curve of censoring in each group or a Cox model, with the variance that accounts for them.
- `Rsadd` takes a `level`; the excess hazard and event-dependent SCCS fits report theirs, and wrapped fits report the level of their Cox fit.
- `SplitTimes` and `Condense` refuse nulls and have no `missing` setter.
- `Multistate`'s curves end at the last follow-up time, as `survfit`'s and `Survfit`'s do, and `Multistate::rmean(horizon)` gives the restricted time in each state with its infinitesimal jackknife standard error, read with `MultistateFit::rmean()`.
- `SurvfitFit::at` gives `n.risk` as `summary(fit, times = )` does, the weight at risk at the first curve time at or after the horizon, and refuses a time after a group's last; `SurvfitFit::at_extended` reads there as `extend = TRUE`.
- The Cox tests (`CoxTests::wald`, `score`, `likelihood_ratio` and their robust forms) and `CoxZph::tests` and `global` are core `Test`s; `cox::ChiSquareTest` is gone. Read `statistic()`, `df()` and `p_value()` as options.
- `EstimatedCox`, the fit of `CoxphWeightit` and `CoxphResponse`, names its coefficients by the terms in `tidy()`, so `estimate("programme")` reads them.
- `Markov::new` takes the qualifying states as `StateCodes`, from plain integer literals such as `[1, 2]`, a vector, a slice or one code.
- `FlexParFit::predict_hazard(&new, horizon)` gives the hazard of a table-fitted flexible parametric model, the excess hazard for a fit with `bhazard`; `FlexparPredictOptions` implements `Default`.
- `CoxModelFit::has_baseline()` says whether a fit holds the baseline hazard a prediction at a horizon needs.
- `AipwSurvival`, the table form of `aipw_cox`: the event, propensity and censoring models named by column and fitted inside, giving an `AipwSurvivalFit` with the risks of each arm as a `Curve`. By default the standard errors of IPTW add the estimated propensity and censoring models, as `ate`'s `known.nuisance = FALSE` (`Nuisance::Estimated`), and `nuisance(Nuisance::Known)` gives `known.nuisance = TRUE`. Those of AIPTW are from the efficient influence function with the models fixed, as `known.nuisance = TRUE`. A nuisance model that does not converge fails the fit.
- `LexisRates`, a Poisson rate model on follow-up split at the breaks of named time scales (`Scale`), with an intercept, the terms and an indicator per band; `LexisRatesFit` has `Tidy`, `names()` and the engine `Rates` for `ci_exp`. Its coefficients and standard errors agree with `glm` on `survSplit` pieces.
- `Expected::hazards(&cohort)` gives the `ExpectedHazard` of a cohort table by the same column map, in the rate table's time unit.
- `ArmIncidence`, the cumulative incidence of two arms over the `Windows` of `epistat_inference::bootstrap::arms`, by column name: each window and horizon has an `IncidenceContrast` with the incidence, rows and events of each arm, the difference with its draws and its percentile interval. `fit_seeded` gives each window its own seed from its label. `Draw` serialises.
- `CaseMixContrast`, the table form of `case_mix`: the levels, the reference, the mix and the strata by column name.
- `StratumWeightContrast`, the difference in incidence of two arms with its interval under weights held fixed and under weights computed again in each replicate, by column name.
- `sccs::Pieces::to_table()` gives one row per piece with its person, times, events, age band, window of each exposure series (null outside), season and calendar period.
- `Rsadd` defaults to the tolerance `1e-12` and 100 iterations of `ExcessOptions::new`.
- The `rmap` setters of `RsSurv`, `Survexp`, `RsDiff`, `CmpRel` and `Rsadd` take pairs of string slices, `[("age", "age"), ("year", "year")]`, as `RmapEntry`.
- A Cox, Fine-Gray or conditional logistic fit whose likelihood is monotone in a column reports the estimates and standard errors of the other columns, as `coxph` and `clogit` do; the diverging column stays `None`, and predictions, residuals and `zph` of such a fit are refused, as is a case-cohort fit, whose variance comes from the residuals.
- A standard error that needs an undefined covariance of the coefficients, as the robust one of a Cox fit on a single cluster, is undefined. `CoxPrediction::se`, `TermsPrediction::se`, `RowCurve::se` and `PathCurve::se` hold an `Option` per value, a prediction from a table has null `se`, `lower` and `upper`, and `msfit` leaves the covariance entry `None`. An aliased coefficient still counts as 0.
- `CoxphWeightit`, `CoxphResponse` and a fit that drops rows refuse a table of more rows than `u32` codes can number.
- `weighting::WeightSummary` is `epistat_stats::weighted::WeightSummary`, whose `effective_sample_size` is an `Option`.
- A covariance that a fit does not have is `Error::Unsupported`. A `Flexpar` fit whose observed information is not positive definite has a table of its coefficients, without standard errors.
- A `Multistate` curve starts with the people under observation at its start, as `survfit`'s does, and someone first seen later enters then. `MultistateOptions::start_time` sets the start, `survfit`'s `start.time`, and `StayRecords::starters(time)` takes the place of `initial()`.
- `StayRecords::occupants` counts a person censored at a time in the state they were last seen in, and one first seen at a time in the state they are in then.
- `Stays::data` keeps a person who is seen only at the first time of all, who belongs to the distribution the curve starts from.
- Results move in the last bits, because the crate's maths goes through epistat-kernels, which gives the same bits on every platform.

## [0.4.0] - unreleased

This release moves the crate onto the shared types of the epistat crates (`Level`, `Bootstrap`, `Covariance`, `Influence`, `Estimand` and one typed `Error`), removes the entry points that 0.3.0 deprecated, and adds frailty, flexible parametric, relative survival, case-cohort, nested case-control, self-controlled case series, crossover and target trial emulation methods.

### Breaking changes

- `Error` has typed variants. `Error::Input(String)` is now `Error::Input(InputError)` for the shared checks, plus `Mismatch`, `OutOfRange`, `Missing`, `Options`, `Value`, `Order`, `Inconsistent`, `NoInformation`, `Fit` and `NotApplicable` for the other refusals, and `Internal`, `Unsupported`, `Undefined`, `Aliased`, `NotConverged` and `Singular` for failures of the computation. Match on the variants, or use `Classify::kind() == ErrorKind::Input` to test for bad input. The text of many messages changed where a check moved to `InputError`.
- Error kinds changed for some refusals. A risk score or inverse link that is not finite, and the three SCCS "information not positive definite" cases, are now `Undefined`. The residuals refusal for ties is `Unsupported`. A covariance entry that cannot be formed in the trial outcome models is `Undefined`, not an input error.
- `Lexis::n_intervals`, `Counting::complete_rows` and `RowWindows::get` return `Result`. Write `lexis.n_intervals(scale)?`.
- Result structs and public enums are `#[non_exhaustive]` (210 types). Literals of a result and matches without a wildcard arm no longer compile. Option, data-view and input types stay exhaustive.
- Seeds are given as `Bootstrap`. `aalen_johansen::bootstrap`, `multistate::bootstrap` and `markov::test` take `bootstrap: Bootstrap` instead of `&[u64]` seeds. Write `Bootstrap::new(replicates, Seed(seed))`; replicate `r` draws from `replicate_seed(seed, r)`. The result type `multistate::Bootstrap` is now `Replicates`.
- Confidence levels are `Level`. Fields `conf_level: f64`, `level: f64` and the `alpha` of the expected-hazard and flexible parametric predictions are now `level: Level`, for example `level: Level::confidence(0.95)`.
- Standard errors are named `se`. Fields `std_err`, `standard_error`, `standard_errors`, `robust_standard_errors` and `diagonal_standard_errors` are now `se`, `robust_se` and `diagonal_se`. The option flag `std_err` is `se`. The `std_` prefix of the variance results (`std_cif`, `std_cumhaz`, `std_event_free`, `std_time`, `std_rmean` and the like) is `se_`. The R names `se_fit`, `se_cumhaz` and `theta_se` are unchanged.
- Covariance matrices in results are `Covariance`, read with `get(i, j)` or `as_slice()` instead of index arithmetic. This covers the results of the Cox, Fine-Gray, case-cohort, flexible parametric, SCCS, relative survival, RMST, pseudo-value, recalibration, Yates and weighting modules, and `SurvregFit::variance`, `SurvregFit::robust_variance`, `CoxZph::variance` and `Survdiff::variance`, which are renamed `covariance` and `robust_covariance`. Values that are not finite read as `None`. Per-time blocks (`WeightedKm`, `Standardised`, `ProbTrans`, the `msreg` cumulative hazards) hold one `Covariance` per time, so `covariance[t].get(a, b)` replaces the pair layout.
- Iteration controls are `max_iterations: usize` and `tolerance: f64` in the options of `cox`, `fine_gray`, `clogit`, `msreg`, `casecohort` and `survreg`. `rel_tolerance` is `tolerance`, and iteration counts in results are `usize`.
- The offset is a column of `SurvData`, set with `SurvDataBuilder::offset` and read with `SurvData::offset`. The `offset` field of the Cox, residual, prediction, `tt`, cause-specific, standardisation, `msreg`, `survreg` and flexible parametric options is gone, and `init` is `start: Option<Vec<f64>>`.
- Options that borrowed per-row data own it. `ZphOptions`, `ExcessOptions`, `CaseCohortOptions`, `CalibrationOptions`, `YatesOptions`, `MsOptions`, `MsTerms`, `MsBaseline`, `FlexParOptions` and `Centring::Given` hold `Vec`s instead of slices, lose their lifetime and are `Clone` but no longer `Copy`.
- `clogit(&MatchedSets, x, &ClogitOptions)` takes the per-row columns in `MatchedSets`. `Collapse::Codes` is removed: collapse by the data's cluster or id. `reference_means(model, &Centring)` takes a `Centring`. `brier`, `null_brier` and `auc` take `&ScoreCensoring`.
- `weighting::km::estimate` and `weighting::cox::fit` take a `Weights` as their last argument, in place of an `Iptw` and subject. Use `Weights::known()`, `Weights::iptw(&iptw, subject)` and `Weights::with_censoring`.
- `weighting::iptw::Estimand` is removed and `IptwOptions::estimand` is `epistat_core::Estimand`. The enum is non-exhaustive, so a match needs a wildcard arm. `Ato` and `Atm` are refused.
- `fine_gray::Rows::event` is `FineGrayRows::status`. `Tmerge::tstart` and `Tmerge::tstop` are `start` and `stop`.
- The `influence` fields of the concordance, the AIPW and the prediction scores are `epistat_inference::Influence` on the per-unit scale, not `Vec<f64>` on the dfbeta scale. The values are n times the old ones for the concordance. Cluster them with `Clusters::per_row` or by position, since a person-coded `Clusters` is refused with `KeyMismatch`.
- `Error::Unsupported` and `Error::Undefined` are struct variants with `what` (the option, column or quantity) and `message`. An information or covariance that is not positive definite is `Error::NotPositiveDefinite { matrix, .. }` (code `survival.not_positive_definite`), and a parameter the data do not identify, such as a frailty variance with singleton clusters, is `Error::NotIdentified { what, .. }` (code `survival.not_identified`). Kinds and messages are unchanged.
- `weighting::trials::PersonPeriod`, `weighting::trials::ProtocolPanel` and `weighting::clone::CloneInput` take a `panel: epistat_core::Panel` in place of their `id: &[u64]` and `period: &[i64]` fields: write `panel: Panel::new(&unit, &period)?` with `u32` unit codes (`epistat_core::Codes::from_labels` turns ids into codes in sorted order). The order of the rows is checked by `Panel::new`. `TrialRows::id` is `unit: &[u32]`, `MsmInput::person` is `unit: &[u32]`, and `PersonCounts`, `bootstrap_trials` and `Cloned::ids` take and give `u32` units. Results do not change for codes in the order of the ids.
- `AipwSurvOptions::truncation` and `PooledOptions::truncation` are `Option<epistat_stats::weighted::ProbabilityBounds>`, built with `ProbabilityBounds::new(lower, upper)?`, in place of `Option<(f64, f64)>`.
- `lexis::rates::LinCi` and `ExpCi` have an `unestimable` field, and `Rates` has `separated` and `n_separated`; `n_used` no longer counts the pieces a separated column leaves out.
- `SurvregFit::loglik` and `loglik_null` are `log_likelihood` and `null_log_likelihood`, as in the Cox fit.
- `CoxModelFit` is read through methods (`coefficients`, `se`, `vcov`, `variance_used`, `log_likelihood`, `tests`, `n_events`, `converged`, `names` and the like) and its fields are private, so a fit passed back to `residuals`, `zph`, `anova` or a prediction is the one `cox::fit` returned. `FittedModel::new(fit, data, x)` builds a model for prediction and checks the data and design against the fit; its fields are private.
- The options structs have a hidden field, so a literal ends in `..Default::default()`; a new option is then not a breaking change. `CoxOptions`, `ClogitOptions`, `ResidualOptions`, `ScoreOptions`, `PseudoRegressionOptions`, `TtOptions` and the Cox prediction and baseline options are no longer `Copy`.
- `Error` and `IptwOptions` are no longer `Eq`.
- One stratum column no longer means four things. `survfit::estimate`, `aalen_johansen::estimate` and `aalen_johansen::variance` take the groups of their curves as a `groups: Option<&[u32]>` argument, and `rmst::rmst2`, `rmst2_adjusted` and `rmst2_regression` take an `arm: &[u32]`; each refuses data with a stratum column, which means the baseline strata of a regression. Fine-Gray reads the stratum column as censoring strata only under `CensoringStrata::ByStratum` in `FineGrayOptions::censoring_strata` and `RowsOptions::censoring_strata`, and refuses it under the default `CensoringStrata::Pooled`. `survdiff` refuses groups that are constant within every stratum, which is what giving the groups as strata produces.
- `pseudo::regression::fit(&PseudoData, &PseudoRegressionOptions)` takes a `PseudoData`, built from the design, the response and the clusters with `weights` and `offset` as builder methods, in place of seven positional arguments, and the start values are `PseudoRegressionOptions::start`. `relsurv::excess_hazard` takes its covariates as a design matrix in place of a slice of columns.
- `metrics::score::brier` takes its predictions as `Predictions::risk(m)` or `Predictions::event_free(m)`, so the scale travels with the matrix, and `ScoreOptions` has no `predicted` or `censoring` field. The `cause` of the score, calibration and recalibration options is an `Option` that may be left out only when the status has one event code; with several causes a call without it is an error.
- `weighting::pooled::fit` takes a `PooledEvent` (`Censoring` or `Treatment`) and `&PooledOptions` in place of the censoring indicator alone.
- `aalen_johansen::BootstrapOptions::new` takes the draw alone; the number of replicates comes from the `Bootstrap` passed to `bootstrap`.
- `lowlevel::advance` and `lowlevel::integrate` refuse slices of different lengths, an initial distribution of the wrong length and a horizon before the origin, where the 0.3.0 functions advanced the shorter slice, panicked or returned zeros.
- `sccs::Pieces` and `sccs::SemiparametricPieces` keep their columns private, read through methods of the same names (`pieces.start()`, `pieces.window()`, `semi.event_times()`), so pieces given to `data` and `design` are those `sccs::build` and `semiparametric_pieces` made. Add `()` to each field read.
- The dates of `crossover` and of `sccs::Calendar` are `epistat_core::Day` (re-exported as `epistat_survival::Day`), not day counts: the event days, observation periods, strata, exposure intervals, window starts and ends, the case events, candidates and controls of `sample_controls`, `StratumUnit::Fixed::origin`, and `Calendar::origin` and `Calendar::cuts`. Lengths, lags, steps and gaps stay whole days as `i64`. Convert a Unix day column with `Day::from_unix_column(&days)?` (or `from_sas_column`, `from_unix_column_i32` for Arrow's `Date32`) and back with `Day::to_unix_column`. A window that would reach beyond the days a `Day` holds is refused with `Error::OutOfRange`.
- `aalen_johansen::Curves::causes` and `AalenJohansenVariance::causes` are `Vec<u32>`, the type every `cause` of the options and of `aalen_johansen::bootstrap` has. Compare them with `u32` codes.
- Strata in results are the caller's codes, as in `WeightedKm`: `relsurv`'s `NetSurvival::stratum`, `ExpectedCurve::stratum` and `CrudeMortality::stratum` are the `u32` code (0 without strata), and `cox::predict::Curve::stratum` and `PathCurve::stratum` are `Option<u32>` codes (`None` without strata). Read a curve's times with `SurvCurves::times_of(row)` instead of indexing `strata` by the old position.
- `survreg::fit`, `SurvregFit::residuals` and `SurvregFit::dfbeta` take the data as `SurvData<'_, K>` for any `OutcomeKind`, so a call that names the type parameters adds one. `Outcome` has a second lifetime parameter and is `Copy`.

### Added

- `apc::apc_fit`, age-period-cohort models for rates from cells of events and person-time, as `Epi::apc.fit` with natural splines: the curvatures of period and cohort orthogonal to a linear trend under person-time, event or `y^2 / d` weights, the drift, the four joint parametrisations `ACP`, `APC`, `AdCP` and `AdPC` with reference points, Wald intervals for each curve, and the table of deviances of the age, age-drift, age-period, age-cohort and full models with their likelihood ratio tests.
- `CoxModel::ConditionalLogit`, the model of a `clogit::fit` result, whose coefficient table is on the log odds ratio scale, so that `tidy()` and `exp()` label the ratios OR where they said HR. No number changes.
- `MarkovTest::normalised_trace`, the trace over the square root of its variance at each landmark and state, `None` where the variance is not positive.
- `aalen_johansen::stratum_weight_bootstrap`, the Aalen-Johansen risk difference between two arms under the fractional random weight cluster bootstrap, with the design weights held fixed and with stratum weights recomputed from each replicate's draw, the stratum sums added exactly in fixed point.
- `multistate::Stays` and `Stays::data`, the named step from stays recorded one row per person and stay to the data of `multistate::estimate`, `multistate::bootstrap` and `markov::test`: a stay of zero length is joined to the stay before it, and a return in another state after a gap is bridged by a row of weight 0, so neither changes an estimate.
- `aalen_johansen::case_mix` estimates the exposure effect at each level of an axis at its own and a reference level's case mix, and splits the gap to the reference into a case-mix part and a part within groups, with every quantity on one shared cluster draw of `aalen_johansen::bootstrap`.
- `aalen_johansen::cell_risk_differences`, the Aalen-Johansen risk difference of each cell at each age with its horizon and the shared-draw bootstrap differences of `aalen_johansen::bootstrap`.
- `aalen_johansen::cell_incidences`, each arm's Aalen-Johansen incidence of each cell at each age with the cell's horizon and both arms' bootstrap draws, as `CellIncidence`. `cell_risk_differences` is its difference of the arms, with the same bits.
- The feature `parallel`, on by default, which passes `parallel` on to the epistat crates this one builds on. Without it faer runs on one thread.
- `frailty`: shared gamma frailty Cox models as `coxph(frailty(cluster, distribution = "gamma"))`, with the variance of theta from the profile score under Breslow ties, a confidence interval for theta, and `Theta::{Fixed, Profile}`.
- `flexpar`: flexible parametric survival models of Royston and Parmar on the log cumulative hazard, odds or normal scale, with an expected hazard and predictions. `FlexParFit::after_bfgs` says when Newton's method stopped without converging and the estimate came from a BFGS restart, and `null_log_likelihood` is `None` when the model without covariates does not converge.
- `relsurv` and `ratetable`: expected survival (Ederer I, Hakulinen), crude mortality, net survival, excess hazard models, and rate tables with expected counts.
- `casecohort`: the five case-cohort methods of `survival::cch`. `ncc`: nested case-control weights, the weighted Cox fit as `multipleNCC`, and absolute risk.
- `sccs`: the self-controlled case series with several exposures, seasons and calendar dates, event-dependent exposures, a sample size calculation and the semiparametric case series. `crossover`: case-crossover and case-time-control windows, stratified referents and control sampling.
- `aipw`: augmented inverse probability weighting of risk with censoring, as riskRegression's `ate`. Attributable fractions from logistic models and from standardised Cox risks in `standardise`.
- `weighting::trials` and `weighting::clone`: per-protocol weights, the marginal structural model of sequential trials with a competing event, weight limits, clone-censor-weight analysis with start windows, durations and dynamic starts, and a bootstrap over persons through `trials::bootstrap_trials`. `trials::fit_msm` takes `MsmRows::{Design, Trials, Clones}`.
- Weights for overlap, matching and optimal-subset estimands in `weighting::iptw`, and inverse probability weights for time-varying treatment.
- `WeightedKm::at`, `survival`, `risk`, `position_at`, `covariance_known_between` and `contrast`, which gives the risk difference and ratio with intervals. `NetSurvival::at` and `position_at`.
- `lowlevel`: `advance`, `integrate`, `float_codes` and checked helpers for callers who form their own sums. It is a supported API under the same versioning as the estimators.
- `gather` on the outputs that expand their input (`split`, `condense`, `lexis`, `fine_gray::rows`, `surv2`, `tmerge`, `clone_censor`, `crossover`, `sccs`), and `to_surv_buf` on those with start, stop and status.
- `clogit` and stratified Cox fits report the number of informative sets.
- `Error::Counted`, `Classify` for `Error` with stable `survival.*` codes, and re-exports of `Bootstrap`, `Covariance` and `Level` at the crate root.
- Each error variant's documentation starts with its code, such as `survival.not_converged`, and a test checks that every code is named.
- `epistat_survival::prelude`, a compiled example (a Cox hazard ratio, Kaplan-Meier curves by arm, Fine-Gray and Aalen-Johansen) and a "From R" table in the crate documentation, and a README example that is compiled as a doctest.
- The types of other epistat crates and of faer that the public signatures name are re-exported from the crate root, wrapped errors under a crate-named alias such as `GlmError`, so a caller needs no second dependency to use them.
- `multistate::OccupationEstimate::at(time)` and `OccupationVariance::se_at(time)`, the probability or standard error of each state after one time, in place of slicing the row-major vectors by `n_states`.

### Changed

- The Cox, Fine-Gray, frailty, SCCS, flexible parametric, relative survival and AIPW survival fits compute `exp`, `ln`, `exp_m1` and `ln_1p` over blocks of rows with `epistat_kernels::math`, which gives the same bits on every CPU and differs from the platform's library by a unit or two in the last place. Most fitted values move by less than 1e-12 relative. A frailty variance estimated by `Theta::Profile` or `Variance::Estimated` can move by up to its search tolerance, since the search may stop at another point within it: up to 2e-5 relative on the test fits at the default tolerance.
- `lexis::rates::fit_rates` finds the columns that are 0 on every piece with events and of one sign on the others, such as the indicator of a group without events. Their coefficients and every contrast with weight on them are `None`, with the reason in `Unestimable`, and the other coefficients are fitted on the pieces where those columns are 0, the limit `glm` approaches. Data without any event are an error. Fits without such a column are unchanged.
- `relsurv::excess_hazard` fixes an interval at the boundary of an excess hazard of 0 when the fit converges with the derivative of the log likelihood in that excess hazard at 0 not positive, and reports it in `at_bound`. Fits that collapsed towards 0 without reaching the old share-of-events rule were reported inside the boundary, with a coefficient near -26 to -34. Fits that do not reach the boundary are unchanged.
- Fine-Gray is fitted by a sweep over the event times, not on the expanded rows, so memory no longer grows with the weighted-row expansion. Under `CensoringStrata::ByStratum`, `fine_gray::fit`, `rows` and `risk_rows` use the stratum of the data as the censoring stratum (`crr`'s `cengroup`). `n_rows` and `n_used` count the rows of the data, as `cox::fit` does.
- Fine-Gray always reports a robust variance, clustered by the cluster column, else the id column, else by person, as `cmprsk::crr` and `coxph` on `finegray` rows with `cluster(id)` report it. The model-based variance stays in `se` and `covariance`. Exact ties have no robust variance.
- Large Cox strata (2^14 rows or more) are swept in parallel blocks of event times, and rows are prepared in parallel. Results are the same on 1, 3 and 8 threads.
- `aalen_johansen::case_mix` weights and estimates its cells in parallel, and numbers strata and clusters without hash maps or a sort of the stacked rows. Results are unchanged.
- The covariance of a pooled weighted Cox fit with truncated weights includes the derivative of the truncation limits.
- The logistic nuisance models (pooled censoring and treatment weights, AIPW propensity, trial and clone models) use `epistat_glm`'s inverse link, so a fitted probability of exactly 0 or 1 that was refused can now be bounded.
- The trial outcome models use `SandwichType::ClusterCount` from `epistat-glm`. Recalibration is fitted through `pseudo::regression::fit`, with `epistat_glm::Link` and `SandwichType` in place of the module's own `Link` and `Covariance`.
- `ProbTrans::probability_of` and `se_of` return `None` for an index out of range. Entry points that panicked on caller input (landmark grids, horizons, times and exposures that are not finite, short columns) return an error.
- Types that shared a name across modules carry the method as a prefix, for example `CoxPrediction`, `SurvregPrediction`, `MarkovOptions`, `MultistateOptions`, `SurvdiffOptions`, `OccupationEstimate`, `FineGrayRows`, `ExposureLevel`, `RoystonAdjustment`, `PseudoRegression` and `PseudoRegressionOptions`. The 0.3.0 names remain as deprecated aliases.
- The minimum supported Rust version is 1.100.
- `weighting::km::estimate` computes IPTW-only weights and general weights through separate cores. Where both apply they agree to rounding, at most 4e-16 relative in nine covariance entries of the test case.

### Deprecated

All of these are removed in 0.5.0.

- `aalen_johansen`: `VarianceOptions` (use `AalenJohansenVarianceOptions`), `Variance` (use `AalenJohansenVariance`), `advance` (use `lowlevel::advance`).
- `multistate`: `Options` (use `MultistateOptions`), `Estimate` (use `OccupationEstimate`), `Bootstrap` (use `Replicates`), `VarianceOptions` (use `OccupationVarianceOptions`), `Variance` (use `OccupationVariance`), `integrate` (use `lowlevel::integrate`).
- `markov`: `Options` (use `MarkovOptions`), `Test` (use `MarkovTest`).
- `cox::predict` and `cox::residuals`: `HazardType` (use `CoxHazardType`), `Variance` (use `CoxVariance`), `PredictType` (use `CoxPredictType`), `PredictOptions` (use `CoxPredictOptions`), `SurvfitOptions` (use `CoxSurvfitOptions`), `Prediction` (use `CoxPrediction`), `ResidualKind` (use `CoxResidualKind`).
- `survreg::predict`: `PredictType` (use `SurvregPredictType`), `PredictOptions` (use `SurvregPredictOptions`), `Prediction` (use `SurvregPrediction`), `ResidualKind` (use `SurvregResidualKind`).
- `fine_gray`: `Rows` (use `FineGrayRows`), `float_codes` (use `lowlevel::float_codes`).
- `pseudo` and `pseudo::regression`: `Link` (use `epistat_glm::Link`), `Method` (use `PseudoMethod`), `Covariance` (use `epistat_glm::robust::SandwichType`), `GeeOptions` (use `PseudoRegressionOptions`), `GeeFit` (use `PseudoRegression`), `PseudoRegression::standard_errors` (use `se`), `pseudo::ipcw::IpcwOptions` (use `PseudoIpcwOptions`).
- `metrics`: `score::Censoring` (use `ScoreCensoring`), `contrast::Contrast` (use `ScoreContrast`), `royston::Adjustment` (use `RoystonAdjustment`), `Recalibration::std_err_intercept` and `std_err_slope` (use `se_intercept` and `se_slope`).
- `standardise`: `Level` (use `ExposureLevel`), `Contrast` (use `StandardiseContrast`), `yates::Test` (use `YatesTest`). `rmst::Contrast` (use `RmstContrast`). `survdiff::Options` (use `SurvdiffOptions`).
- `weighting`: `estimated::Censoring` (use `OutcomeCensoring`), `estimated::Estimated` (use `Weights`), `cox::WeightedCox` (use `EstimatedCox`), `cox::fit_estimated` (use `cox::fit`), `km::estimate_estimated` and `km::estimate_known` (use `km::estimate`, with `Weights::known()` for known weights), `WeightedKm::standard_error` and `standard_error_known` (use `se` and `se_known`).
- `Tmerge::tstart` and `tstop` (use `start` and `stop`), `ProbTrans::std_err_of` (use `se_of`), the pair-index layout of the `msreg` cumulative hazard covariance (use `covariance[t].get(a, b)` or `covariance_of`).
- The entry points named after their R function, use the name of the method beside them, the same function: `pyears::pyears` (use `pyears::estimate`), `rmst::rmst2` (use `rmst::estimate`), `clogit::clogit` (use `clogit::fit`), `survcheck::survcheck` (use `survcheck::check`), `split::split` (use `split::expand`), `lexis::split_lexis` (use `lexis::expand`), `pseudo::pseudo` (use `pseudo::estimate`), `sccs::build_pieces` (use `sccs::build`), `ncc::fit_weighted` (use `ncc::fit`), `condense::condense` (use `condense::apply`), `standardise::standardise_cox` and `standardise_cause_specific` (use `standardise::cox` and `standardise::cause_specific`).
- `SurvDataBuilder::weight(&[f64])`: use `case_weights(CaseWeights::new(&weight)?)`, which checks the weights where they are made and refuses weights that are zero in every row. `CaseWeights` is re-exported at the crate root.
- Deprecated items are hidden from the documentation, and each deprecation note names the release that removes the item, 0.5.0.

### Removed

- The entry points that 0.3.0 deprecated. `cox::fit_cox`, `CoxDesign` and `cox_score_residuals`: use `cox::fit` and `cox::score_residuals` with a `SurvData` and `CoxOptions`. `cox::fit_cox_single_covariate`, `CoxData` and `CoxFit`: fit a one-column matrix with `cox::fit`. `fine_gray::fine_gray_fit`, `FineGrayData` and `FineGrayData::expand`: use `fine_gray::rows`, `risk_rows` and `fit`. `aalen_johansen::curves`, `ArmColumns` and `bootstrap_arm_incidence`: use `estimate` and `bootstrap` with a `SurvData`. `markov::markov_test` and `Stays`: use `markov::test`. `multistate::state_occupation_curve`, `bootstrap_state_occupation`, `Intervals` and `Occupation`: use `multistate::estimate` and `bootstrap`.
- `weighting::iptw::Estimand`, replaced by `epistat_core::Estimand`.
- The per-row `Collapse::Codes`, and the `offset` and `init` fields of the options that now read them from `SurvData`.

### Fixed

- `relsurv::ExpectedHazard::hazard` at time 0 gives the hazard of the first piece; it was `None`, so a hazard at the origin needed a small positive time. `from_table` says why it refuses follow-up off the table where `RateTable::expected` counts it in `offtable`.
- `fine_gray` ignored the stratum of the data. It is now refused, or read as the censoring stratum under `CensoringStrata::ByStratum`.

### Results

- The p-values of the Wald, score and likelihood ratio tests of `cox::fit` and `fine_gray::fit`, and the boundary test and profile interval of theta in `frailty`, change by at most 2.1e-14 relative (on p-values near 1e-65; at most 6.6e-15 on p-values above 1e-6), because the chi-square tail and quantile in `epistat-stats` are computed by a new method.
- `cox::fit` and the fits built on it (`clogit`, stratified fits, `weighting::cox::fit`): a stratum of 2^14 rows or more is summed in blocks, so coefficients, covariances and log-likelihoods of fits of 2e4 to 2e5 rows change by 4 to 214 machine epsilons relative, at most about 5e-14. Fits with fewer rows per stratum are unchanged.
- `cox::fit` with many columns: the LDL' factorisation is a left-looking loop. In a test design with 18 columns the worst change is 1.4e-15 relative for the plain fit and 1.9e-13 for a fit with every option. Other pinned Cox, Fine-Gray and `survreg` fits do not change.
- `fine_gray::fit`: the sweep over event times changes coefficients and standard errors by at most 1.3e-14 relative. A fit on data with strata is refused unless `CensoringStrata::ByStratum` asks for them as censoring strata, which changes the result by more than rounding.
- `weighting::pooled::fit`: the covariance of the weighted Cox coefficients with truncated weights changes by up to 1.5 per cent on the test data, because the limits' derivative is included. Weights and coefficients are bit-identical on that path. The treatment weights' coefficients change by up to 9.4e-14 relative because of glm's inverse link.
- `concordance`: the returned influence values are n times the old values, since they are now on the per-unit scale. The variance and standard error are unchanged.
- The means, total weights and centrings that were plain sums are compensated sums from `epistat-stats`, and `WeightedKm`'s covariance takes its dot products from `stats::sum::lanes`. Cox and Fine-Gray fits, and those built on them (case-cohort, nested case-control, attributable fractions, AIPW, treatment weights, frailty), change in their last bits: at most 2.6e-12 relative on the test designs, 9.5e-13 on the Cox and Fine-Gray configurations the crate tests for register data, with no count, iteration or convergence flag changing. The case-cohort Lin-Ying and Borgan II variances change by at most 3.5e-16 relative.

## [0.3.0] - 2026-11-22

- Pseudo-observations by inverse probability of censoring weighting, pseudo-values of state occupation, time in state and transition hazards, and the regression of the restricted mean on covariates.
- Pooled censoring weights, weighted Cox and Kaplan-Meier fits with estimated weights, and prediction metrics with a Cox censoring model, calibration and contrasts.
- Greenwood variances, fixed horizons and several profiles in `msreg`.
- Cox predictions with each person's own offset, an offset in the cause-specific hazard, and Cox curve limits that follow the `survfit` formula.
- Unreleased entry points that took a `SurvData` replaced the deprecated slice-based ones for Cox, Fine-Gray, Aalen-Johansen, multistate and Markov.

## [0.2.3] - 2026-11-20

- The state occupation integral is public, and a decomposition by part.

## [0.2.2] - 2026-11-19

- Dependency update for `epistat-rng`.

## [0.2.1] - 2026-11-19

- Cox models are fitted on a design matrix, and the single-covariate fit is deprecated.

## [0.2.0] - 2026-11-19

- The caller gives restart seeds, and degenerate survival fits return `None`.

## [0.1.0] - 2026-11-19

- First release: Cox, Fine-Gray, Aalen-Johansen, multi-state models, Kaplan-Meier, survreg, `msreg`, concordance, `pyears`, `survdiff`, Lexis splitting and prediction metrics.
