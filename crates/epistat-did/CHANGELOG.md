# Changelog

## [0.5.0] - unreleased

Every specification reads a `Table` through named roles, `fit(&data)`, and keeps its slice and bound-data forms under `engine`. Setters take the names of the workspace's one vocabulary. A fit that did not converge is refused with the fit inside, `FitError::Refused`, unless its `policy` accepts it. Errors carry core's `Concept` codes, results keep their fields private behind accessors, and the prelude holds core's prelude and the crate's own types.

To upgrade, put the data in a `Table` (`Table::builder().col("name", values)`), set the columns and options with the specification's setters, and call `fit(&data)`; code that passes slices calls the same names under `engine`. Where a fit came back with a convergence flag, match `FitError::Refused` to read it, or accept it ahead with `policy(FitPolicy::strict().accept_non_convergence())`. Compare error codes with `Concept` values rather than strings, and read results through their accessors.

- `AttGt`, `TwoPeriod`, `Sunab`, `Etwfe`, `Imputation`, `TwoStage`, `Dcdh`, `TripleDid`, `SynthDid`, `ContDid`, `DidCc`, `MissingDid`, `Twfe` and `Bacon` read panels by `id` and `period` roles.
- A failed group-time cell is an error unless the specification accepts it.
- `TwoByTwo` reads the canonical 2x2 difference in means from a table, and `TwoPeriod::nuisance_fit` the panel's nuisance models, propensity scores among them.
- `AttGtFit::pretest` returns a `PretrendWald` that holds a core `Test`; `AttGtFit`, `PretrendWald` and `UnbalancedPanel` are in the prelude.
- `TwoPeriod::change` reads a panel given as one row per unit with its change in outcome, `drdid_panel`'s `y1 - y0`, in place of the id, period and outcome.
- `cohort_from_r` is at the crate root, beside the specifications whose first treated column it builds.
- `Folds` is `CrossFitting` and the imputation estimator's `Pretrends` is `PretrendPeriods`, so neither shares a name with another crate's type.
- Results move in the last bits, because the crate's maths goes through epistat-kernels, which gives the same bits on every platform.
- `FixedBaseline` estimates an event study as two-period contrasts of each event time against one baseline event time, on the units observed at both, from a table of one row per unit and event time. `FixedBaselineFit::curve` returns the contrasts as an `EventCurve`.
- The points and overall effect of an `Aggte` count the treated and comparison units behind them, `UnitCounts`, and `Aggte::curve` gives a dynamic summary as an `EventCurve` with one influence value per cluster.
- `EventCurve` holds event-time estimates with their joint `Influence`, and gives treated-count weighted window averages with multiplier-bootstrap simultaneous bands, cumulative sums to a horizon, the covariance of the curve, and the `EventStudy` relative to a reference that `epistat-honestdid` takes.
- `TermScreen` selects the covariates of a panel that vary in both arms and are linearly independent.
- `AttGt::fit_outcomes` and `FixedBaseline::fit_outcomes` fit several outcome columns of one panel, each with the bits of its own fit. The units, the design and the propensity score of a cell do not depend on the outcome and are computed once.
- The cells of `AttGt` on a panel run in parallel, and those of a cohort with the same units and covariates share their propensity score, as do the event times of `FixedBaseline`. Every result keeps its bits.
- A propensity logit that fails for another reason than a singular system or separation is `Error::PropensityFit`, or `FitFailure::Propensity` in a skipped cell of `AttGt`, not `Error::Singular`.
- The repeated cross-sections of `TwoPeriod` also keep the cause of a propensity logit that fails. The table of an `AttGtFit` without its influence function has the standard errors of its cells; it was an error.

## [0.1.0] - unreleased

First release of `epistat-did`, which continues `did_methods` (last release 0.2.0 on crates.io). Replace `did_methods` with `epistat-did` in `Cargo.toml`. The HonestDiD sensitivity analysis, which `did_methods` held in its `honest` module, is the separate crate `epistat-honestdid`.

### Added

- The feature `parallel`, on by default, which passes `parallel` on to the epistat crates this one builds on. Without it faer runs on one thread.
- `att_gt`: group-time average treatment effects ATT(g,t) for staggered adoption (Callaway and Sant'Anna) by outcome regression, inverse probability weighting or the doubly robust estimator, on panels and repeated cross-sections, with never-treated or not-yet-treated comparison groups, varying or universal base periods, anticipation and sampling weights, and aggregation by event time, cohort, calendar time or overall as `aggte` does. `AttGt::event_study` returns the event study that `epistat-honestdid` takes.
- `two_period::estimate`: the two-period doubly robust estimators of `DRDID` on a `TwoPeriodData` (panel or repeated cross-section), with `Estimator::{Improved, DoublyRobust, TraditionalDoublyRobust, InverseProbabilityWeighting, OutcomeRegression}`. `Improved` is the default. Every estimator's normal interval is at `level`.
- `did_cc::estimate`: compositional changes in repeated cross-sections (Sant'Anna and Xu), with cross-fitting. A propensity model that fails to fit is an error unless `DidCcOptions::propensity_fallback` is set, in which case the fallbacks used are listed in `DidCc::propensity_fallbacks`.
- `triple_did::estimate` for doubly robust triple differences, and `continuous::estimate` for the average causal response to a continuous treatment by a sieve estimator, with a polynomial or B-spline basis.
- The efficient ATT(g,t) that combines all baseline periods (Chen, Sant'Anna and Xie), with aggregations whose standard errors use the combined influence function.
- `dcdh::estimate`: the event-study estimator of de Chaisemartin and D'Haultfoeuille for treatments that switch on and off or take several values, as `did_multiplegt_dyn` of `DIDmultiplegtDYN`, with placebos, normalised effects, controls, strata, weights, clusters, joint tests, heterogeneity regressions and a bootstrap.
- `twfe` and `bacon`: static and event-study two-way fixed-effects regressions as `fixest` fits them, and the Goodman-Bacon decomposition as `bacondecomp::bacon`.
- `sunab`, `etwfe`, `imputation`, `two_stage` and `synthdid`: the interaction-weighted estimator of Sun and Abraham, Wooldridge's extended two-way fixed effects (linear, Poisson and logit), the imputation estimator of Borusyak, Jaravel and Spiess, the two-stage estimator of Gardner, and synthetic difference-in-differences with synthetic control.
- `missing::estimate` and `missing::from_predictions`: the two-period ATT with a missing pre-treatment outcome (Testa, Kennedy and Reimherr) on a validated `MissingData`, which holds the covariates and cluster codes. `MissingOptions` holds the missing-at-random assumption, the covariates of each nuisance model (`NuisanceModels`, every covariate by default), the cross-fitting folds, the propensity ceiling and the missingness floor. `missing::cross_fit_folds` gives the folds. `MissingAtt::influence` is an `Influence` keyed by row under `ClusterRule::NoSmallSample`.
- Inference by influence functions: analytic and cluster-robust standard errors, and multiplier-bootstrap simultaneous bands as `did::mboot`. `did_cluster_sums`, `did_standard_error` and `did_covariance` expose the cluster sums.
- `StaggeredPanel::cross_sections` builds repeated cross-sections without unit codes; the view records its design, `att_gt::estimate` reads it, and the estimators that follow units refuse it. `StaggeredPanel::key` and `unit` are `Option`.
- `att_gt::Inference` (`Analytic`, `Bootstrap`, `UniformBand`) in `AggteOptions::inference`. The points of a uniform band carry a simultaneous `Interval` with the band's critical value and no p-value; `AttGtBand::estimate` is such an `Estimate`.
- `AttGt::event_study` takes `EventStudyOptions { balance_e, min_e, max_e, weights }` and refuses a varying base period before aggregating, naming `BasePeriod::Universal`.
- `cohort::from_r` converts R's never-treated codes 0, `Inf` and `NA` to `None`. A cohort of 0 among positive periods is refused by `StaggeredPanel`.
- The data views take `CaseWeights` and their nullable columns as `impl Into<Col>`; the views hold those columns and are `Clone` rather than `Copy`.
- `Tidy` for `TwfeFit`, `SunabFit`, `EtwfeFit`, `Imputation`, `TwoStage`, `AttGt`, `Aggte`, `Dcdh`, `SynthDid` and `BaconDecomposition`. The tables of the estimands that carry their own intervals are normal and pointwise, on the covariance of their influence functions under `VarianceKind::Robust`; with a bootstrap or a uniform band the fit's own intervals stay the bootstrap's. `SynthDid`'s table is under `VarianceKind::Replicate`, the variance over its jackknife, placebo or bootstrap replicates, and refuses another kind.
- Every options struct has a hidden extensibility field: literals end in `..Default::default()`.
- `did_cc::CrossFitting::seed`, `missing::MissingFolds::CrossFit::seed` and `missing::cross_fit_folds` take a `Seed`.
- A table of the estimators in the crate documentation.
- `Error` with `Classify` and stable `did.*` codes. Confidence levels are `epistat_core::Level` and bootstraps are `epistat_core::Bootstrap`, with no default seed. Results do not depend on the number of threads.
- Each error variant's documentation starts with its code, such as `did.no_estimable_cells`, and a test checks that every code is named.
- `epistat_did::prelude`, a compiled example of ATT(g,t), its aggregation and its event study, and a "From R" table in the crate documentation, and a README example that is compiled as a doctest.
- The types of other epistat crates and of faer that the public signatures name are re-exported from the crate root, wrapped errors under a crate-named alias such as `GlmError`, so a caller needs no second dependency to use them.
- `DidCcTest::df`, the degrees of freedom of the Hausman statistic.
- `StaggeredPanelData`, a staggered panel that owns its columns, takes unit labels of any ordered type and rows in any order, gives the `StaggeredPanel` view with `view()`, and turns the unit codes of a result back into labels with `label(code)`.
- `AttGtOptions::efficient()`, the options the efficient ATT(g,t) takes on a panel, and a table in `att_gt::Estimator` of what each estimator fits on a panel and on repeated cross-sections.

### Deprecated

Deprecated items are removed in 0.2.0.

- `AttGtOptions::design`, use `StaggeredPanel::cross_sections`; `AggteOptions::bootstrap` and `AggteOptions::band`, use `AggteOptions::inference`. They give the same bits; setting both forms is refused.
- `att_missing_pre`, `att_missing_pre_from_predictions` and `missing_cross_fit_folds`, use `missing::estimate`, `missing::from_predictions` and `missing::cross_fit_folds`. They take the earlier `MissingPreData` and `MissingModels`, also deprecated, and give the same bits.
- Deprecated items are hidden from the documentation, and each deprecation note names the release that removes the item, 0.2.0.

### Results

- The improved two-period estimators (`Estimator::Improved`) form their interval with the normal quantile of the level asked for, as the other two-period estimators do, where they reported `att +- 1.96 se` labelled 95 per cent whatever the level, as `DRDID`'s `drdid_imp_panel` and `drdid_imp_rc` do. At 95 per cent each limit moves by `(1.96 - 1.959964) se`, about `3.6e-5 se`; at other levels the interval is the one asked for. Estimates and standard errors do not change.
- The Wald p-value of the pre-test of `att_gt` and the Hausman p-value of `did_cc` change by at most 9e-16 relative (8 units in the last place), because the chi-square tail in `epistat-stats` is computed by a new method.
- No computation uses fused multiply-add: each product is rounded before it is added, as R does. Results move in the last bits: in the tests by at most about 1e-15 of the largest value of each output (3e-13 for the continuous treatment's sieve), and by up to 4e-11 relative for values far below it.
- The logistic function of the propensity scores is `epistat_stats::logistic::expit`, which forms `exp(eta) / (1 + exp(eta))` below zero. Scores of negative linear predictors move in the last bits.
- Unclustered standard errors from an influence function are `Influence::variance` under `ClusterRule::NoSmallSample`, as R's `did` and `DRDID` form them. They move in the last bits, and an influence function of one unit has no standard error, where it had 0.
- Clustered standard errors and covariances are `Influence::variance_with` under `ClusterRule::NoSmallSample`, the rule of R's `did`, named at each call. `did_standard_error` returns `Option<f64>` and `did_covariance` a `Covariance`, `None` with fewer than two clusters; read `.get(i, j)` where the row-major `Vec<f64>` was indexed. Clustered standard errors move in the last bits; `did_cluster_sums` moves too, its mean now summed in eight lanes.
- The sandwich covariances of the Poisson and logit ETWFE and the HC0 standard errors of the doubly robust panel's outcome regression are formed by `epistat_inference::sandwich`; the ETWFE covariance is exactly symmetric and moves in the last bits.
- Every data view refuses more rows than `u32` numbers with `InputError::TooLarge`, repeated cross-sections without unit codes included, where a count above `u32::MAX` could panic inside an estimator. A local-linear outcome model of `did_cc` that cannot be fitted is `Error::NuisanceFit`, where it was `Error::Singular`.
- A propensity score whose iterations did not reach the maximum of its likelihood is refused: `Error::PropensityFit` from `two_period` and `triple_did`, and the skip reason `FitFailure::Propensity` (`fit.propensity`) in `att_gt`. On separated arms the Newton steps of R's `glm` can overshoot and stop, reported as converged, where the standard error can be of any size. A score that has not converged within `max_iterations` is refused too. `NuisanceFit::converged` and `Propensity::converged` are false for such a fit. Other estimates do not change.
- `AttGtOptions::overlap_design` chooses the covariates of the overlap check: every covariate, as `did` does and by default, or with `OverlapDesign::Fitted` those that the cell's fit keeps.
