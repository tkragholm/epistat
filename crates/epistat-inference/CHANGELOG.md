# Changelog

## [0.5.0] - unreleased

Every specification reads a `Table` through named roles, `fit(&data)`, and keeps its slice and bound-data forms under `engine`. Setters take the names of the workspace's one vocabulary. A fit that did not converge is refused with the fit inside, `FitError::Refused`, unless its `policy` accepts it. Errors carry core's `Concept` codes, results keep their fields private behind accessors, and the prelude holds core's prelude and the crate's own types.

To upgrade, put the data in a `Table` (`Table::builder().col("name", values)`), set the columns and options with the specification's setters, and call `fit(&data)`; code that passes slices calls the same names under `engine`. Where a fit came back with a convergence flag, match `FitError::Refused` to read it, or accept it ahead with `policy(FitPolicy::strict().accept_non_convergence())`. Compare error codes with `Concept` values rather than strings, and read results through their accessors.

- `bootstrap::arms`: `ArmContrast` and `TwoPartContrast` compare two arms of a table over `Windows` of its rows by column name, with the rows, people and weight behind each arm. They are `Estimator`s with `Fitted` results: a contrast is found by `get` and its statistic, and weights are checked as their declared kind. A bootstrap needs a `cluster` or `independent_rows(true)`, and a null weight is refused unless `null_weight_as_zero(true)` or `missing` says what it does.
- `SandwichType` is the one small-sample sandwich choice; a test's reference distribution is core's `NullDistribution`.
- `Pooled` and `MultiTest` have private fields and print.
- `bootstrap::weighted::level_contrasts` gives the shares of the levels of a category from level codes, with the bits of `mean_contrasts` over one indicator column per level, without building the columns.
- `bootstrap::weighted::mean_contrasts` takes no `FixedPoint`: each arm's mean is the quotient of two correctly rounded sums, the computation `exact_mean_contrasts` had, which is removed. Points move by up to one unit in the last place; counts and draws are unchanged.
- `bootstrap::standardised::mean_differences` takes no `FixedPoint`: each arm's mean in a window is the quotient of two correctly rounded sums, and a pool's share-weighted mean uses correctly rounded sums where it used Neumaier's compensated sum. Points and draws move in the last places. An infinite value or weight, or a product that overflows, in a used row is `InputError::NotFinite`, where it was `Error::Sum`.

## [0.4.0] - unreleased

Confidence levels, bootstrap settings and errors now use the shared types of `epistat-core`. The crate adds influence functions with clustered variances, p-value adjustment, a contrast curve with simultaneous bands, and pooling of vectors and transformed estimates.

### Breaking changes

- `InferenceError` is replaced by `epistat_inference::Error`, a non-exhaustive enum with the variants `Input` (wrapping `epistat_core::InputError`), `NotFinite`, `NotSymmetric`, `Imputations`, `KeyMismatch` and `Solve`. The old `Empty`, `Length` and `NanReplicate` are now `Error::Input`, and `Alpha` is gone because `Level` checks its value. Match on `Error` or read `code()` through `epistat_core::Classify`.
- `bootstrap::multiplier(estimate, psi, bootstrap)` and `bootstrap::cluster_totals(columns, bootstrap)` take an `epistat_core::Bootstrap` in place of `replicates` and `seed`: write `Bootstrap::new(replicates, Seed(seed))`. `multiplier` refuses a non-finite `psi`.
- `interval::normal(estimate, se, level)` takes a `Level` and returns an `Interval`, not a `Result` of a pair. `percentile`, `trimmed_percentile` and `bias_corrected` take a `Level` where they took `alpha`, and return `Result<Interval, Error>`. Write `Level::alpha(0.05)?` for the old `0.05`.
- `Percentile` is `#[non_exhaustive]`.
- `simultaneous::sup_t_from_covariance(covariance, level, draws)` and `multiplier_bands(influence, clusters, level, bootstrap)` take a `Level` and a `Bootstrap`. `multiplier_bands` takes the influence functions as a faer `MatRef` with one row per cluster and one column per estimate, in place of `&[&[f64]]`. `MultiplierBands::at_least_pointwise` takes no argument and `MultiplierBands` has a new field `level`. `MultiplierBands` is `#[non_exhaustive]`. Both functions refuse non-finite input.
- `pooling::Pooled::interval(level)` takes a `Level` and returns an `Interval`. `Pooled` is `#[non_exhaustive]`.
- `wald::Wald` is `#[non_exhaustive]`.
- `Clusters` numbers clusters as `u32`, like the codes they come from: `Clusters::of` returns `&[u32]` in place of `&[usize]`. `from_labels_first_seen`, `from_sorted_labels`, `singletons` and the deprecated `from_labels` return `Result<Clusters, Error>` and refuse more than `u32::MAX` clusters with `InputError::TooLarge` (code `input.too_large`); add `?`. `from_codes`, `per_unit`, `per_row` and `for_keys` cannot exceed the limit and are unchanged.
- `epistat_linalg::SolveError` inside `Error::Solve` is now `epistat_linalg::Error`.
- The minimum supported Rust version is 1.100, up from 1.85. The crate depends on `epistat-core`, and on `epistat-linalg` 0.4, `epistat-rng` 0.2 and `epistat-stats` 0.3.
- `wald::wald` returns the shared `epistat_core::Test`, a chi-square test whose `df` is `Some(k as f64)` and whose `statistic` and `p_value` are `Option`s, in place of `Wald`. Match on the `Option` where 0.3 read a number. `Wald` is a deprecated alias of `Test`.
- `wald::wald` refuses a covariance whose estimated reciprocal condition number is below the machine epsilon with `Error::Solve` holding `epistat_linalg::Error::IllConditioned`, the rule of R's `solve`, where it returned a statistic with no correct digits: `[[1, 1], [1, 1 + 2^-52]]` gave a statistic near `10^16` and a p-value of 0. It refuses a NaN or infinite estimate or covariance entry with `InputError::NotFinite`. A covariance R accepts gives the same bits as before.
- `interval::trimmed_percentile` refuses a trim outside `[0, 0.5)` and one that leaves fewer than two replicates with `InputError::Domain`, where it capped the trim at 0.49 and returned the untrimmed interval when the trim left nothing. A valid trim gives the same interval.
- `bootstrap::cluster_totals` refuses a NaN or infinite value in a per-cluster column with `InputError::NotFinite` at its row and column, where it summed it into every total that drew its cluster. Finite columns give the same bits.
- `simultaneous::sup_t_from_covariance` refuses a variance that is not above 0 with `InputError::Domain` (code `input.domain`) and a NaN or infinite covariance entry with `InputError::NotFinite`, where both were `Error::NotFinite` (code `inference.not_finite`, kind numerical). The same holds for a sup-t `curve::contrast_curve` with a coefficient variance of 0. A caller that matched `Error::NotFinite` for these inputs matches `Error::Input`. `Error::NotFinite` remains for a correlation matrix that is not positive semidefinite.
- `interval::Percentile::OutwardFromLast` and `OutwardFromCount` are renamed `OutwardRank` and `OutwardCount`, after where they count positions. The old names are deprecated constants of the same values, so code that names them still compiles and matches.

### Added

- `Influence::variance_multiway`, the covariance of the estimates when units are dependent within the clusters of several clusterings, such as schools and neighbourhoods, and `Clusters::intersection`, the clusters shared in all of them. It agrees with R's `sandwich::vcovCL`.
- `bootstrap::weighted::mean_differences` and `bootstrap::weighted::quantile_differences`, the differences between two arms in weighted means and in weighted quantiles over many windows of rows under the fractional random weight cluster bootstrap, all statistics read from one draw per replicate. `weighted::ArmRows` holds the rows and `weighted::QuantileSearch`, a re-export of `epistat_stats::quantile::QuantileSearch`, chooses between the exact search for the quantile and the one with a tolerance of 1e-12.
- `bootstrap::weighted::exact_mean_contrasts`, `mean_contrasts` with each arm's mean the quotient of two correctly rounded sums, and `bootstrap::weighted::pooled_contrast`, the sum of each arm's means over several windows with the draws of the difference, defined only where every window is.
- `bootstrap::weighted::mean_contrasts`, the weighted mean of each arm in each window at the point, summed in fixed point so that it does not depend on the order of the rows, with each arm's counts of rows and the draws of `mean_differences`. A share of a category level is the mean of its indicator.
- `bootstrap::cluster_weighted_mean_difference`, `cluster_mean_difference` with a fixed weight for each row.
- `bootstrap::cluster_mean_difference`, the difference of two group means with its pairs cluster bootstrap from correctly rounded per-cluster sums, and `ranks::ranking`, the rank sets with each estimate's percentile interval and empirical Bayes estimate in one row per estimate.
- `ranks`: simultaneous confidence sets for the ranks of several estimates from jointly drawn bootstrap replicates (Mogstad, Romano, Shaikh and Wilhelm), with `empirical_bayes` shrinkage of the estimates towards their mean.
- `bootstrap::ClusterSums`, the fractional random weight bootstrap of per-cluster sums: the rows are reduced to per-cluster columns once, and each replicate's totals are a dot product with Dirichlet weights, added in cluster order so that each total is the left-to-right sum. `bootstrap::mean_difference` forms a difference of weighted means from four totals, undefined when an arm has no weight.
- `bootstrap::Replicated`, a point estimate with one optional draw per replicate, and the contrasts built from two such estimates replicate by replicate: `difference`, `ratio` (undefined unless the denominator is positive), `share` (undefined at zero), `combine` for another rule, and `weighted_sum`, which adds as Python's `sum()` does. `bootstrap::p_value` is the two-sided bootstrap p-value of a null value, with one added to each count as for a Monte Carlo p-value.
- The feature `parallel`, on by default, which passes `parallel` on to the epistat crates this one builds on. Without it faer runs on one thread.
- A `prelude` module, a compiled example and a `From R` table (`sandwich`, `stats::p.adjust`, `mice`, `quantile`) in the crate root docs, and a README example that is compiled as a doctest.
- `Influence`, the influence function of one or more estimates, with `ClusterRule` for the small-sample rule, `variance` and `variance_with` for the clustered covariance, and `combine`, `select` and `with_values`. It is built by `Influence::from_values`, keyed either by unit codes (`Keys::Units`) or by rows (`Keys::Rows`), and `KeyedBy` names which.
- `Clusters::per_unit` and `Clusters::per_row`, which key clusters by unit codes or by rows, `Clusters::from_codes`, `for_keys`, `keys` and `keyed_by`. `Influence::variance` refuses clusters keyed the other way with `Error::KeyMismatch`. Clusters given by position work with either.
- `Clusters::from_labels_first_seen`, the numbering of `from_labels` under a name that states its order.
- `sandwich::SandwichAdjustment` (`None`, `ClusterCount`, `Hc1`), with `factor`, and `sandwich::scaled`, for the small-sample factors of a sandwich covariance, each listed in the module against the call of R's `sandwich` package and of Stata that applies it, and `sandwich::meat_from`, the meat from a vector of residuals.
- `curve::contrast_curve` and `curve::ContrastCurve`, the contrast of a spline term against a reference value, with pointwise or simultaneous (sup-t) bands, chosen by `curve::Band`. The curve is one `curve::CurvePoint` per grid value, the value and an `epistat_core::Estimate` with the contrast, its standard error and its interval, whose coverage is simultaneous under the sup-t band.
- `multiplicity::adjust` with `Adjustment`, the p-value adjustments of Bonferroni, Holm, Hochberg, Hommel, Benjamini-Hochberg and Benjamini-Yekutieli.
- `pooling::rubin_vector` and `PooledVector`, `pooling::d1`, `d2` and `d3` with `MultiMethod`, `NegativeRiv` and `MultiTest`, whose F test is an `epistat_core::Test` with the denominator degrees of freedom in `Reference::F` and in `MultiTest::df2`, `pooling::rubin_transformed` with `Transform` and `PooledOnScale`, `dfcom_residual` and `dfcom_events`, and `Pooled::p_value`.
- `interval::percentile_sorted`, the percentile interval of replicates that are already sorted.
- `bootstrap::unit_counts_of`, the resampling counts of one replicate.
- `Error`, which implements `Classify`.
- `CovarianceInput`, the covariance forms `wald` takes: a faer `MatRef` or `&Mat`, an `epistat_core::Covariance` such as `Influence::variance` returns, or an `epistat_core::Matrix`. A `Covariance` with an undefined entry is refused with `InputError::NotFinite`.
- `interval::try_normal`, the normal interval with its standard error checked: a negative standard error is `InputError::Domain` and a NaN estimate or standard error `InputError::NotFinite`, where `interval::normal` returns reversed or undefined limits.
- `sandwich::covariance`, the sandwich as an `epistat_core::Covariance`, and `sandwich::defined_standard_errors`, the square roots of the diagonal with `None` for a negative or NaN variance, as `Covariance::standard_errors` gives them. `sandwich::standard_errors` still reads a negative variance as zero.
- `simultaneous::sup_t_from_covariance` takes any `CovarianceInput`, so an `epistat_core::Covariance` goes in as it is; a faer `MatRef` still does.
- `Influence::from_values`, one constructor that takes the keys as `Keys::Units` or `Keys::Rows` and the scale of the values as a required `InfluenceScale::PerUnit` or `InfluenceScale::Dfbeta`, so values on the dfbeta scale cannot be read per unit by default, which gave a variance `n^2` times too small. The four constructors of one form each, `Influence::new`, `over_rows`, `from_dfbeta` and `from_dfbeta_over_rows`, are deprecated.
- The types of other epistat crates and of faer that the public signatures name are re-exported from the crate root, wrapped errors under a crate-named alias such as `LinalgError`, so a caller needs no second dependency to use them.
- Each error variant's documentation starts with its code, and a test checks that every code is named.
- `bootstrap::standardised::mean_differences`, the weighted difference of two arm means in each window of rows, averaged over windows with given shares into pools and contrasted between pools, at the point and under fractional random cluster weights. Sums are fixed point, so the result does not depend on row order.
- `Error::Sum`, a fixed-point sum that met a term or reached a total it cannot hold.

### Changed

- The weighted tiles of `ClusterSums` and the other cluster-bootstrap totals run with AVX2 where the CPU has it, through `epistat-kernels`, on which the crate now depends. Results are unchanged.
- `ClusterSums::map_replicates` reads a column that repeats another once, and a column that is 0 for most clusters at its other clusters only. Results are unchanged.
- `simultaneous::multiplier_bands` keeps each replicate's signs as the bits of its stream and applies them by flipping sign bits, rather than filling a vector of signs with a branch on each bit. Results are unchanged.
- `sandwich::meat` with clusters reads `x` a column at a time in blocks of rows, rather than across a row at a time, about twice as fast for a column-major `x`. Results are unchanged.

### Deprecated

Deprecated items are removed in 0.5.0.

- `InferenceError`, use `Error`.
- `Clusters::from_labels`, use `Clusters::from_labels_first_seen`, which gives the same numbering, or `Clusters::from_sorted_labels` for the order of `Codes::from_labels`.
- `influence::standard_error`, use `Influence::variance_with` with `ClusterRule::NoSmallSample`.
- `influence::clustered_variance`, `clustered_standard_error` and `clustered_covariance`, use `Influence::variance`, which centres the influence function.
- `wald::Wald`, use `epistat_core::Test`.
- `interval::Percentile::OutwardFromLast` and `OutwardFromCount`, use `Percentile::OutwardRank` and `Percentile::OutwardCount`.
- `Influence::new`, `over_rows`, `from_dfbeta` and `from_dfbeta_over_rows`, use `Influence::from_values` with the keys (`Keys::Units` or `Keys::Rows`) and the scale (`InfluenceScale::PerUnit` or `Dfbeta`) named. The values are the same.
- `sandwich::standard_errors`, which reads a negative variance as zero, use `sandwich::defined_standard_errors`, which gives `None` for it.
- `interval::normal`, which returns reversed or undefined limits for a negative or NaN standard error, use `interval::try_normal`, which refuses them. A caller whose standard error can be NaN maps the error to `Interval::new(None, None, level)`, the interval `normal` gave.
- Deprecated items are hidden from the documentation, and each deprecation note names the release that removes the item, 0.5.0.

### Results

- `influence::standard_error`, `clustered_variance`, `clustered_standard_error`, `clustered_covariance` and `bootstrap::cluster_totals`: in the last bits, because sums and dot products run over eight fixed lanes. Inputs shorter than 8 terms are unchanged.
- `simultaneous::multiplier_bands` and `sup_t_from_covariance`: in the last bits, for the same reason, where a sum has 8 or more terms.
- `Pooled::interval`, `Pooled::p_value`, `pooling::d1` and the other t and F tail results: in the last bits, at most about 1e-15 relative, because the incomplete beta function in `epistat-stats` is evaluated differently. The change is larger for 2,000 or more degrees of freedom, where the old tail lost accuracy.
- `ClusterSums::map_replicates`, the multiplier bootstraps and every other result built on `epistat-rng`'s `Exp(1)`, normal or Dirichlet draws: in the last bits, as those draws move (see the `epistat-rng` changelog).
- `ClusterSums::map_replicates` and the mean contrasts of `bootstrap::weighted`: the draws in the last bits, because the weights of a replicate are scaled to their sum after the totals are formed and not before.

## [0.3.2] - 2026-11-22

- Added Rubin's rules with Barnard-Rubin degrees of freedom.
- Added `sandwich_with_inverse`, and the sandwich is formed correctly for a bread that is not symmetric.
- faer types are taken from `epistat-linalg`.

## [0.3.1] - 2026-11-19

- Added simultaneous inference: sup-t critical values and multiplier-bootstrap bands.

## [0.3.0] - 2026-11-19

- Undefined results are returned as `None`, and invalid weights are refused.

## [0.2.0] - 2026-11-19

- Follows `epistat-linalg`, whose factorisation attempts can refuse small pivots and are non-exhaustive.

## [0.1.1] - 2026-11-19

- Added the Wald test.

## [0.1.0] - 2026-11-19

- First release: influence-function and cluster-robust standard errors, the multiplier and cluster bootstrap, normal, percentile and bias-corrected intervals, and sandwich covariances.
