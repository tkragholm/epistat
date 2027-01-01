# Changelog

## [0.5.0] - unreleased

Distributions and small tests.

- `TTest` has a table door and returns a result with accessors; its slice forms are under `engine`.
- Distributions have `try_` forms that tell a bad argument from non-convergence. `wald` is split into `wald` and `wald_from_log`. Failures carry core's `Concept` codes.
- Results move in the last bits, because the crate's maths goes through epistat-kernels, which gives the same bits on every platform.
- `weighted::try_mean` divides the correctly rounded sum of the products $x_i w_i$ by that of the weights. It no longer rounds each term to 15 decimals, so it keeps its digits for small values and weights, and means move by up to one unit in the last place. `weighted::fixed_point_sum`, `WEIGHTED_DECIMAL_PLACES`, `ROUNDING_LIMIT` and `Error::FixedPointRounding` are removed; `sum::decimal::FixedPoint` remains. A product of a value and its weight beyond the range of `f64` is `InputError::NotFinite`, and a sum of products beyond it is `InputError::Domain`.
- `weighted::WeightSummary`, the number, sum, range, mean, coefficient of variation and effective sample size of a group of weights, is here for every crate. The last two are `None` when every weight is 0.
- `coefficients` gives a coefficient that is not finite a row without an estimate, where the table was refused.

## [0.3.0] - unreleased

The distribution functions move into a `dist` module, the epidemiological methods move to the new crate `epistat-epi`, and the crate has one error type. The 0.2 paths of the distribution functions are still there and deprecated; the epidemiological modules are not.

### Breaking changes

- `cluster::KMeansError` is replaced by `epistat_stats::Error`, a non-exhaustive enum with the variants `Input` (wrapping `epistat_core::InputError`) and `EmptyCluster`. `kmeans` returns `Result<KMeans, Error>`. The old variants `Empty`, `Shape`, `NotFinite`, `Centres` and `NoIterations` are now `Error::Input`. It is not `Eq`. Match on `Error` or read `code()` through `epistat_core::Classify`.
- `likelihood::InformationCriteria` and `cluster::KMeans` are `#[non_exhaustive]`. Read their fields and do not build them with a struct literal.
- `cluster::KMeansAlgorithm` and `dist::poisson::Method`, which the deprecated `poisson::Method` names, are `#[non_exhaustive]`, so a `match` on them needs a wildcard arm.
- The modules `balance`, `decomposition`, `evalue`, `rosenbaum`, `signed_rank` and `standardisation` are removed. Each is in `epistat-epi` under the same module name with the same items: change `epistat_stats::balance` to `epistat_epi::balance`, and so on. The epi versions of `standardisation::stratum_counts` and `standardisation_weights` have no `places` argument and sum the weights correctly rounded, where 0.2.5 rounded each weight to `places` decimals before a fixed-point sum; integer weights give the same counts.
- The minimum supported Rust version is 1.100, up from 1.85.
- The crate depends on `epistat-core`.

### Added

- `ttest`, with `one_sample`, `paired` and `two_sample` (pooled or Welch's variance), the t-tests of R's `t.test`, each returning the estimate with its standard error and interval under the alternative and the `Test`; `ttest::Alternative`, which `epistat_glm::overdispersion` now re-exports; and `Error::Constant` (code `stats.constant`) for essentially constant data.
- `cut::Cut`, values grouped by cut points or at their quantiles, as R's `cut` with `include.lowest`.
- `sum::exact_by_group`, the correctly rounded sum of each of several terms within each group of rows, as `math.fsum()` over the group's terms gives it, whatever the order of the rows and the number of threads; for the per-cluster totals of a cluster bootstrap. `sum::Exact` is the running exact sum that `sum::exact` uses, and skips terms of 0.
- `sum::kahan` and the running `sum::Kahan`, Kahan's compensated sum in the order polars 1.41 adds the rows of one group of a Float64 `group_by` sum.
- `quantile::weighted_quantiles`, several weighted quantiles of an unsorted column with missing values in one call, under `quantile::WeightedRule::InverseCdf` or `WeightedRule::Interpolated`, the latter equal to type 7 under equal weights. `quantile::QuantileSearch` is the search of the inverse CDF, exact or with a tolerance of 1e-12, and `QuantileSearch::position` finds the first cumulative weight that reaches a target.
- `dist`, one module per distribution: `normal`, `t`, `chi_square`, `f`, `beta`, `gamma`, `poisson` and `binomial`, with density or mass, cumulative and upper tail probabilities and quantiles, `gamma::digamma` and `gamma::trigamma`, `beta::regularised` and `poisson::cipoisson`, which takes a `Level` and returns an `epistat_core::Interval`. These functions return NaN for a parameter outside the domain, as R does.
- `compat`, the older approximations kept for callers that need their numbers: `cdf_as26`, `erf_as26`, `quantile_acklam` and `rounded_rank`.
- `sum::lanes`, sums, sums of squares, centred squares and dot products over eight fixed lanes, so the result does not depend on the machine, with `sum_map`, `sum_map2` and `sum_map3` for a term built from one, two or three slices and `sum_indexed` for a term built from its index.
- `moments`, `mean`, `variance` and `mean_sd` over those lanes, with `Divisor`.
- `logistic`, `expit`, `logit`, `log1p_exp` and `log_expit`.
- `wald`, an estimate with its Wald interval and p-value for a given `Level` and `Scale`.
- `coefficients`, the coefficient table of a fit (epistat-core's `Coefficients`) from its coefficients and covariance, with normal or t intervals and p-values. Each fit's `Tidy::coefficients` builds its table with it.
- `weighted::effective_sample_size`, `weighted::WeightLimits` (clip weights at quantiles or values, with the preset `P99`) and `weighted::ProbabilityBounds`.
- `Error`, which implements `Classify`.
- Distribution objects in `dist`: `Normal`, `StudentT`, `ChiSquared`, `FisherF`, `Gamma` (made with `with_rate` or `with_scale`), `Beta`, `Poisson` and `Binomial`. Each checks its parameters once and refuses one outside the domain with `Error::Input`, where the free functions return NaN, and has `pdf` or `pmf`, `ln_pdf` or `ln_pmf`, `cdf`, `sf`, `ln_cdf`, `ln_sf`, `quantile` and `isf`. The methods call the free functions, so they give the same bits. `isf` is the quantile of the upper tail, R's `lower.tail = FALSE`, so `Normal::STANDARD.isf(1e-17)` is 8.49 where `quantile(1.0 - 1e-17)` is infinite. They are tested against R's d, p and q functions.
- The free functions the objects need: `isf` in `normal`, `t`, `chi_square`, `f`, `gamma`, `beta`, `poisson` and `binomial`; densities `t::pdf`, `chi_square::pdf`, `f::pdf`, `gamma::pdf` and `beta::pdf` with their logs (and `normal::ln_pdf`); `f::cdf`, `beta::sf` and `normal::ln_sf`; `poisson::quantile`, `poisson::ln_pmf`, `binomial::quantile` and `binomial::ln_pmf`; and `normal::two_sided_p` and `t::two_sided_p`. The discrete quantiles agree with `qpois` and `qbinom` on every case tested.
- `weighted::try_mean` and `weighted::try_variance`, the weighted mean and variance of weights given as `epistat_core::CaseWeights`, checked where they were built, with the reason when there is none, and `weighted::ROUNDING_LIMIT`. `Error` has the variants `FixedPointRounding` and `FixedPointOverflow` for the mean and `NonPositiveDivisor` (code `stats.non_positive_divisor`) for a variance whose weights leave no spread. `mean` and `variance` keep their slice of weights and check it the same way.
- `sum::decimal::FixedPoint`, a sum to a fixed number of decimals: each term rounded to the nearest with ties to even and the terms added exactly as integers, the arithmetic of polars' `Decimal(38, places)` sum, for callers that keep one integer total per cell. `weighted::fixed_point_sum` is that sum. `Error::FixedPointNotFinite` (code `stats.fixed_point_not_finite`) refuses a NaN or infinite term.
- A `prelude` module, an example and a table of R calls at the crate root, and the README example compiled as a doctest.
- The types of other epistat crates and of faer that the public signatures name are re-exported from the crate root, so a caller needs no second dependency to use them.
- `sum::compensated_lanes`, a Neumaier sum of a slice in four lanes, about four times as fast as `compensated` on long inputs and a different sum from it, with its own rounding.

### Changed

- `mcmc::autocorrelation`, `effective_sample_size` and `split_rhat`, and `quantile::weighted_type1` sum over eight fixed lanes. See Results.
- Each error variant's documentation starts with its code, and a test checks that every code is named.
- The sums of `sum::lanes` run through `epistat-kernels`, with AVX2 where the CPU has it, in the same order of operations, so their results are unchanged. The crate depends on `epistat-kernels`.
- `sum::exact` and `sum::Exact` hold the sum in a fixed-point accumulator after their first 32 terms, four to five times as fast on long sums. The result is the same correctly rounded sum, with the same bits.

### Deprecated

Deprecated items are removed in 0.4.0.

- `normal::pdf`, `cdf`, `quantile`, `truncated_quantile`, `two_sided_z` and `folded_quantile`, use the functions of the same name in `dist::normal`. The new `truncated_quantile` and `folded_quantile` return NaN where the old ones returned `None`, and `two_sided_z` takes a `Level`.
- `normal::cdf_as26`, `erf_as26` and `quantile_acklam`, use `compat`.
- `gamma::ln_gamma`, `lower_regularised`, `upper_regularised`, `chi_square_cdf` and `chi_square_sf`, use `dist::gamma::ln_gamma`, `dist::gamma::cdf(x, a)`, `dist::gamma::sf(x, a)`, `dist::chi_square::cdf` and `dist::chi_square::sf`.
- `student::t_ln_density`, `t_cdf_sf`, `t_quantile` and `regularised_beta`, use `dist::t::ln_pdf`, `dist::t::cdf` and `dist::t::sf`, `dist::t::quantile` (NaN instead of `None`) and `dist::beta::regularised`.
- `poisson::cipoisson`, `Method`, `Interval`, `PoissonError` and `gamma_quantile`, use `dist::poisson::cipoisson` with a `Level`, `dist::poisson::Method`, `epistat_core::Interval`, `epistat_stats::Error` and `dist::gamma::quantile`.
- `quantile::rounded_rank`, use `compat::rounded_rank`.
- `cluster::KMeansError`, use `epistat_stats::Error`.
- `weighted::mean` and `weighted::variance`, which take the weights as a bare slice and return `None` without a reason, use `weighted::try_mean` and `weighted::try_variance` with `epistat_core::CaseWeights`. The bits are the same.
- Deprecated items are hidden from the documentation, and each deprecation note names the release that removes the item, 0.4.0.

### Fixed

- `weighted::mean` returned 0 or a value with few correct digits when its terms `x w` or its weights were near `1e-15`, since each is rounded to 15 decimals: `mean(&[1e-9, 2e-9, 3e-9], Some(&[1e-7; 3]))` was `Some(0.0)`. It now returns `None` when the rounding bound of a sum, half a unit in the 15th decimal per term, exceeds `1e-12` of the sum of the magnitudes of its terms. Values that pass the check are the same bits as before.
- `weighted::mean` and `weighted::variance` dropped a row with a negative weight as if its weight were 0. They now return `None`, and `try_mean` returns `Error::Input` with `InputError::Domain`, as every other weight check of the workspace does. A weight of 0 still drops its row.
- `dist::f::quantile` formed the beta quantile at `1 - p`, so below `p = 1e-10` it lost digits and at `p = 1e-17` it was 0. It now takes the upper-tail beta quantile at `p` itself, as R's `qf` does. For `p` of 1/2 and above the result is the same bits as before.
- `quantile::type7`, `type7_ratio`, `type1`, `weighted_type1` and `compat::rounded_rank` read order statistics from the sample as given, so an unsorted sample gave a wrong number: `type7(&[5.0, 1.0, 2.0, 9.0, 3.0], 0.25)` was 1. They now return `None` for a sample with a value below the one before it, checked in the same pass as the check for NaN. `quantile::type7_unsorted` takes a sample in any order.
- The regularised incomplete gamma functions `dist::gamma::cdf` and `sf`, and with them the chi-square and Poisson tails, the F tail at large degrees of freedom, the gamma and chi-square quantiles and the exact Poisson limits, are written again from Gil, Segura and Temme (2012): the uniform asymptotic expansion near `x = a` from a shape of 12, the series for `P`, a series for `Q` at small shapes and the continued fraction for `Q`, with the prefactor `x^a e^-x / Γ(a + 1)` formed as a product below a shape of 10 and about `x = a` above. Against mpmath at 60 digits the relative error of the smaller tail is below 6e-15 for shapes below 12 and 2e-13 for shapes to 1e7, where it was up to 2e-14, 1e-11 at 1e4 and 1.7e-8 at 1e7. `P(1e15, 1e15)` is 0.5000000042 where it was 0.0485, `P(1e300, 1e300)` is 0.5 where it was NaN, `Q(1e-300, 1e-300)` is 6.9e-298 where it was -2.35e-14, and a subnormal shape gives `Q = a E1(x)` where it gave NaN. An infinite shape gives `P = 0` and `Q = 1` at finite `x`, as R does.
- The Poisson and binomial point probabilities take their Stirling correction and deviance term from the same helper, with the Stirling series from 10 on.
- The incomplete beta function, and with it the t, F and binomial tails, lost accuracy for large shapes. At a shape of 1000 the largest error against a 50-digit reference falls from about 2,000 units in the last place to about 20. For a and b of 1e7 it falls from about 1.6e-8 relative to below 2e-12. The t tail at 1e5 degrees of freedom was off by about 5e-10 relative to R.
- `dist::t::cdf`, `sf` and `quantile` far in the tail at small degrees of freedom. Where `t^2` overflowed, beyond about `1.3e154`, the tail was NaN, and the quantile stopped its search there: `quantile(1e-50, 0.3)` was `-1.34e154` where R's `qt` gives `-1.40e155`. The tail is now the leading term of the incomplete beta series at small `x`, on the log scale, and the quantile is infinite only where it lies beyond the largest double, as `qt(1e-300, 0.3)` is in R. Values where `t^2` and `nu / (nu + t^2)` are normal doubles are the same bits as before.
- `dist::t::ln_pdf` is the log of `dist::t::pdf`, from the same terms. It formed its constant as the difference of two log-gamma values, which loses about `eps nu ln nu` from `nu = 2000` on (2e-9 relative at `nu = 1e7`), and was NaN at an infinite `nu`, where it is now the normal log density.
- `dist::normal::truncated_quantile` on an interval whose probability is subnormal, below about `2.2e-308`, inverted the distribution function where it keeps few bits or none and could return the far bound: the 0.95 quantile on `(38.44, 150.65)` was 150.65. Such an interval now goes to the far-tail inversion, which gives 38.52. Intervals of a normal probability are the same bits as before.
- `sum::exact` and `sum::Exact` gave NaN when a partial sum overflowed, as for `1e308, 1e308, -1e308`, and for an infinite term followed by a finite one. A sum beyond the range of `f64` is now infinite only when its exact value is, and terms that are not finite give their IEEE sum.

### Results

- `dist::gamma::cdf`, `sf` and `quantile`, `dist::chi_square`, the `dist::poisson` tails and `cipoisson`, `dist::f` with a degree of freedom above 4e5 (quantile) or 1e7 (tail), and the point probabilities of `dist::poisson` and `dist::binomial` (and the deprecated `gamma` and `poisson` paths), because the incomplete gamma function and its quantile are computed by the new method described under Fixed. For shapes below 12 the values change by up to about 1e-14 relative, mostly towards the exact value: on the chi-square tails with 1 to 12 degrees of freedom and `x` from 0 to 40 the largest change is 7.8e-15 (66 units in the last place), where the old values were up to 64 units and the new are up to 27 units from mpmath at 60 digits. Exact Poisson p-values far in the tail change by up to 1.7e-13 relative (a p-value of 1e-73, now 1.3e-14 from the exact value, before 1.8e-13). For larger shapes the change is up to the old error described under Fixed.
- `dist::beta::regularised`, `cdf` and `quantile`, `dist::t`, `dist::f` and `dist::binomial` tails and quantiles (and the deprecated `student::regularised_beta`, `t_cdf_sf` and `t_quantile`): in the last bits, typically 1e-15 to 5e-15 relative, at most 1.4e-14 on a derived quantile, because the incomplete beta function is evaluated by a new continued fraction and prefactor. For a shape of 1000 or more the change is larger, as described under Fixed.
- `mcmc::autocorrelation`, `mcmc::effective_sample_size` and `mcmc::split_rhat`: in the last bits, because the sums run over eight fixed lanes. Chains shorter than 8 draws are unchanged.
- `quantile::weighted_type1`: the total weight is summed over eight lanes, so it can differ in the last bit. The selected observation changes only if the target falls within that rounding of a cumulative weight.
- `dist::t::quantile` and `isf`, the `StudentT` quantiles and the deprecated `student::t_quantile`, from `nu = 2000` on: in the last bits, at most 5.6e-15 relative, because Newton's method takes its slope from the density of `dist::t::pdf`. Against R's `qt` as many values moved closer as further. Below `nu = 2000` the bits are the same. `dist::t::ln_pdf` changes from `nu = 2000` on as described under Fixed.
- `logistic::expit`, `log1p_exp` and `logit`, `dist::normal::pdf`, `cdf`, `sf` and `log_cdf`, and the weights of `dist::tilted::Tilted`: in the last bits, because their exponentials and logarithms are those of `epistat_kernels::math`, which are the same on every platform. The normal quantile is unchanged. On the test fits that use them the largest change is about 1e-12 relative, on the conditional odds ratio of Fisher's test.

## [0.2.5] - 2026-11-22

- Added Poisson confidence intervals, the gamma quantile and `normal::two_sided_z`.
- Added the t distribution and the incomplete beta function, E-values, the signed rank distribution with Rosenbaum bounds, k-means from given starts, and covariate balance on unit weights with a weighted eQQ distance.
- Added a streaming compensated sum.
- Fixed a Cramer's V that depended on the scale of the weights, an overflow in an exact tail, and k-means with zero passes.

## [0.2.4] - 2026-11-20

- Kitagawa decompositions by part, and the occupation integral made public.

## [0.2.3] - 2026-11-19

- Added weighted moments, standardisation, decompositions and SAS dates.

## [0.2.2] - 2026-11-19

- Added a weighted quantile.

## [0.2.1] - 2026-11-19

- A constant MCMC chain is now recognised by comparing its draws.

## [0.2.0] - 2026-11-19

- Undefined results are `None` instead of NaN, and invalid weights are refused.
- The truncated normal quantile returns `None` for a NaN bound.

## [0.1.1] - 2026-11-19

- Added the gamma and chi-square functions and the Wald test.

## [0.1.0] - 2026-11-19

- First release: sample quantiles, the normal distribution, sums, truncated and folded normal quantiles, log-sum-exp, softmax and information criteria, covariate balance and MCMC diagnostics.
