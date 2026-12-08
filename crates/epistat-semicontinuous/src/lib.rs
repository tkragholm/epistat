#![warn(missing_docs)]

//! Models for semicontinuous outcomes, non-negative with a mass at zero, such as
//! costs: the two-part model, the Tweedie GLM, log-normal regression with smearing,
//! and the marginalised two-part model for panels, with model comparison and
//! selection.
//!
//! | method | entry point | data | result |
//! |---|---|---|---|
//! | two-part model | [`two_part::fit`] | [`CostData`] | [`two_part::TwoPartModel`] |
//! | Tweedie GLM | [`tweedie::fit`] | [`CostData`] | [`tweedie::TweedieModel`] |
//! | log-normal with smearing | [`lognormal::fit`] | [`CostData`] | [`lognormal::LogNormalModel`] |
//! | marginalised two-part model | [`mtp::fit`] | [`LongitudinalData`] | [`mtp::MtpModel`] |
//! | comparison, cross-validation, selection | [`compare::compare`], [`compare::cross_validate`], [`compare::select`] | [`CostData`] | [`compare::ModelComparison`], [`compare::CrossValidation`], [`compare::Selection`] |
//!
//! Each module explains its method. The data views check their columns once
//! ([`data`]); a bootstrap builds the view of the full sample once and refits it
//! under many weight columns with [`CostData::with_weights`], or, for designs of
//! indicator columns, with the compact designs of [`prepared`], a supported API
//! for bootstraps that refit one design many times. Every function returns
//! the one [`Error`].
//!
//! The [`prelude`] holds the names a first program needs. A two-part model of
//! a cost with zeros, its coefficient tables and its mean prediction:
//!
//! ```
//! use epistat_semicontinuous::prelude::*;
//!
//! let n = 40;
//! let x = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { i as f64 / 10.0 });
//! let y: Vec<f64> = (0..n)
//!     .map(|i| if i % 4 == 0 { 0.0 } else { 1.0 + 0.1 * i as f64 })
//!     .collect();
//! let data = CostData::builder(x.as_ref(), &y).build()?;
//! let model = two_part::fit(&data, &TwoPartOptions::default(), None)?;
//! let odds_ratios = model.logit.tidy()?.exp().expect("log odds ratios");
//! assert!(odds_ratios.get("x1").is_some());
//! let mean = model.predict_mean(x.as_ref(), None)?;
//! assert!(mean > 0.0);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! ## From R
//!
//! | R | epistat |
//! |---|---|
//! | `glm(y > 0 ~ x, family = binomial)` and `glm(y ~ x, family = Gamma(link = "log"), subset = y > 0)` | [`two_part::fit`]`(&data, &`[`TwoPartOptions`](two_part::TwoPartOptions)`::default(), None)`, the parts in `logit` and `gamma` |
//! | `glm(y ~ x, family = statmod::tweedie(var.power = p, link.power = 0))` | [`tweedie::fit`]`(&data, p, &`[`TweedieOptions`](tweedie::TweedieOptions)`::default(), None, None)` |
//! | `lm(log(y) ~ x, subset = y > 0)` with Duan's smearing | [`lognormal::fit`]`(&data, &`[`LogNormalOptions`](lognormal::LogNormalOptions)`::default())` |
//! | `glm(..., weights = w)`, `sandwich::vcovCL(fit, cluster = g, type = "HC0")` | [`CostDataBuilder::weights`] with [`CaseWeights`](epistat_core::CaseWeights), [`CostDataBuilder::clusters`] and [`Variance`] |
//! | `glmnet::glmnet(x, y, alpha, lambda)` in each part | [`Regularization`](two_part::Regularization) in the options |
//! | `AIC(fit)`, `BIC(fit)`, cross-validation with `caret` | [`compare::compare`], [`compare::cross_validate`], [`compare::select`] |
//! | `brms::brm(bf(y ~ x, hu ~ x), family = hurdle_lognormal())` with subject effects | [`mtp::fit`] on a [`LongitudinalData`] |
//!
//! # Results
//!
//! Coefficients are `Vec<f64>`, covariances
//! [`Covariance`](epistat_core::Covariance) and tables of draws
//! [`Matrix`], so no result depends on the version of
//! faer. Every fit implements [`Tidy`](epistat_core::Tidy) for its coefficient
//! table, by the column names of [`CostDataBuilder::names`], `x0`, `x1`, ...
//! without them: the two parts of a two-part model each
//! ([`two_part::PartFit`]), the logit part on the log odds ratio scale and
//! the gamma part on the log mean ratio scale, the Tweedie and log-normal
//! models on the log mean ratio scale. [`Variance`] chooses the covariance of
//! each fit; clustered data get the sandwich unless the model-based
//! covariance is chosen.
//!
//! | field | meaning |
//! |---|---|
//! | `coefficients` | the estimates, one per column of the design |
//! | `covariance` | their covariance, `None` when none was asked for |
//! | `se` | the roots of its diagonal, `None` where undefined |
//! | `dispersion` | the Pearson dispersion of a GLM part |
//! | `df_residual` | the rows that entered less the coefficients |
//! | `n`, `n_used` | the rows fitted to, and those with a positive weight |
//! | `mean`, `mean_positive`, `prob_positive` | predictions of `E[y]`, `E[y \| y > 0]` and `Pr(y > 0)` |
//!
//! No computation uses fused multiply-add, and results are the same on any
//! number of threads. Between platforms the last bits can differ, through the
//! system's mathematical library and the vector instructions faer selects at
//! run time.
//!
//! # Settings of the earlier releases
//!
//! `semicontinuous_models` 0.x reported the model-based covariance of the
//! two-part model on clustered data too, computed no covariance for the
//! Tweedie and log-normal fits unless the sandwich was asked for, replaced a
//! logit whose smaller class had no more rows than the design has columns by
//! the intercept-only model without an error, and cut the cross-validation folds from rows. The defaults here are
//! [`Variance::Auto`], [`Separation::Refuse`](two_part::Separation::Refuse)
//! and [`FoldRule::Clusters`](compare::FoldRule::Clusters). Each earlier
//! choice is an explicit setting:
//!
//! ```
//! use epistat_semicontinuous::prelude::*;
//! use epistat_semicontinuous::VarianceKind;
//!
//! let n = 60;
//! let x = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { (i % 10) as f64 / 10.0 });
//! let y: Vec<f64> = (0..n)
//!     .map(|i| if i % 3 == 0 { 0.0 } else { 1.0 + 0.1 * i as f64 })
//!     .collect();
//! let clusters: Vec<u32> = (0..n as u32).map(|i| i / 3).collect();
//! let data = CostData::builder(x.as_ref(), &y).clusters(&clusters).build()?;
//!
//! let two_part_options = TwoPartOptions {
//!     variance: Variance::ModelBased,
//!     separation: Separation::InterceptOnly,
//!     intercept_only_when_sparse: true,
//!     ..TwoPartOptions::default()
//! };
//! let tweedie_options = TweedieOptions {
//!     variance: Variance::None,
//!     ..TweedieOptions::default()
//! };
//! let lognormal_options = LogNormalOptions {
//!     variance: Variance::None,
//!     ..LogNormalOptions::default()
//! };
//! let compare_options = CompareOptions {
//!     two_part: two_part_options,
//!     tweedie: tweedie_options,
//!     lognormal: lognormal_options,
//!     fold_rule: FoldRule::Rows,
//!     ..CompareOptions::new(Seed(42))
//! };
//!
//! let model = two_part::fit(&data, &two_part_options, None)?;
//! assert_eq!(model.report.variance, Some(VarianceKind::ModelBased));
//! let tweedie = tweedie::fit(&data, 1.5, &tweedie_options, None)?;
//! assert!(tweedie.covariance.is_none());
//! let comparison = compare::compare(&data, &compare_options)?;
//! assert!(!comparison.in_sample.is_empty());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! [`CrossValidationOptions`](compare::CrossValidationOptions) takes the same
//! `fold_rule` and fit options. These settings give the earlier choices, not
//! always the earlier numbers, since some estimates were corrected. With
//! sampling weights the model-based covariance is refused, so no setting gives
//! the earlier one there.

pub mod compare;
pub mod counterfactual;
pub mod data;
mod error;
mod fit;
mod glm_part;
pub mod lognormal;
pub mod mtp;
mod newton;
pub mod prepared;
pub mod preprocess;
mod tidy;
pub mod tweedie;
pub mod two_part;
mod variance;

mod covariance;
mod matrix_ops;
pub(crate) mod utils;

pub(crate) use data::check_columns;
pub use data::{CostData, CostDataBuilder, LongitudinalData, LongitudinalDataBuilder};
pub use error::Error;
pub use fit::{AttemptDiagnostics, AttemptOutcome, FitMetadata, FitStrategy, Model, SolverKind};
pub use variance::Variance;

// Types of other crates that the public signatures name, so that a caller
// needs no second dependency, and no second version of one, to use them.
pub use epistat_core::{
    Bootstrap, Classify, ErrorKind, Glance, InputError, Interval, Matrix, VarianceKind,
};
pub use epistat_glm::Error as GlmError;
pub use epistat_linalg::Error as LinalgError;
pub use epistat_stats::Error as StatsError;

/// The names a first program needs: the data views and their builders, the
/// entry modules with their options and models, and the `epistat_core` and
/// faer types their signatures use.
///
/// ```
/// use epistat_semicontinuous::prelude::*;
///
/// let x = Mat::from_fn(12, 2, |i, j| if j == 0 { 1.0 } else { (i % 4) as f64 });
/// let y = [0.0, 2.0, 3.5, 4.0, 0.0, 1.5, 3.0, 5.0, 0.0, 2.5, 0.0, 4.5];
/// let data = CostData::builder(x.as_ref(), &y).build()?;
/// let model = lognormal::fit(&data, &LogNormalOptions::default())?;
/// assert_eq!(model.coefficients.len(), 2);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub mod prelude {
    pub use crate::compare::{self, CompareOptions, CrossValidationOptions, FoldRule};
    pub use crate::lognormal::{self, LogNormalModel, LogNormalOptions};
    pub use crate::mtp::{self, MtpModel, MtpOptions};
    pub use crate::tweedie::{self, TweedieModel, TweedieOptions};
    pub use crate::two_part::{
        self, PartFit, Regularization, Separation, TwoPartModel, TwoPartOptions,
    };
    pub use crate::{
        CostData, CostDataBuilder, FitStrategy, LongitudinalData, LongitudinalDataBuilder, Model,
        Variance,
    };
    pub use epistat_core::{CaseWeights, Coefficients, Covariance, Level, Seed, Tidy};
    pub use epistat_linalg::{Mat, MatRef};
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
