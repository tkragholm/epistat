#![warn(missing_docs)]

//! Models for semicontinuous outcomes, non-negative with a mass at zero, such as
//! costs: the two-part model, the Tweedie GLM, log-normal regression with smearing,
//! and the marginalised two-part model for panels, with model comparison and
//! selection.
//!
//! | method | specification | data | result |
//! |---|---|---|---|
//! | two-part model | [`TwoPart`] | a [`Table`](epistat_core::Table) | [`two_part::TwoPartFit`] |
//! | Tweedie GLM | [`Tweedie`] | a [`Table`](epistat_core::Table) | [`tweedie::TweedieFit`] |
//! | log-normal with smearing | [`LogNormal`] | a [`Table`](epistat_core::Table) | [`lognormal::LogNormalFit`] |
//! | marginalised two-part model | [`mtp::Mtp`] | a [`Table`](epistat_core::Table) | [`mtp::MtpFit`] |
//! | effect on the mean cost in the treated | [`contrast::CostContrast`] | a [`Table`](epistat_core::Table) | [`contrast::CostContrastFit`] |
//! | comparison, cross-validation | [`compare::Compare`], [`compare::CrossValidate`] | a [`Table`](epistat_core::Table) | [`compare::ModelComparison`], [`compare::CrossValidation`] |
//! | selection of a Tweedie power | [`compare::select`] | [`engine::CostData`] | [`compare::Selection`] |
//!
//! Each module explains its method. A specification names the columns of
//! the table it reads, the outcome, the weights and the clusters, and the
//! covariates as [`Terms`](epistat_linalg::design::Terms); `fit` reads them
//! and fits. The [`engine`] holds the data given as numbers, which
//! `fit_data` takes, and the compact designs a bootstrap refits under many
//! weight columns. Every function returns the one [`Error`].
//!
//! The [`prelude`] holds the names a first program needs. A two-part model of
//! a cost with zeros and its coefficient tables:
//!
//! ```
//! use epistat_semicontinuous::prelude::*;
//!
//! let age: Vec<f64> = (0..40).map(|i| f64::from(i) / 10.0).collect();
//! let cost: Vec<f64> = (0..40)
//!     .map(|i| if i % 4 == 0 { 0.0 } else { 1.0 + 0.1 * f64::from(i) })
//!     .collect();
//! let data = Table::builder().col("age", &age).col("cost", &cost).build()?;
//! let fit = TwoPart::new()
//!     .outcome("cost")
//!     .terms(Terms::new().numeric("age"))
//!     .fit(&data)?;
//! let odds_ratios = fit.logit.tidy()?.exp().expect("log odds ratios");
//! assert!(odds_ratios.get("age").is_some());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! ## From R
//!
//! | R | epistat |
//! |---|---|
//! | `glm(y > 0 ~ x, family = binomial)` and `glm(y ~ x, family = Gamma(link = "log"), subset = y > 0)` | [`TwoPart::new`]`().outcome("y").terms(..).fit(&data)`, the parts in `logit` and `gamma` |
//! | `glm(y ~ x, family = statmod::tweedie(var.power = p, link.power = 0))` | [`Tweedie::new`]`(p).outcome("y").terms(..).fit(&data)` |
//! | `lm(log(y) ~ x, subset = y > 0)` with Duan's smearing | [`LogNormal::new`]`().outcome("y").terms(..).fit(&data)` |
//! | `glm(..., weights = w, start = s)`, `sandwich::vcovCL(fit, cluster = g, type = "HC0")` | [`TwoPart::weights`] with [`Weights`](epistat_core::Weights), [`TwoPart::start`], [`TwoPart::cluster`] and [`CostVariance`] |
//! | `glmnet::glmnet(x, y, alpha, lambda)` in each part | [`TwoPart::regularisation`] with [`Regularisation`](two_part::Regularisation) |
//! | `AIC(fit)`, `BIC(fit)`, cross-validation with `caret` | [`compare::Compare::fit`], [`compare::CrossValidate::fit`], [`compare::select`] |
//! | `brms::brm(bf(y ~ x, hu ~ x), family = hurdle_lognormal())` with subject effects | [`mtp::Mtp`]`::new(seed).outcome("y").id("person").period("year").terms(..).fit(&data)` |
//!
//! # Results
//!
//! Coefficients are `Vec<f64>`, covariances
//! [`Covariance`](epistat_core::Covariance) and tables of draws
//! [`Matrix`], so no result depends on the version of
//! faer. Every fit implements [`Tidy`](epistat_core::Tidy) for its coefficient
//! table, by the column names of [`CostDataBuilder::names`](engine::CostDataBuilder::names), `x0`, `x1`, ...
//! without them: the two parts of a two-part model each
//! ([`two_part::PartFit`]), the logit part on the log odds ratio scale and
//! the gamma part on the log mean ratio scale, the Tweedie and log-normal
//! models on the log mean ratio scale. [`CostVariance`] chooses the covariance of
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
//! | `mean`, `mean_positive`, `prob_positive` | predictions of $\mathbb{E}\lbrack y \rbrack$, $\mathbb{E}[y \mid y > 0]$ and $\Pr(y > 0)$ |
//!
//! No computation uses fused multiply-add, and results are the same on any
//! number of threads, and inside [`engine::serial`]`::run`, which keeps the loops
//! over rows to the calling thread. Between platforms the last bits can differ,
//! through the system's mathematical library and the vector instructions faer selects at
//! run time.
//!
//! # Settings of the earlier releases
//!
//! `semicontinuous_models` 0.x reported the model-based covariance of the
//! two-part model on clustered data too, computed no covariance for the
//! Tweedie and log-normal fits unless the sandwich was asked for, replaced a
//! logit whose smaller class had no more rows than the design has columns by
//! the intercept-only model without an error, and cut the cross-validation
//! folds from rows. The defaults here are [`CostVariance::Auto`], a
//! separated logit refused by [`FitPolicy::strict`](epistat_core::FitPolicy::strict) and
//! [`FoldRule::Clusters`](compare::FoldRule::Clusters). Each earlier choice
//! is an explicit setting:
//!
//! ```
//! use epistat_linalg::Mat;
//! use epistat_semicontinuous::engine::CostData;
//! use epistat_semicontinuous::prelude::*;
//! use epistat_semicontinuous::VarianceKind;
//!
//! let n = 60;
//! let x = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { (i % 10) as f64 / 10.0 });
//! let y: Vec<f64> = (0..n)
//!     .map(|i| if i % 3 == 0 { 0.0 } else { 1.0 + 0.1 * i as f64 })
//!     .collect();
//! let clusters: Vec<u32> = (0..n as u32).map(|i| i / 3).collect();
//! let data = CostData::builder(x.as_ref(), &y).cluster(&clusters).build()?;
//!
//! let two_part = TwoPart::new()
//!     .variance(CostVariance::ModelBased)
//!     .policy(FitPolicy::strict().accept_separation())
//!     .intercept_only_when_sparse(true);
//! let tweedie = Tweedie::new(1.5).variance(CostVariance::None);
//! let lognormal = LogNormal::new().variance(CostVariance::None);
//! let comparison = Compare::new(Seed(42))
//!     .two_part(two_part.clone())
//!     .tweedie(tweedie.clone())
//!     .lognormal(lognormal)
//!     .fold_rule(FoldRule::Rows);
//!
//! let fit = two_part.fit_data(&data)?;
//! assert_eq!(fit.report.variance, Some(VarianceKind::ModelBased));
//! let tweedie = tweedie.fit_data(&data)?;
//! assert!(tweedie.covariance.is_none());
//! let comparison = comparison.fit_data(&data)?;
//! assert!(!comparison.in_sample.is_empty());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! [`CrossValidate`](compare::CrossValidate) takes the same `fold_rule` and
//! model controls. These settings give the earlier choices, not always the
//! earlier numbers, since some estimates were corrected. With sampling
//! weights the model-based covariance is refused, so no setting gives the
//! earlier one there.

mod bind;
pub mod compare;
pub mod contrast;
pub mod counterfactual;
mod data;
mod error;
mod fit;
mod glm_part;
pub mod lognormal;
pub mod mtp;
mod newton;
mod predict;
mod prepared;
pub mod preprocess;
mod tidy;
pub mod tweedie;
pub mod two_part;
mod variance;

mod covariance;
mod matrix_ops;
mod spec;
pub(crate) mod utils;

pub(crate) use data::check_columns;
pub use error::Error;
pub use fit::{AttemptDiagnostics, AttemptOutcome, CostModel, FitMetadata, Retry, SolverKind};
pub use spec::{LogNormal, Tweedie, TwoPart};
pub use variance::CostVariance;

/// The data given as numbers, which the specifications' `fit_data` takes,
/// the working memory a caller keeps for many such fits, and the compact
/// designs a bootstrap refits under many weight columns.
///
/// [`CostData`](engine::CostData) and
/// [`LongitudinalData`](engine::LongitudinalData) check their columns once;
/// [`CostData::with_weights`](engine::CostData::with_weights) refits the
/// view of the full sample under another weight column. The prepared
/// designs read a design of indicator columns once into a compact form and
/// refit it under many weight columns, in batches of [`BATCH`](engine::BATCH)
/// at a time. They have no promise beyond that of the crate's version.
pub mod engine {
    pub use crate::data::{CostData, CostDataBuilder, LongitudinalData, LongitudinalDataBuilder};
    pub use crate::matrix_ops::DesignScratch;
    pub use crate::prepared::{
        BATCH, MAX_COLUMNS, PreparedCovariates, PreparedGammaDesign, PreparedGammaFit,
        PreparedPredictionDesign, PreparedScratch, PreparedTwoPartDesign, PreparedTwoPartFit,
    };
    /// The loops over rows of a fit on the calling thread: a fit of the
    /// two-part, Tweedie or log-normal model inside
    /// [`serial::run`] keeps its row blocks to
    /// the thread that runs it, with the same bits, as a bootstrap that
    /// fits its replicates in parallel wants.
    pub use epistat_linalg::serial;
}

// Types of other crates that the public signatures name, so that a caller
// needs no second dependency, and no second version of one, to use them.
pub use epistat_core::spec::{List, Setter};
pub use epistat_core::{
    Bootstrap, Classify, Concept, Glance, InputError, Interval, Matrix, VarianceKind,
};
pub use epistat_glm::Error as GlmError;
pub use epistat_linalg::Error as LinalgError;
pub use epistat_linalg::{Mat, MatRef, design::Coding};
pub use epistat_stats::Error as StatsError;

/// The names a first program needs: the specifications and their choices,
/// the fits, core's prelude, and the [`Terms`](epistat_linalg::design::Terms)
/// and [`Intercept`](epistat_linalg::design::Intercept) of a design.
///
/// ```
/// use epistat_semicontinuous::prelude::*;
///
/// let x: Vec<f64> = (0..12).map(|i| f64::from(i % 4)).collect();
/// let y = [0.0, 2.0, 3.5, 4.0, 0.0, 1.5, 3.0, 5.0, 0.0, 2.5, 0.0, 4.5];
/// let data = Table::builder().col("x", &x).col("y", &y).build()?;
/// let fit = LogNormal::new().outcome("y").terms(Terms::new().numeric("x")).fit(&data)?;
/// assert_eq!(fit.coefficients.len(), 2);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub mod prelude {
    pub use crate::compare::{self, CandidateModel, Compare, CrossValidate, FoldRule};
    pub use crate::contrast::{self, CostContrast};
    pub use crate::lognormal::{self, LogNormalFit};
    pub use crate::mtp::{self, Mtp, MtpFit};
    pub use crate::tweedie::{self, TweedieFit};
    pub use crate::two_part::{self, PartFit, Regularisation, TwoPartFit, TwoPartWarmStart};
    pub use crate::{CostModel, CostVariance, LogNormal, Retry, Tweedie, TwoPart};
    pub use epistat_core::prelude::*;
    pub use epistat_linalg::design::{Intercept, Terms};
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
