//! How much can parallel trends fail before an event study's conclusion
//! changes? The sensitivity analysis of Rambachan and Roth \[1\] in
//! [`honest`], and the power of the pre-trends test with the bias after
//! passing it, after Roth \[2\], in [`pretrends`].
//!
//! Both take an [`EventStudy`]: the coefficients by period relative to
//! treatment, their covariance and the reference period, from any estimator.
//! epistat-did's `AttGt::event_study` and its fixed-effects estimators
//! return one. The restrictions compare neighbouring periods, so
//! [`honest`] refuses an event study whose relative periods, with the
//! reference among them, are not consecutive
//! ([`EventStudy::is_consecutive`](epistat_core::EventStudy::is_consecutive)).
//! The [`prelude`] holds the names a first program needs.
//!
//! ```
//! use epistat_honestdid::prelude::*;
//!
//! // Three pre-treatment and two post-treatment coefficients, reference -1.
//! let variances = [0.04, 0.04, 0.04, 0.05, 0.06];
//! let covariance: Vec<f64> = (0..25)
//!     .map(|i| if i / 5 == i % 5 { variances[i / 5] } else { 0.005 })
//!     .collect();
//! let study = EventStudy::new(
//!     vec![0.02, -0.03, 0.01, 0.4, 0.5],
//!     Covariance::from_values(5, &covariance)?,
//!     vec![-4, -3, -2, 0, 1],
//!     -1,
//! )?;
//! let target = Target::Average { first: 0, last: 1 };
//! let original = honest::original(&study, &target, Level::default())?;
//! // The C-LF hybrid, HonestDiD's method under the relative-magnitude
//! // restriction, draws its critical value; these are HonestDiD's 1,000
//! // draws from seed 0.
//! let summary = Sensitivity::new(Restriction::RelativeMagnitude {
//!     mbar: Grid::Values(vec![0.0, 0.5, 1.0]),
//!     bound: RmBound::ParallelTrends,
//! })
//! .method(SensitivityMethod::ConditionalLeastFavourable(Bootstrap::new(1_000, Seed(0))))
//! .fit(&study, &target)?;
//! assert!(original.lower().is_some());
//! assert_eq!(summary.rows.len(), 3);
//! // The largest Mbar of the grid up to which every interval excludes zero.
//! let _ = summary.breakdown();
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! ## From R
//!
//! | R | epistat |
//! |---|---|
//! | `HonestDiD::constructOriginalCS(betahat, sigma, numPrePeriods, numPostPeriods, l_vec)` | [`honest::original`]`(&study, &target, level)` on an [`EventStudy`] |
//! | `createSensitivityResults(..., Mvec = M)` | [`Sensitivity`](honest::Sensitivity)`::new(`[`Restriction::Smoothness`](honest::Restriction::Smoothness)` { m: `[`Grid::Values`](honest::Grid::Values)`(M) }).fit(&study, &target)` |
//! | `createSensitivityResults_relativeMagnitudes(..., Mbarvec = Mbar)` | [`Sensitivity`](honest::Sensitivity) with [`Restriction::RelativeMagnitude`](honest::Restriction::RelativeMagnitude) and `.method(SensitivityMethod::ConditionalLeastFavourable(Bootstrap::new(1_000, Seed(0))))` for R's draws |
//! | `l_vec`, the target of the post-treatment coefficients | [`Target::Weights`](honest::Target::Weights), [`Target::Period`](honest::Target::Period) or [`Target::Average`](honest::Target::Average) |
//! | `biasDirection`, `monotonicityDirection` | [`Shape::Sign`](honest::Shape::Sign), [`Shape::Monotone`](honest::Shape::Monotone) |
//! | `method` | [`SensitivityMethod`](honest::SensitivityMethod) |
//! | `pretrends::pretrends(betahat, sigma, tVec, referencePeriod, deltatrue)` | [`Pretrends`](pretrends::Pretrends) with [`Violation::Delta`](pretrends::Violation::Delta) |
//! | `pretrends::slope_for_power(sigma, targetPower, tVec, referencePeriod)` | [`Pretrends`](pretrends::Pretrends) with [`Violation::Power`](pretrends::Violation::Power) |
//!
//! A summary whose programs ended almost solved is refused unless
//! `.solver(Solver::AcceptAlmostSolved)` is set, and each row says how its
//! programs ended ([`RowStatus`](honest::RowStatus)).
//!
//! # References
//!
//! 1. Rambachan A, Roth J. A more credible approach to parallel trends. Rev
//!    Econ Stud 2023;90(5):2555-91. doi:10.1093/restud/rdad018
//! 2. Roth J. Pretest with caution: event-study estimates after testing for
//!    parallel trends. Am Econ Rev Insights 2022;4(3):305-22.
//!    doi:10.1257/aeri.20210236
//!
//! [`EventStudy`]: epistat_core::EventStudy
#![warn(missing_docs)]

mod error;
pub mod honest;
pub mod pretrends;
mod sensitivity;
#[cfg(test)]
mod tests;
mod util;

pub use error::{Error, SolverStatus};
pub use honest::{JointPath, Sensitivity};
pub use pretrends::Pretrends;

// Types of other crates that the public signatures name, so that a caller
// needs no second dependency, and no second version of one, to use them.
pub use epistat_core::{Classify, Concept, ErrorKind, FitError, InputError, Solver};
pub use epistat_inference::Error as InferenceError;
pub use epistat_optim::Error as OptimError;

/// The names a first program needs: the two entry modules, their options,
/// restrictions and targets, and the `epistat_core` types their signatures
/// use.
///
/// ```
/// use epistat_honestdid::prelude::*;
///
/// let study = EventStudy::new(
///     vec![0.01, -0.02, 0.3],
///     Covariance::from_values(3, &[0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.02])?,
///     vec![-3, -2, 0],
///     -1,
/// )?;
/// let original = honest::original(&study, &Target::Period(0), Level::P95)?;
/// assert!(original.lower() < Some(0.3) && original.upper() > Some(0.3));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub mod prelude {
    pub use crate::honest::{
        self, BiasDirection, Breakdown, Calibration, Directions, FirstStage, Grid, JointMethod,
        JointPath, Monotonicity, OneSided, Restriction, RmBound, RowStatus, Sensitivity,
        SensitivityMethod, SensitivityRow, SensitivitySummary, Shape, Target,
    };
    pub use crate::pretrends::{self, Critical, PretrendAnalysis, Pretrends, Violation};
    pub use epistat_core::{
        Bootstrap, Covariance, Estimate, EventStudy, Fitted, Interval, Level, Seed, Solver,
    };
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
