//! Standard errors, covariances, confidence intervals and tests for
//! estimators.
//!
//! The crate has fifteen parts. [`influence`] gives covariances from an
//! influence function, with or without clusters, through [`Influence`], and
//! for one estimate its standard error by [`influence::se`]; [`one_step`]
//! corrects a plug-in estimate by the mean of its influence function.
//! [`sandwich`] gives the M-estimator sandwich covariance and its
//! small-sample factors. [`bootstrap()`] refits any estimator on resampled
//! rows or clusters, [`bootstrap_with`] does the same for a statistic the
//! caller computes from the table and the resample counts, and the
//! [`bootstrap`](mod@bootstrap) module also draws multiplier and cluster
//! bootstrap replicates of particular statistics.
//! [`delta`] gives the standard error of a function of estimates by the delta
//! method, with a numerical gradient. [`interval`] turns an estimate and
//! a standard error, or a set of replicates, into a confidence interval.
//! [`wald`] tests that several estimates are jointly zero. [`Clusters`]
//! numbers the clusters the others sum over. [`simultaneous`] gives critical
//! values for bands that cover several estimates at once. [`pooling`] pools
//! an estimate over multiply imputed data sets by Rubin's rules.
//! [`multiplicity`] adjusts p-values for several tests. [`curve`] gives the
//! contrast of a spline term against a reference value, with pointwise or
//! simultaneous bands. [`ranks`] gives confidence sets for the ranks of
//! several estimates and their empirical Bayes shrinkage. [`simulation`]
//! summarises the performance of an estimator over the replicates of a
//! simulation study. [`counterfactual`] averages the predictions of any
//! fit under an intervention on one column ([`standardise`]). The
//! [`prelude`] holds the names a first program uses.
//!
//! The influence function of a mean, its variance with units clustered in
//! pairs, and a 95% interval:
//!
//! ```
//! use epistat_inference::prelude::*;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let x = [2.0, 4.0, 3.0, 7.0, 5.0, 3.0];
//! let mean = x.iter().sum::<f64>() / 6.0;
//! let psi: Vec<f64> = x.iter().map(|v| v - mean).collect();
//! let influence = Influence::from_values(
//!     psi,
//!     Keys::Rows((0..6).collect()),
//!     1,
//!     InfluenceScale::PerUnit,
//!     ClusterRule::SmallSample,
//! )?;
//! let clusters = Clusters::per_row(&[0, 0, 1, 1, 2, 2])?;
//! let variance = influence.variance(Some(&clusters))?;
//! let se = variance.standard_errors()[0].expect("three clusters");
//! let interval = interval::try_normal(mean, se, Level::P95)?;
//! assert!(interval.lower < Some(mean) && Some(mean) < interval.upper);
//! # Ok(())
//! # }
//! ```
//!
//! # Conventions
//!
//! - Influence functions are on one scale, per unit, with
//!   $\hat\theta - \theta \approx \sum_i \psi_i / n$ and variance
//!   $\sum_i \psi_i^2 / n^2$.
//!   [`Influence`] records the [`ClusterRule`] its estimator used.
//! - A confidence level is an `epistat_core::Level` and an interval an
//!   `epistat_core::Interval`, which carries its level.
//! - A randomised call takes an `epistat_core::Bootstrap`, the number of
//!   replicates and a root seed; replicate `r` draws from
//!   `replicate_seed(seed, r)`.
//! - Invalid input is [`Error::Input`] with the shared
//!   `epistat_core::InputError`; [`Error`] implements `epistat_core::Classify`.
//!
//! - An influence function is keyed by the caller's unit codes or, for an
//!   estimator whose data have no unit column, by the rows of its input
//!   ([`KeyedBy`]); clusters looked up by key must be keyed the same way.
//!
//! # Which clusters
//!
//! - [`Clusters::per_unit`] for person-period data: a unit column and a
//!   cluster column, one entry per unit, looked up by unit code.
//! - [`Clusters::per_row`] for data with one row per unit: the cluster of
//!   each row of the estimator's input, looked up by row.
//! - [`Clusters::from_codes`] only with an influence function built by
//!   position from the same rows, since its entries are matched by position.
//!
//! Clusters are numbered in a fixed order (sorted code order for
//! [`Clusters::from_codes`], [`Clusters::per_unit`] and [`Clusters::per_row`],
//! sorted label order for [`Clusters::from_sorted_labels`], first appearance
//! for [`Clusters::from_labels_first_seen`]) and every sum runs in a fixed
//! order, so results do not depend on hashing or on the number of threads.
//! Each module documents its formulas, edge cases and references.
//!
//! ## From R
//!
//! | R | epistat |
//! |---|---|
//! | `sandwich::vcovHC(fit, type = "HC1")` | [`sandwich::SandwichType::Hc1`] without clusters, with [`sandwich::covariance`] |
//! | `sandwich::vcovCL(fit, cluster = g, type = "HC1")` | [`sandwich::SandwichType::Hc1`] with clusters |
//! | `sandwich::vcovCL(fit, cluster = g, type = "HC0", cadjust = TRUE)` | [`sandwich::SandwichType::ClusterCount`] |
//! | `sandwich::vcovCL(fit, cluster = g, type = "HC0", cadjust = FALSE)` | [`sandwich::SandwichType::Unadjusted`] |
//! | `stats::p.adjust(p, "holm")` | [`multiplicity::adjust`]`(&p, Adjustment::Holm, None)` |
//! | `mice::pool(fit)` for one coefficient | [`pooling::rubin`] with a [`Dfcom`] |
//! | `boot::boot(data, statistic, R)` refitting a model | [`bootstrap()`] with [`Resample::rows`] |
//! | `boot::boot(data, statistic, R)` with a statistic of one's own | [`bootstrap_with`] |
//! | `car::deltaMethod(fit, "b1 / b2")`, `msm::deltamethod` | [`delta_method()`] |
//! | `numDeriv::grad(f, x)` | [`delta::gradient`] |
//! | `stdReg::stdGlm(fit, data, X = "a")` for one value of `a` | [`standardise`] with an [`Intervention`] |
//! | `sd(psi) / sqrt(length(psi))` | [`influence::se`] |
//! | `mice::D1(fit1, fit0)` | [`pooling::d1`] |
//! | `quantile(x, c(0.025, 0.975), type = 7)` | [`interval::percentile`] with [`interval::Percentile::Type7`] |
//! | `rowsum(x, g, reorder = TRUE)` cluster order | [`Clusters::from_sorted_labels`] |
//! | `Epi::ci.lin` or `rms::Predict` against a reference | [`curve::contrast_curve`] |
//! | `rsimsum::simsum(data, estvarname, se, true)` | [`simulation::summarise`] |
#![warn(missing_docs)]

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

pub mod bootstrap;
mod clusters;
pub mod counterfactual;
pub mod curve;
pub mod delta;
pub mod influence;
mod input;
pub mod interval;
pub mod multiplicity;
pub mod one_step;
pub mod pooling;
pub mod ranks;
pub mod sandwich;
pub mod simulation;
pub mod simultaneous;
pub mod wald;

pub use bootstrap::{Replicates, Resample, bootstrap, bootstrap_with};
pub use clusters::Clusters;
pub use counterfactual::standardise;
pub use delta::delta_method;
pub use influence::{ClusterRule, Influence, InfluenceScale, KeyedBy, Keys};
pub use input::CovarianceInput;
pub use pooling::{Dfcom, rubin};
pub use sandwich::SandwichType;

// Types of other crates that the public signatures name, so that a caller
// needs no second dependency, and no second version of one, to use them.
pub use epistat_core::spec::{List, Setter};
pub use epistat_core::{Classify, Concept, ErrorKind, FitError, InputError, Refusal, SkippedCell};
pub use epistat_core::{Intervention, Prediction, Setting};
pub use epistat_linalg::basis::Basis;
pub use epistat_linalg::{Attempt, Error as LinalgError, Mat, MatRef};
pub use epistat_stats::Error as StatsError;

use epistat_core::check;

/// The ways an inference routine can refuse its input or fail.
///
/// Invalid input is [`Error::Input`] with the shared [`InputError`], so a
/// column of the wrong length or a NaN replicate is reported as it is in every
/// other epistat crate. The other variants are failures of the computation on
/// accepted input. [`Classify`] gives a binding the concept, its kind and the
/// crate the error comes from.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum Error {
    /// The input cannot be used.
    #[error(transparent)]
    Input(#[from] InputError),
    /// `fit.numerical`: the result is NaN or infinite.
    #[error("the result is not finite")]
    NotFinite,
    /// `fit.numerical`: the quantity asked for could not be computed on
    /// this input, as a delta method whose function is not finite at the
    /// estimates.
    #[error("{what} could not be computed: {reason}")]
    Numerical {
        /// The quantity.
        what: &'static str,
        /// Why it is undefined.
        reason: &'static str,
    },
    /// `input.domain`: a covariance matrix is not symmetric.
    #[error("a covariance matrix is not symmetric")]
    NotSymmetric,
    /// `unsupported.option`: something the specification does not do.
    #[error("{what} is not supported: {reason}")]
    Unsupported {
        /// What was asked for.
        what: &'static str,
        /// Why it is not there.
        reason: &'static str,
    },
    /// `input.length`: too few imputed data sets for a test of several
    /// parameters.
    #[error("{what} needs k (m - 1) > 4, with k = {k} parameters and m = {m} data sets")]
    Imputations {
        /// The method that needs more data sets.
        what: &'static str,
        /// The number of parameters.
        k: usize,
        /// The number of imputed data sets.
        m: usize,
    },
    /// `input.domain`: clusters looked up by key are keyed otherwise than the
    /// influence function they cluster: by unit codes against rows, or by
    /// rows against unit codes.
    #[error(
        "the influence function is keyed by {influence} and the clusters by {clusters}: \
         build the clusters with Clusters::per_unit for unit codes or Clusters::per_row \
         for rows, or give them by position"
    )]
    KeyMismatch {
        /// The keys of the influence function.
        influence: KeyedBy,
        /// The keys of the clusters.
        clusters: KeyedBy,
    },
    /// A linear system could not be solved; linalg's code.
    #[error(transparent)]
    Solve(#[from] epistat_linalg::Error),
    /// A fixed-point sum met a term or reached a total it cannot hold, or a
    /// sum by cluster met a term that is not finite; stats' code.
    #[error(transparent)]
    Sum(epistat_stats::Error),
    /// A result refused under the acceptance rule, such as a bootstrap with
    /// failed replicates; the code of its concern.
    #[error(transparent)]
    Refused(#[from] Refusal),
}

impl Classify for Error {
    fn code(&self) -> Concept {
        match self {
            Self::Input(error) => error.code(),
            Self::NotFinite | Self::Numerical { .. } => Concept::Numerical,
            Self::NotSymmetric | Self::KeyMismatch { .. } => Concept::Domain,
            Self::Imputations { .. } => Concept::Length,
            Self::Unsupported { .. } => Concept::UnsupportedOption,
            Self::Solve(error) => error.code(),
            Self::Sum(error) => error.code(),
            Self::Refused(refusal) => refusal.code(),
        }
    }

    /// `"epistat-inference"`, or for a wrapped error of linalg or stats, or
    /// a refusal, the crate that raised it.
    fn origin(&self) -> &'static str {
        match self {
            Self::Solve(error) => error.origin(),
            Self::Sum(error) => error.origin(),
            Self::Refused(refusal) => refusal.origin(),
            _ => ORIGIN,
        }
    }
}

impl<F> From<FitError<F, Self>> for Error {
    fn from(error: FitError<F, Self>) -> Self {
        error.into_error()
    }
}

/// The crate name every error raised here reports as its origin.
const ORIGIN: &str = "epistat-inference";

fn check_length(what: &'static str, expected: usize, found: usize) -> Result<(), Error> {
    Ok(check::same_length(what, expected, found)?)
}

fn empty(what: &'static str) -> Error {
    Error::Input(InputError::Empty { what })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn errors_name_their_documented_concepts() {
        let cases = [
            (Error::NotFinite, Concept::Numerical),
            (
                Error::Numerical {
                    what: "the delta method",
                    reason: "the function is not finite",
                },
                Concept::Numerical,
            ),
            (Error::NotSymmetric, Concept::Domain),
            (
                Error::Imputations {
                    what: "D1",
                    k: 1,
                    m: 2,
                },
                Concept::Length,
            ),
            (
                Error::KeyMismatch {
                    influence: KeyedBy::Rows,
                    clusters: KeyedBy::Units,
                },
                Concept::Domain,
            ),
        ];
        epistat_testkit::assert_concepts(&cases);
        let own: Vec<Error> = cases.iter().map(|(error, _)| error.clone()).collect();
        epistat_testkit::assert_concepts_documented(include_str!("lib.rs"), &own);
        epistat_testkit::assert_origin(ORIGIN, &own);
        assert_eq!(Error::NotFinite.kind(), ErrorKind::Numerical);
        assert_eq!(Error::NotSymmetric.kind(), ErrorKind::Input);
        let input = Error::from(InputError::Empty { what: "x" });
        assert_eq!(
            (input.kind(), input.code()),
            (ErrorKind::Input, Concept::Empty)
        );
        // A wrapped error keeps the code and the origin of the crate that
        // raised it.
        let solve = Error::Solve(epistat_linalg::Error::Singular);
        assert_eq!(
            (solve.code(), solve.origin()),
            (Concept::Singular, "epistat-linalg")
        );
        let sum = Error::Sum(epistat_stats::Error::FixedPointOverflow { places: 15 });
        assert_eq!(
            (sum.code(), sum.origin()),
            (Concept::Domain, "epistat-stats")
        );
    }

    /// Crates that wrap this error stay under clippy's 128-byte
    /// `result_large_err` threshold.
    #[test]
    fn the_error_stays_small() {
        assert!(size_of::<Error>() <= 80, "{}", size_of::<Error>());
    }
}

/// The names a first program uses: the bootstrap driver, the delta method,
/// Rubin's rules, the influence function and its clusters, the modules that
/// turn them into variances and intervals, the main result types, and core's
/// prelude.
///
/// ```
/// use epistat_inference::prelude::*;
///
/// let p = [0.01, 0.04, 0.03];
/// let adjusted = multiplicity::adjust(&p, Adjustment::Holm, None)?;
/// assert!((adjusted[1] - 0.06).abs() < 1e-15);
/// # Ok::<(), epistat_inference::Error>(())
/// ```
pub mod prelude {
    pub use crate::curve::{Band, ContrastCurve, CurvePoint};
    pub use crate::interval::Percentile;
    pub use crate::multiplicity::Adjustment;
    pub use crate::pooling::{
        MultiMethod, MultiTest, NegativeRiv, Pooled, PooledOnScale, PooledVector, Transform,
    };
    pub use crate::sandwich::SandwichType;
    pub use crate::simultaneous::MultiplierBands;
    pub use crate::{
        ClusterRule, Clusters, CovarianceInput, Dfcom, Influence, InfluenceScale, KeyedBy, Keys,
        Replicates, Resample, bootstrap, bootstrap_with, curve, delta, delta_method, influence,
        interval, multiplicity, pooling, rubin, sandwich, simultaneous, wald,
    };
    pub use epistat_core::prelude::*;
}
