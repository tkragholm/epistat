//! The one error of the crate.
//!
//! Every fit, comparison and summary returns [`Error`]. Invalid input is
//! [`Error::Input`] with the shared [`InputError`], checked once where it
//! enters: [`CostData`](crate::CostData) and
//! [`LongitudinalData`](crate::LongitudinalData) check the columns, and each
//! entry point checks its options. The other variants are failures of the
//! computation on accepted input. [`Classify`] gives a binding the concept
//! and the crate that raised it.
//!
//! A fit that does not converge, or whose logit part is separated, comes
//! back with the fit inside [`FitError::Refused`], unless its
//! [`FitPolicy`](epistat_core::FitPolicy) accepts it. Under
//! [`Retry::Ridge`](crate::Retry::Ridge) a fit that does not converge or
//! ends in [`Error::Saturated`], [`Error::Singular`] or [`Error::NotFinite`]
//! is retried with a stronger ridge; every other error ends the fit at once.

use epistat_core::{
    Classify, CoefficientError, Concept, FitError, InputError, Refusal, VarianceKind,
};

/// Why a model could not be fitted or a summary could not be formed.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum Error {
    /// The input cannot be used: a column of the wrong length, a value that
    /// is not finite, a negative outcome or weight, an option outside its
    /// range.
    #[error(transparent)]
    Input(#[from] InputError),
    /// `input.domain`: an option, or a combination of options, is not
    /// valid as a whole, such as a prior with a variance of zero.
    #[error("invalid {what}")]
    Invalid {
        /// What is invalid.
        what: &'static str,
    },
    /// `input.empty`: no outcome is positive, so the
    /// positive part has nothing to fit.
    #[error("no outcome is positive")]
    NoPositiveOutcome,
    /// `input.role`: the family random effects were asked
    /// for and the data have no family codes.
    #[error("the family random effects need the family of each row")]
    MissingFamilies,
    /// `unsupported.option`: the options ask for something the model
    /// does not do, such as weights in the log-normal model or an elastic net
    /// on a compact design.
    #[error("not available: {what}")]
    Unsupported {
        /// What was asked for.
        what: &'static str,
    },
    /// `fit.not_converged`: an iteration with no result of its own to
    /// return did not meet its convergence rule: a compact refit of the
    /// [`engine`](crate::engine), whose caller runs the dense fit instead,
    /// or the starting fit of the sampler. A dense fit that does not
    /// converge is refused with the fit inside.
    #[error("no convergence in {iterations} iterations")]
    NotConverged {
        /// The iterations run.
        iterations: usize,
    },
    /// `fit.numerical`: the converged linear predictor reached the
    /// bound of the log link, so the predictions are no longer multiplicative
    /// in the covariates.
    #[error("the linear predictor reached the bound of the log link")]
    Saturated,
    /// `fit.singular`: a linear system of the fit could not be
    /// solved.
    #[error("a linear system could not be solved")]
    Singular,
    /// `fit.singular`: the information matrix of a compact
    /// fit is too close to singular for the compact products to be trusted; the
    /// dense fit can still be run.
    #[error("the information matrix is too close to singular for a compact fit")]
    IllConditioned,
    /// `fit.numerical`: a solve or an iterate gave values that are
    /// not finite.
    #[error("the fit gave values that are not finite")]
    NotFinite,
    /// `fit.cells_failed`: more replicates of a bootstrap
    /// failed than were allowed.
    #[error("{failures} bootstrap replicates failed, more than the {allowed} allowed")]
    TooManyFailures {
        /// The replicates that failed.
        failures: usize,
        /// The failures allowed.
        allowed: usize,
    },
    /// `fit.numerical`: a chain kept fewer draws than a
    /// convergence summary needs.
    #[error("a chain kept {found} draws, fewer than the {minimum} needed")]
    TooFewDraws {
        /// The fewest draws needed.
        minimum: usize,
        /// The fewest draws any chain kept.
        found: usize,
    },
    /// `unsupported.option`: a coefficient table asked for a
    /// covariance the fit did not compute, such as the sandwich from a fit with
    /// a model-based covariance, any covariance from a fit with
    /// [`CostVariance::None`](crate::CostVariance::None), or a covariance that is
    /// undefined at the estimate.
    #[error("the fit has no {asked} covariance")]
    NoCovariance {
        /// The covariance asked for.
        asked: VarianceKind,
    },
    /// A weighted product of the design was refused.
    #[error(transparent)]
    Linalg(#[from] epistat_linalg::Error),
    /// A coefficient table could not be formed.
    #[error(transparent)]
    Stats(#[from] epistat_stats::Error),
    /// A generalised linear model of epistat-glm refused its input, such as
    /// a response outside its family's support.
    #[error(transparent)]
    Glm(#[from] epistat_glm::Error),
    /// A coefficient that a [`Tidy`](epistat_core::Tidy) method asked for by
    /// name is not in the fit.
    #[error(transparent)]
    Coefficient(#[from] CoefficientError),
    /// A fit that its [`FitPolicy`](epistat_core::FitPolicy) refused, with
    /// the concerns that refused it: the fit itself, a candidate of a
    /// comparison, a replicate of a bootstrap, or a compact refit whose
    /// logit part is separated.
    #[error(transparent)]
    Refused(Box<Refusal>),
}

impl From<Refusal> for Error {
    fn from(error: Refusal) -> Self {
        Self::Refused(Box::new(error))
    }
}

impl Error {
    /// Whether a stronger ridge can be expected to help: the failures that
    /// [`Retry::Ridge`](crate::Retry::Ridge) retries, beside a fit that did
    /// not converge.
    pub(crate) const fn is_retryable(&self) -> bool {
        matches!(
            self,
            Self::NotConverged { .. } | Self::Saturated | Self::Singular | Self::NotFinite
        )
    }
}

impl Classify for Error {
    fn code(&self) -> Concept {
        match self {
            Self::Input(error) => error.code(),
            Self::Linalg(error) => error.code(),
            Self::Stats(error) => error.code(),
            Self::Glm(error) => error.code(),
            Self::Coefficient(error) => error.code(),
            Self::Refused(refusal) => refusal.code(),
            Self::Invalid { .. } => Concept::Domain,
            Self::NoPositiveOutcome => Concept::Empty,
            Self::MissingFamilies => Concept::Role,
            Self::Unsupported { .. } | Self::NoCovariance { .. } => Concept::UnsupportedOption,
            Self::NotConverged { .. } => Concept::NotConverged,
            Self::Singular | Self::IllConditioned => Concept::Singular,
            Self::TooManyFailures { .. } => Concept::CellsFailed,
            Self::Saturated | Self::NotFinite | Self::TooFewDraws { .. } => Concept::Numerical,
        }
    }

    /// `"epistat-semicontinuous"`, or for a wrapped error of another crate,
    /// or a refusal, the crate that raised it.
    fn origin(&self) -> &'static str {
        match self {
            Self::Linalg(error) => error.origin(),
            Self::Stats(error) => error.origin(),
            Self::Glm(error) => error.origin(),
            Self::Coefficient(error) => error.origin(),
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
pub(crate) const ORIGIN: &str = "epistat-semicontinuous";

/// A value outside `domain`, as [`InputError::Domain`].
pub(crate) fn domain(what: &'static str, value: f64, domain: &'static str) -> Error {
    InputError::Domain {
        what,
        value,
        domain,
        row: None,
    }
    .into()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Results that carry the error stay small enough to pass by value:
    /// the large payloads are boxed.
    #[test]
    fn the_error_is_small() {
        assert!(
            std::mem::size_of::<Error>() <= 88,
            "{}",
            std::mem::size_of::<Error>()
        );
    }

    #[test]
    fn each_variant_has_its_concept_and_origin() {
        let own = [
            (Error::Invalid { what: "priors" }, Concept::Domain),
            (Error::NoPositiveOutcome, Concept::Empty),
            (Error::MissingFamilies, Concept::Role),
            (
                Error::Unsupported { what: "weights" },
                Concept::UnsupportedOption,
            ),
            (
                Error::NotConverged { iterations: 50 },
                Concept::NotConverged,
            ),
            (Error::Saturated, Concept::Numerical),
            (Error::Singular, Concept::Singular),
            (Error::IllConditioned, Concept::Singular),
            (Error::NotFinite, Concept::Numerical),
            (
                Error::TooManyFailures {
                    failures: 51,
                    allowed: 50,
                },
                Concept::CellsFailed,
            ),
            (
                Error::TooFewDraws {
                    minimum: 4,
                    found: 2,
                },
                Concept::Numerical,
            ),
            (
                Error::NoCovariance {
                    asked: VarianceKind::Robust,
                },
                Concept::UnsupportedOption,
            ),
        ];
        for (error, concept) in &own {
            assert_eq!(error.code(), *concept, "{error:?}");
            assert_eq!(error.origin(), ORIGIN, "{error:?}");
        }
        assert_eq!(
            Error::from(InputError::Empty { what: "y" }).code(),
            Concept::Empty
        );
        let glm = Error::Glm(epistat_glm::Error::Singular);
        assert_eq!(glm.code(), Concept::Singular);
        assert_eq!(glm.origin(), "epistat-glm");
        let diagnostics = epistat_core::Diagnostics::new(epistat_core::Acceptances::none());
        let separated = Error::from(Refusal::new(
            epistat_core::Concern::Separation,
            ORIGIN,
            diagnostics,
        ));
        assert_eq!(separated.code(), Concept::Separation);
        assert_eq!(separated.origin(), ORIGIN);
    }

    #[test]
    fn only_numerical_failures_of_the_iteration_are_retried() {
        assert!(Error::NotConverged { iterations: 1 }.is_retryable());
        assert!(Error::Saturated.is_retryable());
        assert!(Error::Singular.is_retryable());
        assert!(Error::NotFinite.is_retryable());
        assert!(!Error::NoPositiveOutcome.is_retryable());
        assert!(!Error::Linalg(epistat_linalg::Error::Singular).is_retryable());
    }
}
