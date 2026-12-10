//! The one error of the crate.
//!
//! Invalid input is [`Error::Input`] with the shared [`InputError`], so a
//! column of the wrong length or a negative weight is reported as in every
//! other epistat crate. The input errors whose payload the shared type cannot
//! carry, such as the row of a response outside the family's support, have
//! variants of their own. The other variants are failures of the computation
//! on accepted input. [`Classify`] gives a binding the concept and the crate
//! that raised the error.

use epistat_core::{Classify, CoefficientError, Concept, FitError, InputError, Refusal};

/// Why a mixed model could not be fitted or evaluated.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum Error {
    /// The input cannot be used: a column of the wrong length, a value that
    /// is not finite, a weight that is negative (or, for the linear model,
    /// not positive), a control or a parameter outside its range, a role
    /// that is not set or names a column the table does not have.
    #[error(transparent)]
    Input(#[from] InputError),
    /// `input.domain`: a response lies outside the support of the family.
    #[error("response {row} is {value}, outside the family's support")]
    Response {
        /// The row.
        row: usize,
        /// The response.
        value: f64,
    },
    /// `fit.singular`: the columns of the design are linearly dependent, so
    /// the fixed effects are not identified.
    #[error("the design matrix does not have full column rank")]
    RankDeficient,
    /// `unsupported.option`: the model does not fit what was asked: a family
    /// and link other than the binomial with the logit and the Poisson with
    /// the log, a random slope in a generalised linear mixed model, weights
    /// of a kind other than prior weights, or a robust covariance.
    #[error("not available: {what}")]
    Unsupported {
        /// What was asked for.
        what: &'static str,
    },
    /// `fit.numerical`: the conditional mode of a cluster could not be
    /// found.
    #[error("the conditional mode of cluster {cluster} did not converge")]
    Mode {
        /// The cluster, as its position among the groups in code order.
        cluster: usize,
    },
    /// `fit.numerical`: the criterion is not finite at the start of the
    /// optimisation.
    #[error("the criterion is not finite at the starting values")]
    NotFiniteStart,
    /// The starting fit without random effects failed.
    #[error(transparent)]
    Start(#[from] epistat_glm::Error),
    /// The design could not be built from the terms and the table.
    #[error(transparent)]
    Design(epistat_linalg::Error),
    /// A small dense system could not be formed.
    #[error(transparent)]
    Linalg(#[from] epistat_linalg::Error),
    /// A coefficient table could not be formed.
    #[error(transparent)]
    Table(epistat_stats::Error),
    /// A coefficient asked for by name is not in the fit's table, or has no
    /// estimate or ratio.
    #[error(transparent)]
    Coefficient(#[from] CoefficientError),
    /// A fit was refused for a concern its specification does not accept,
    /// such as non-convergence; the refused fit itself is in the
    /// [`FitError`] the fit returned.
    #[error(transparent)]
    Refused(Box<Refusal>),
}

impl From<Refusal> for Error {
    fn from(error: Refusal) -> Self {
        Self::Refused(Box::new(error))
    }
}

impl Classify for Error {
    fn code(&self) -> Concept {
        match self {
            Self::Input(error) => error.code(),
            Self::Start(error) => error.code(),
            Self::Design(error) | Self::Linalg(error) => error.code(),
            Self::Table(error) => error.code(),
            Self::Coefficient(error) => error.code(),
            Self::Refused(refusal) => refusal.code(),
            Self::Response { .. } => Concept::Domain,
            Self::RankDeficient => Concept::Singular,
            Self::Unsupported { .. } => Concept::UnsupportedOption,
            Self::Mode { .. } | Self::NotFiniteStart => Concept::Numerical,
        }
    }

    /// `"epistat-mixed"`, or for a wrapped error of another crate, or a
    /// refusal, the crate that raised it.
    fn origin(&self) -> &'static str {
        match self {
            Self::Start(error) => error.origin(),
            Self::Design(error) | Self::Linalg(error) => error.origin(),
            Self::Table(error) => error.origin(),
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
pub(crate) const ORIGIN: &str = "epistat-mixed";

/// A convergence tolerance is positive and finite.
pub(crate) fn tolerance(value: f64) -> Result<(), Error> {
    Ok(epistat_core::check::positive("tolerance", value)?)
}

/// An iteration limit is at least 1.
pub(crate) const fn iterations(value: usize) -> Result<(), Error> {
    if value >= 1 {
        Ok(())
    } else {
        Err(Error::Input(InputError::Domain {
            what: "max_iterations",
            value: 0.0,
            domain: "at least 1",
            row: None,
        }))
    }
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
            (
                Error::Response {
                    row: 0,
                    value: -1.0,
                },
                Concept::Domain,
            ),
            (
                Error::Unsupported { what: "a link" },
                Concept::UnsupportedOption,
            ),
            (Error::RankDeficient, Concept::Singular),
            (Error::Mode { cluster: 3 }, Concept::Numerical),
            (Error::NotFiniteStart, Concept::Numerical),
        ];
        for (error, concept) in &own {
            assert_eq!(error.code(), *concept, "{error:?}");
            assert_eq!(error.origin(), ORIGIN, "{error:?}");
        }
        let errors: Vec<Error> = own.iter().map(|(error, _)| error.clone()).collect();
        epistat_testkit::assert_concepts_documented(include_str!("error.rs"), &errors);
        assert_eq!(
            Error::from(InputError::Empty { what: "x" }).code(),
            Concept::Empty
        );
        let linalg = Error::Linalg(epistat_linalg::Error::Singular);
        assert_eq!(linalg.code(), Concept::Singular);
        assert_eq!(linalg.origin(), "epistat-linalg");
        let unconverged = Error::from(Refusal::new(
            epistat_core::Concern::NonConvergence,
            ORIGIN,
            epistat_core::Diagnostics::new(epistat_core::Acceptances::none())
                .with_convergence(false, 200),
        ));
        assert_eq!(unconverged.code(), Concept::NotConverged);
        assert_eq!(unconverged.origin(), ORIGIN);
        assert_eq!(tolerance(0.0).map_err(|e| e.code()), Err(Concept::Domain));
        assert_eq!(iterations(0).map_err(|e| e.code()), Err(Concept::Domain));
    }
}
