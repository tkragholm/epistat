//! The error of the crate.
//!
//! [`Error`] says why an event study, a target or the options could not be
//! used ([`Error::Input`], with the shared [`InputError`] that every epistat
//! crate reports), which combination of restriction and method the analysis
//! does not do ([`Error::Unsupported`]), or why the computation failed on
//! accepted input. [`Classify`] gives a binding the concept and the crate
//! that raised it.

use epistat_core::{Classify, Concept, FitError, InputError, Refusal};

/// Why a sensitivity analysis or a pre-trend power calculation failed.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum Error {
    /// An event study, a target or an option that cannot be used: a target
    /// of the wrong length or with no non-zero weight, a period that is not
    /// in the event study, a sensitivity value that is negative or not
    /// finite, a covariance entry that is undefined, too few pre-treatment
    /// coefficients.
    #[error(transparent)]
    Input(#[from] InputError),
    /// `unsupported.combination`: the restriction, its variant and the method do
    /// not go together, such as the fixed-length interval under a
    /// relative-magnitude restriction.
    #[error("not available: {what}")]
    Unsupported {
        /// What was asked for.
        what: &'static str,
    },
    /// `input.domain`: a covariance block that must be
    /// positive definite is not.
    #[error("the covariance of the {what} is not positive definite")]
    NotPositiveDefinite {
        /// The block.
        what: &'static str,
    },
    /// `fit.numerical`: no slope in the search interval gives the pre-test
    /// the requested power.
    #[error("no slope in [0, {upper}] has power {target}; the power there is {power_at_upper}")]
    NoSlope {
        /// The requested power.
        target: f64,
        /// The upper end of the search interval.
        upper: f64,
        /// The power at the upper end.
        power_at_upper: f64,
    },
    /// `fit.undefined`: the pre-test passes with probability
    /// zero under the hypothesised violation, so the means after passing it are
    /// undefined.
    #[error("the pre-test passes with probability zero")]
    PassProbabilityZero,
    /// `fit.infeasible` for an infeasible program, `fit.numerical`
    /// otherwise: a linear or conic program of the analysis did not
    /// solve.
    #[error("the {program} program did not solve: {status}")]
    Solver {
        /// The program.
        program: &'static str,
        /// How the solver ended.
        status: SolverStatus,
    },
    /// `fit.numerical`: a critical value or quantile of the analysis
    /// could not be found.
    #[error("the {what} could not be computed")]
    CriticalValue {
        /// The critical value.
        what: &'static str,
    },
    /// `fit.numerical`: a variance, direction or basis that must be
    /// non-degenerate is not, such as a target whose variance is zero.
    #[error("degenerate: {what}")]
    Degenerate {
        /// What is degenerate.
        what: &'static str,
    },
    /// `fit.numerical`: the conditional test accepted no value
    /// of its grid, so the confidence set is empty at that grid.
    #[error("the conditional test accepted no value of the grid")]
    NoAcceptedValues,
    /// `fit.numerical`: internal objects of the analysis disagree; a
    /// defect of the crate.
    #[error("internal inconsistency: {what}")]
    Internal {
        /// What disagrees.
        what: &'static str,
    },
    /// A simulated critical value failed.
    #[error(transparent)]
    Inference(Box<epistat_inference::Error>),
    /// A program or optimisation of epistat-optim failed.
    #[error(transparent)]
    Optim(Box<epistat_optim::Error>),
    /// A result the analysis refuses to return as trusted, such as rows
    /// whose programs ended almost solved; the
    /// [`FitError`](epistat_core::FitError) the call returned holds it.
    #[error(transparent)]
    Refused(Box<Refusal>),
}

impl From<epistat_inference::Error> for Error {
    fn from(error: epistat_inference::Error) -> Self {
        Self::Inference(Box::new(error))
    }
}

impl From<epistat_optim::Error> for Error {
    fn from(error: epistat_optim::Error) -> Self {
        Self::Optim(Box::new(error))
    }
}

impl From<Refusal> for Error {
    fn from(error: Refusal) -> Self {
        Self::Refused(Box::new(error))
    }
}

/// How a linear or conic program ended without a solution.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolverStatus {
    /// The solver could not be set up for the program.
    Setup,
    /// The program is infeasible.
    Infeasible,
    /// The program is unbounded.
    Unbounded,
    /// The solver stopped without a solution: too many iterations,
    /// insufficient progress or a numerical error.
    NotConverged,
}

impl std::fmt::Display for SolverStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Setup => "the solver could not be set up",
            Self::Infeasible => "infeasible",
            Self::Unbounded => "unbounded",
            Self::NotConverged => "stopped without a solution",
        })
    }
}

impl Classify for Error {
    fn code(&self) -> Concept {
        match self {
            Self::Input(error) => error.code(),
            Self::Unsupported { .. } => Concept::UnsupportedCombination,
            Self::NotPositiveDefinite { .. } => Concept::Domain,
            Self::Solver {
                status: SolverStatus::Infeasible,
                ..
            } => Concept::Infeasible,
            Self::PassProbabilityZero => Concept::Undefined,
            Self::NoSlope { .. }
            | Self::Solver { .. }
            | Self::CriticalValue { .. }
            | Self::Degenerate { .. }
            | Self::NoAcceptedValues
            | Self::Internal { .. } => Concept::Numerical,
            Self::Inference(error) => error.code(),
            Self::Optim(error) => error.code(),
            Self::Refused(refusal) => refusal.code(),
        }
    }

    fn origin(&self) -> &'static str {
        match self {
            Self::Input(error) => error.origin(),
            Self::Inference(error) => error.origin(),
            Self::Optim(error) => error.origin(),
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

/// The crate's name, the origin of its own errors.
pub(crate) const ORIGIN: &str = "epistat-honestdid";

#[cfg(test)]
mod tests {
    use super::*;

    /// Results that carry the error stay small enough to pass by value:
    /// the large payloads are boxed.
    #[test]
    fn the_error_is_small() {
        assert!(
            std::mem::size_of::<Error>() <= 80,
            "{}",
            std::mem::size_of::<Error>()
        );
    }

    #[test]
    fn each_variant_has_its_concept_and_origin() {
        let own = [
            (
                Error::Unsupported { what: "x" },
                Concept::UnsupportedCombination,
            ),
            (Error::NotPositiveDefinite { what: "x" }, Concept::Domain),
            (
                Error::NoSlope {
                    target: 0.5,
                    upper: 1.0,
                    power_at_upper: 0.1,
                },
                Concept::Numerical,
            ),
            (Error::PassProbabilityZero, Concept::Undefined),
            (
                Error::Solver {
                    program: "x",
                    status: SolverStatus::Infeasible,
                },
                Concept::Infeasible,
            ),
            (Error::CriticalValue { what: "x" }, Concept::Numerical),
            (Error::Degenerate { what: "x" }, Concept::Numerical),
            (Error::NoAcceptedValues, Concept::Numerical),
            (Error::Internal { what: "x" }, Concept::Numerical),
        ];
        for (error, concept) in &own {
            assert_eq!(error.code(), *concept, "{error:?}");
            assert_eq!(error.origin(), ORIGIN, "{error:?}");
        }
        let errors: Vec<Error> = own.into_iter().map(|(error, _)| error).collect();
        epistat_testkit::assert_concepts_documented(include_str!("error.rs"), &errors);
        assert_eq!(errors[0].kind(), epistat_core::ErrorKind::Unsupported);
        assert_eq!(errors[4].kind(), epistat_core::ErrorKind::Numerical);
        let input = Error::from(InputError::Empty { what: "x" });
        assert_eq!(input.kind(), epistat_core::ErrorKind::Input);
        assert_eq!(input.code(), Concept::Empty);
        let optim = Error::from(epistat_optim::Error::Infeasible);
        assert_eq!(optim.code(), epistat_optim::Error::Infeasible.code());
        assert_eq!(optim.origin(), epistat_optim::Error::Infeasible.origin());
    }
}
