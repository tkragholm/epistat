//! The one error of the crate's solvers.

use std::fmt;

use epistat_core::{Classify, Concept, FitError, InputError, Refusal};

use crate::branch_and_bound::Status;

/// Why a solver refused its input or stopped without a solution.
///
/// Every solver of the crate returns this type and uses the variants that
/// apply to it; each solver's documentation lists them. The code of each
/// variant, a core [`Concept`], is given in its documentation.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// The input cannot be used: a wrong length, a value that is not finite,
    /// a bound above its upper bound, an interval that is empty. The code is
    /// that of the [`InputError`].
    Input(InputError),
    /// `input.domain`: the ends of a bracket do not have values of
    /// opposite sign, or one of them is NaN, so the bracket need not hold a
    /// root.
    NoSignChange,
    /// `input.domain`: a cost, capacity or supply is too large for 64-bit
    /// arithmetic, or there are more nodes or arcs than the solver indexes.
    Overflow,
    /// `fit.infeasible`: no point satisfies the constraints.
    Infeasible,
    /// `fit.undefined`: the objective increases without bound, so the
    /// optimum does not exist.
    Unbounded,
    /// `fit.infeasible`: a non-basic column of a bounded program has a
    /// reduced cost its bounds cannot absorb, so the starting basis is not dual
    /// feasible. The program is unbounded or infeasible.
    DualInfeasible,
    /// `fit.singular`: a basis could not be factorised.
    Singular,
    /// `fit.limit_reached`: the pivot budget ran out.
    IterationLimit,
    /// `fit.limit_reached`: the deadline passed.
    TimeLimit,
    /// `fit.limit_reached`: a limit ended branch and bound before any
    /// integer solution was found, so there is no solution to accept.
    NoSolution {
        /// How the search ended.
        status: Status,
        /// The best upper bound proved.
        bound: f64,
    },
    /// `fit.numerical`: an integer solution broke a row by more than
    /// rounding explains, the mark of an ill-conditioned basis.
    Numerical,
    /// `fit.numerical`: a search direction of BFGS is not a descent
    /// direction, as when a starting inverse Hessian is not positive definite.
    NotDescent,
    /// `fit.numerical`: a function returned a value at `x` that a search
    /// cannot use: NaN, or `-inf` where a minimum is sought.
    NonFinite {
        /// The point at which the value was returned.
        x: f64,
    },
    /// `fit.numerical`: an objective value of Nelder-Mead at a trial point
    /// cannot be ordered, such as NaN.
    Unordered,
    /// A search refused its result and the caller passed the refusal on
    /// with `?`. The code is that of the [`Refusal`]: `fit.not_converged`
    /// for an iterative search that did not converge, `fit.limit_reached`
    /// for a branch and bound search stopped at its node or time limit.
    Refused(Refusal),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Input(error) => error.fmt(f),
            Self::NoSignChange => {
                f.write_str("the function does not change sign between the ends of the bracket")
            }
            Self::Overflow => f.write_str("a cost, capacity or supply is too large to solve"),
            Self::Infeasible => f.write_str("the problem has no feasible point"),
            Self::Unbounded => f.write_str("the objective is unbounded"),
            Self::DualInfeasible => f.write_str("the starting basis is not dual feasible"),
            Self::Singular => f.write_str("a basis could not be factorised"),
            Self::IterationLimit => f.write_str("the pivot budget ran out"),
            Self::TimeLimit => f.write_str("the deadline passed"),
            Self::NoSolution { status, bound } => {
                write!(f, "no integer solution after {status:?}, bound {bound}")
            }
            Self::Numerical => {
                f.write_str("an integer solution broke a row by more than rounding explains")
            }
            Self::NotDescent => f.write_str("the search direction is not a descent direction"),
            Self::NonFinite { x } => write!(f, "the function is not usable at {x}"),
            Self::Unordered => f.write_str("the objective returned a value that cannot be ordered"),
            Self::Refused(refusal) => refusal.fmt(f),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Input(error) => Some(error),
            Self::Refused(refusal) => Some(refusal),
            _ => None,
        }
    }
}

impl From<InputError> for Error {
    fn from(error: InputError) -> Self {
        Self::Input(error)
    }
}

impl From<Refusal> for Error {
    fn from(refusal: Refusal) -> Self {
        Self::Refused(refusal)
    }
}

impl<F> From<FitError<F, Error>> for Error {
    fn from(error: FitError<F, Error>) -> Self {
        error.into_error()
    }
}

impl Classify for Error {
    fn code(&self) -> Concept {
        match self {
            Self::Input(error) => error.code(),
            Self::Refused(refusal) => refusal.code(),
            Self::NoSignChange | Self::Overflow => Concept::Domain,
            Self::Infeasible | Self::DualInfeasible => Concept::Infeasible,
            Self::Unbounded => Concept::Undefined,
            Self::Singular => Concept::Singular,
            Self::Numerical | Self::NotDescent | Self::NonFinite { .. } | Self::Unordered => {
                Concept::Numerical
            }
            Self::IterationLimit | Self::TimeLimit | Self::NoSolution { .. } => {
                Concept::LimitReached
            }
        }
    }

    fn origin(&self) -> &'static str {
        ORIGIN
    }
}

/// The crate's name, the origin of its errors and refusals.
pub(crate) const ORIGIN: &str = "epistat-optim";

/// The InputError of a scalar outside its domain.
pub(crate) const fn domain(what: &'static str, value: f64, domain: &'static str) -> Error {
    Error::Input(InputError::Domain {
        what,
        value,
        domain,
        row: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use epistat_core::{Acceptances, Concern, Diagnostics, ErrorKind};

    #[test]
    fn errors_name_their_documented_concepts() {
        let unconverged = Refusal::new(
            Concern::NonConvergence,
            ORIGIN,
            Diagnostics::new(Acceptances::none()).with_convergence(false, 100),
        );
        let cases = [
            (domain("tol", -1.0, "(0, inf)"), Concept::Domain),
            (Error::NoSignChange, Concept::Domain),
            (Error::Overflow, Concept::Domain),
            (Error::Infeasible, Concept::Infeasible),
            (Error::Unbounded, Concept::Undefined),
            (Error::DualInfeasible, Concept::Infeasible),
            (Error::Singular, Concept::Singular),
            (Error::IterationLimit, Concept::LimitReached),
            (Error::TimeLimit, Concept::LimitReached),
            (
                Error::NoSolution {
                    status: Status::NodeLimit,
                    bound: 1.0,
                },
                Concept::LimitReached,
            ),
            (Error::Numerical, Concept::Numerical),
            (Error::NotDescent, Concept::Numerical),
            (Error::NonFinite { x: 0.5 }, Concept::Numerical),
            (Error::Unordered, Concept::Numerical),
            (Error::from(unconverged), Concept::NotConverged),
        ];
        epistat_testkit::assert_concepts(&cases);
        let errors: Vec<Error> = cases.iter().map(|(error, _)| error.clone()).collect();
        epistat_testkit::assert_concepts_documented(include_str!("error.rs"), &errors);
        epistat_testkit::assert_origin(ORIGIN, &errors);
        assert_eq!(Error::NoSignChange.kind(), ErrorKind::Input);
        assert_eq!(Error::Infeasible.kind(), ErrorKind::Numerical);
        assert_eq!(errors[14].kind(), ErrorKind::Refused);
        assert_eq!(
            errors[14].to_string(),
            "the fit did not converge after 100 iterations; \
             FitPolicy::accept_non_convergence() accepts it"
        );
    }

    /// Crates that wrap this error stay under clippy's 128-byte
    /// `result_large_err` threshold.
    #[test]
    fn the_error_stays_small() {
        assert!(size_of::<Error>() <= 80, "{}", size_of::<Error>());
    }
}
