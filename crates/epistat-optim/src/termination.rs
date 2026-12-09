//! Why an iterative solver stopped, and what a caller accepts of a search
//! that did not converge.
//!
//! BFGS, Nelder-Mead, Brent's minimiser, bisection, ITP and Frank-Wolfe each
//! take a [`FitPolicy`]. A search that stops without meeting its convergence
//! test, at its iteration limit or on a rejected step, is refused by
//! default: the call returns [`FitError::Refused`] with the result inside,
//! and its [`Diagnostics`] say how many iterations ran. With
//! `FitPolicy::strict().accept_non_convergence()` the result is returned,
//! and its diagnostics record that non-convergence was accepted. Every
//! result carries the [`Termination`] that names the rule that ended the
//! search.

use epistat_core::{Acceptances, Diagnostics, FitError, FitPolicy};

use crate::error::ORIGIN;

/// The diagnostics of a search that ended by `termination` after
/// `iterations` iterations, under `policy`.
pub(crate) fn diagnostics(
    policy: FitPolicy,
    termination: Termination,
    iterations: usize,
) -> Diagnostics {
    Diagnostics::new(Acceptances::from(policy))
        .with_convergence(termination.is_converged(), iterations)
}

/// `result` as it is when it converged or its policy accepts that it did
/// not, and refused otherwise.
pub(crate) fn settle<F, E>(result: F, diagnostics: &Diagnostics) -> Result<F, FitError<F, E>> {
    FitError::check_with(result, ORIGIN, diagnostics)
}

/// The rule that ended an iterative search.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Termination {
    /// The gradient norm fell below its tolerance (BFGS). Converged.
    GradientTolerance,
    /// The cost changed by less than its tolerance in a step (BFGS,
    /// Frank-Wolfe). Converged.
    CostTolerance,
    /// The standard deviation of the costs at the vertices fell below its
    /// tolerance (Nelder-Mead). Converged.
    SpreadTolerance,
    /// The bracket around the point narrowed to the tolerance (Brent,
    /// bisection, ITP). Converged.
    BracketTolerance,
    /// The function is exactly zero at the point (ITP). Converged.
    ExactRoot,
    /// A step gave a value or gradient that is not finite, or raised the
    /// cost, and the search ended at the point before it (BFGS). Not
    /// converged.
    StepRejected,
    /// The best cost is minus infinity (Nelder-Mead). Not converged.
    UnboundedBelow,
    /// The iteration limit was reached first. Not converged.
    MaxIterations,
}

impl Termination {
    /// Whether the rule is one of the convergence tests.
    #[must_use]
    pub const fn is_converged(self) -> bool {
        matches!(
            self,
            Self::GradientTolerance
                | Self::CostTolerance
                | Self::SpreadTolerance
                | Self::BracketTolerance
                | Self::ExactRoot
        )
    }
}

impl core::fmt::Display for Termination {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::GradientTolerance => "the gradient norm fell below its tolerance",
            Self::CostTolerance => "the cost stopped changing beyond its tolerance",
            Self::SpreadTolerance => "the costs at the vertices fell within their tolerance",
            Self::BracketTolerance => "the bracket narrowed to the tolerance",
            Self::ExactRoot => "the function is zero at the point",
            Self::StepRejected => "a step was not finite or raised the cost",
            Self::UnboundedBelow => "the cost is unbounded below",
            Self::MaxIterations => "the iteration limit was reached",
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_tolerances_converge() {
        for t in [
            Termination::GradientTolerance,
            Termination::CostTolerance,
            Termination::SpreadTolerance,
            Termination::BracketTolerance,
            Termination::ExactRoot,
        ] {
            assert!(t.is_converged(), "{t}");
        }
        for t in [
            Termination::StepRejected,
            Termination::UnboundedBelow,
            Termination::MaxIterations,
        ] {
            assert!(!t.is_converged(), "{t}");
        }
    }
}
