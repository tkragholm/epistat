//! Optimisers for the small problems of statistical estimation. The outside
//! dependencies, `rayon` and `serde`, are optional.
//!
//! BFGS on a smooth function, with its gradient. A search that does not
//! converge is an error that carries its result:
//!
//! ```
//! use epistat_optim::prelude::*;
//!
//! // (x - 3)^2 + 2 (y + 1)^2
//! let f = |p: &[f64]| {
//!     let value = (p[0] - 3.0) * (p[0] - 3.0) + 2.0 * ((p[1] + 1.0) * (p[1] + 1.0));
//!     (value, vec![2.0 * (p[0] - 3.0), 4.0 * (p[1] + 1.0)])
//! };
//! let minimum = Bfgs::new().minimise(&[0.0, 0.0], f, None)?;
//! assert!((minimum.x[0] - 3.0).abs() < 1e-6 && (minimum.x[1] + 1.0).abs() < 1e-6);
//! # Ok::<(), epistat_optim::Error>(())
//! ```
//!
//! The [`prelude`] holds the names a first program uses.
//!
//! ## From R
//!
//! | R | epistat |
//! |---|---|
//! | `optim(x0, fn, gr, method = "BFGS")` | `Bfgs::new().minimise(&x0, f, None)?`, where `f` returns the value and the gradient |
//! | `optim(x0, fn)`, Nelder-Mead | `NelderMead::new().minimise(simplex, f)?`, from a starting simplex |
//! | `optim(...)$convergence == 0` | `Ok`; a search that did not converge is `FitError::Refused`, or `Ok` with `minimum.converged()` false under `.policy(FitPolicy::strict().accept_non_convergence())` |
//! | `optim(..., control = list(maxit = 50))` | `Bfgs::new().max_iterations(50)` |
//! | `optimize(f, c(lo, hi))` | `Brent::new().minimise(\|x\| Ok::<_, epistat_optim::Error>(f(x)), lo, hi)?` |
//! | `uniroot(f, c(lo, hi))` | `Itp::new().solve(f, lo, hi)?` |
//!
//! - [`bfgs`]: BFGS with the line search of Moré and Thuente, for smooth
//!   functions with a gradient.
//! - [`brent`]: Brent's one-dimensional minimiser on an interval, with the
//!   tolerance of R's `optimize`.
//! - [`nelder_mead`]: the Nelder-Mead simplex method, for functions with values
//!   only.
//! - [`simplex`]: a dense primal simplex method for linear programs
//!   $\max c^\top x$ subject to $A x = g$, $x \ge 0$, with warm starts when only
//!   $c$ changes.
//! - [`bounded_simplex`]: a bounded-variable dual simplex method for programs
//!   with few rows, inequality rows and up to a million bounded columns.
//! - [`branch_and_bound`]: branch and bound for programs with binary columns,
//!   on the bounded simplex.
//! - [`frank_wolfe`]: the Frank-Wolfe method with an exact line search for
//!   ridge-penalised least squares on the probability simplex, the weights of
//!   synthetic control and synthetic difference-in-differences.
//! - [`min_cost_flow`]: minimum-cost flow with integer data by the network
//!   simplex method, for assignment and matching problems of thousands of
//!   nodes.
//! - [`root`]: roots in a bracket, by bisection and by the ITP method of
//!   Oliveira and Takahashi.
//! - [`multistart`]: independent restarts of a fit, run in parallel under the
//!   `rayon` feature, with a selection that does not depend on thread count.
//!
//! Each module describes its algorithm, stopping rules and defaults, and lists
//! its references. Every solver fails with the crate's one [`Error`].
//!
//! The iterative searches (BFGS, Nelder-Mead, Brent, bisection, ITP and
//! Frank-Wolfe) refuse a result that did not converge: they return
//! [`FitError::Refused`] with the result, its [`Termination`] and its
//! diagnostics inside, unless their [`FitPolicy`] accepts non-convergence
//! ([`termination`] says more). `?` turns the refusal into
//! [`Error::Refused`]. Branch and bound refuses in the same way a search that
//! stopped at its node or time limit, coded `fit.limit_reached`, unless
//! `Solver::AcceptLimitReached` accepts it. The simplex solvers return [`Error::IterationLimit`] when
//! their pivot budget runs out.
#![warn(missing_docs)]

mod error;
pub mod termination;

pub mod bfgs;
pub mod bounded_simplex;
pub mod branch_and_bound;
pub mod brent;
pub mod frank_wolfe;
pub mod min_cost_flow;
pub mod multistart;
pub mod nelder_mead;
pub mod root;
pub mod simplex;

pub use bfgs::{Bfgs, MoreThuente};
pub use branch_and_bound::BranchAndBound;
pub use brent::Brent;
pub use error::Error;
pub use frank_wolfe::FrankWolfe;
pub use nelder_mead::NelderMead;
pub use root::{Bisection, Itp};
pub use termination::Termination;

// Types of other crates that the public signatures name, so that a caller
// needs no second dependency, and no second version of one, to use them.
pub use epistat_core::spec::Setter;
pub use epistat_core::{
    Classify, Concept, Diagnostics, ErrorKind, FitError, FitPolicy, InputError, Solver,
};

/// The names a first program uses, for `use epistat_optim::prelude::*;`.
///
/// ```
/// use epistat_optim::prelude::*;
///
/// let root = Itp::new().solve(|x| x * x - 2.0, 0.0, 2.0)?;
/// assert!((root.x - 2.0_f64.sqrt()).abs() < 1e-3);
/// let best = Brent::new().minimise(|x| Ok::<_, epistat_optim::Error>((x - 1.0) * (x - 1.0)), -5.0, 5.0)?;
/// assert!((best.x - 1.0).abs() < 1e-3);
/// # Ok::<(), epistat_optim::Error>(())
/// ```
pub mod prelude {
    pub use crate::bfgs::{Bfgs, MoreThuente};
    pub use crate::branch_and_bound::BranchAndBound;
    pub use crate::brent::Brent;
    pub use crate::frank_wolfe::FrankWolfe;
    pub use crate::nelder_mead::NelderMead;
    pub use crate::root::{Bisection, Itp};
    pub use crate::{
        Termination, bfgs, bounded_simplex, branch_and_bound, brent, frank_wolfe, min_cost_flow,
        multistart, nelder_mead, root, simplex,
    };
    pub use epistat_core::prelude::*;
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
