//! Estimates and limits from the conditional distribution of a sufficient
//! statistic, shared by Fisher's exact test and exact conditional logistic
//! regression.
//!
//! The statistic `T`, observed at `t`, has the distribution
//! `P(T = u; θ) ∝ w(u) exp(θ u)` on a support from `lo` to `hi`, an
//! `epistat_stats::dist::tilted::Tilted` distribution. Each quantity below
//! is the root in `θ` of a function monotone in `θ`:
//!
//! ```text
//! conditional maximum likelihood   E(T; θ) = t
//! lower limit at tail α            P(T >= t; θ) = α
//! upper limit at tail α            P(T <= t; θ) = α
//! median unbiased estimate         (θ₋ + θ₊) / 2, with
//!                                  P(T >= t; θ₋) = 1/2 and P(T <= t; θ₊) = 1/2
//! ```
//!
//! At `t = lo` the estimate and the lower limit are `-inf` and the median
//! unbiased estimate is `θ₊` alone; at `t = hi` the estimate and the upper
//! limit are `inf` and the median unbiased estimate is `θ₋` \[1\]. Each root
//! is found by ITP (`epistat_optim::root::itp`) to within `1e-12` in `θ`,
//! after doubling a bracket from `[-1, 1]`.
//!
//! # References
//!
//! 1. Hirji KF, Tsiatis AA, Mehta CR. Median unbiased estimation for binary
//!    data. Am Stat. 1989;43(1):7-11.

#![expect(
    clippy::float_cmp,
    reason = "the statistic and the ends of the support are integers, compared exactly"
)]

use epistat_optim::root::{Itp, itp};
use std::cell::RefCell;

use epistat_stats::dist::tilted::{Probabilities, Tilted};

/// The tolerance on `θ` to which an estimate or a limit is found.
const THETA_TOLERANCE: f64 = 1e-12;

/// The largest `|θ|` a bracket may reach before the search gives up; the
/// weights `exp(θ u)` of a support of whole numbers have put all their mass
/// on one end of it long before.
const THETA_LIMIT: f64 = 1_048_576.0;

/// A search that found no root, which the monotone functions of a support
/// with at least two points always have.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NoRoot;

/// The conditional distribution of a sufficient statistic at `θ = 0` and
/// the value observed.
pub(crate) struct Conditional {
    distribution: Tilted,
    x: f64,
    lo: f64,
    hi: f64,
    /// The probabilities at the slope of the latest evaluation.
    buffer: RefCell<Vec<f64>>,
}

impl Conditional {
    /// The distribution `distribution` with the statistic observed at `x`, a
    /// point of its support.
    pub(crate) fn new(distribution: Tilted, x: f64) -> Self {
        let (lo, hi) = distribution.support();
        Self {
            distribution,
            x,
            lo,
            hi,
            buffer: RefCell::new(Vec::new()),
        }
    }

    /// `value` of the distribution at `theta`, NaN for a NaN `theta`.
    fn at(&self, theta: f64, value: impl Fn(&Probabilities<'_>) -> f64) -> f64 {
        let mut buffer = self.buffer.borrow_mut();
        self.distribution
            .at_slope(theta, &mut buffer)
            .map_or(f64::NAN, |d| value(&d))
    }

    /// The root in `θ` of `f`, increasing in `θ`, by ITP after doubling a
    /// bracket from `[-1, 1]` until `f` changes sign.
    fn root(f: impl Fn(f64) -> f64) -> Result<f64, NoRoot> {
        let (mut lower, mut upper) = (-1.0, 1.0);
        while f(lower) > 0.0 {
            lower *= 2.0;
            if lower < -THETA_LIMIT {
                return Err(NoRoot);
            }
        }
        while f(upper) < 0.0 {
            upper *= 2.0;
            if upper > THETA_LIMIT {
                return Err(NoRoot);
            }
        }
        let options = Itp {
            tolerance: THETA_TOLERANCE,
            ..Itp::default()
        };
        itp(f, lower, upper, &options)
            .map(|root| root.x)
            .map_err(|_| NoRoot)
    }

    /// The conditional maximum likelihood estimate of `θ`, `None` at an end
    /// of the support.
    pub(crate) fn estimate(&self) -> Result<Option<f64>, NoRoot> {
        if self.x == self.lo || self.x == self.hi {
            return Ok(None);
        }
        #[expect(
            clippy::redundant_closure_for_method_calls,
            reason = "the method's path fixes the lifetime of the view, which the bound of `at` leaves free"
        )]
        Self::root(|theta| self.at(theta, |d| d.mean()) - self.x).map(Some)
    }

    /// The `θ` at which `P(T >= t; θ) = alpha`, `-inf` when `t` is the
    /// bottom of the support.
    pub(crate) fn lower(&self, alpha: f64) -> Result<f64, NoRoot> {
        if self.x == self.lo {
            return Ok(f64::NEG_INFINITY);
        }
        Self::root(|theta| self.at(theta, |d| d.sf(self.x - 1.0)) - alpha)
    }

    /// The `θ` at which `P(T <= t; θ) = alpha`, `inf` when `t` is the top
    /// of the support.
    pub(crate) fn upper(&self, alpha: f64) -> Result<f64, NoRoot> {
        if self.x == self.hi {
            return Ok(f64::INFINITY);
        }
        Self::root(|theta| alpha - self.at(theta, |d| d.cdf(self.x)))
    }

    /// The median unbiased estimate of `θ`, `None` when the support has one
    /// point.
    pub(crate) fn median_unbiased(&self) -> Result<Option<f64>, NoRoot> {
        if self.lo == self.hi {
            return Ok(None);
        }
        let estimate = if self.x == self.lo {
            self.upper(0.5)?
        } else if self.x == self.hi {
            self.lower(0.5)?
        } else {
            f64::midpoint(self.lower(0.5)?, self.upper(0.5)?)
        };
        Ok(Some(estimate))
    }
}
