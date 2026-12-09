//! Estimates and limits from the conditional distribution of a sufficient
//! statistic, shared by Fisher's exact test and exact conditional logistic
//! regression.
//!
//! The statistic $T$, observed at $t$, has the distribution
//! $\Pr(T = u; \theta) \propto w(u) \exp(\theta u)$ on a support from
//! $u_{\text{lo}}$ to $u_{\text{hi}}$, an `epistat_stats::dist::tilted::Tilted`
//! distribution. Each quantity below is the root in $\theta$ of a function
//! monotone in $\theta$:
//!
//! $$
//! \begin{aligned}
//! \text{conditional maximum likelihood:} &\quad \mathbb{E}(T; \theta) = t, \cr
//! \text{lower limit at tail } \alpha\text{:} &\quad \Pr(T \ge t; \theta) = \alpha, \cr
//! \text{upper limit at tail } \alpha\text{:} &\quad \Pr(T \le t; \theta) = \alpha, \cr
//! \text{median unbiased estimate:} &\quad (\theta_- + \theta_+) / 2, \quad
//! \Pr(T \ge t; \theta_-) = 1/2, \quad \Pr(T \le t; \theta_+) = 1/2.
//! \end{aligned}
//! $$
//!
//! At $t = u_{\text{lo}}$ the estimate and the lower limit are $-\infty$ and
//! the median unbiased estimate is $\theta_+$ alone; at $t = u_{\text{hi}}$
//! the estimate and the upper limit are $\infty$ and the median unbiased
//! estimate is $\theta_-$ \[1\]. Each root is found to within `1e-12` in
//! $\theta$ by Newton's method inside a bracket doubled from $[-1, 1]$,
//! falling back on halving the bracket. The derivatives come from the same
//! pass over the distribution as the values:
//!
//! $$
//! \begin{aligned}
//! \frac{\partial}{\partial \theta} \mathbb{E}(T; \theta) &= \operatorname{Var}(T; \theta), \cr
//! \frac{\partial}{\partial \theta} \Pr(T \ge t; \theta) &= \sum_{u \ge t} \bigl(u - \mathbb{E}(T; \theta)\bigr) \Pr(T = u; \theta), \cr
//! \frac{\partial}{\partial \theta} \Pr(T \le t; \theta) &= \sum_{u \le t} \bigl(u - \mathbb{E}(T; \theta)\bigr) \Pr(T = u; \theta).
//! \end{aligned}
//! $$
//!
//! # References
//!
//! 1. Hirji KF, Tsiatis AA, Mehta CR. Median unbiased estimation for binary
//!    data. Am Stat. 1989;43(1):7-11.

#![expect(
    clippy::float_cmp,
    reason = "the statistic and the ends of the support are integers, compared exactly"
)]

use std::cell::RefCell;

use epistat_stats::dist::tilted::{Probabilities, Tilted};

/// The tolerance on $\theta$ to which an estimate or a limit is found.
const THETA_TOLERANCE: f64 = 1e-12;

/// The most steps of a search after its bracket: enough to halve a bracket
/// of width $2^{21}$ down to the tolerance, which a search that falls back on
/// halving every step needs.
const MAX_STEPS: usize = 80;

/// The largest $\lvert\theta\rvert$ a bracket may reach before the search gives up; the
/// weights $\exp(\theta u)$ of a support of whole numbers have put all their mass
/// on one end of it long before.
const THETA_LIMIT: f64 = 1_048_576.0;

/// A search that found no root, which the monotone functions of a support
/// with at least two points always have.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NoRoot;

/// The conditional distribution of a sufficient statistic at $\theta = 0$ and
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
    fn at(&self, theta: f64, value: impl Fn(&Probabilities<'_>) -> (f64, f64)) -> (f64, f64) {
        let mut buffer = self.buffer.borrow_mut();
        self.distribution
            .at_slope(theta, &mut buffer)
            .map_or((f64::NAN, f64::NAN), |d| value(&d))
    }

    /// The root in $\theta$ of `f`, increasing in $\theta$, which returns its value
    /// and its derivative. A bracket is doubled from $[-1, 1]$ until `f`
    /// changes sign; then each step is Newton's from the latest point when
    /// it falls inside the bracket and at least halves $\lvert f \rvert$ against the step
    /// before, and halves the bracket otherwise. The search ends when a
    /// Newton step is below the tolerance or the bracket is within twice it.
    fn root(f: impl Fn(f64) -> (f64, f64)) -> Result<f64, NoRoot> {
        let (mut lower, mut upper) = (-1.0, 1.0);
        let mut at_lower = f(lower);
        while at_lower.0 > 0.0 {
            lower *= 2.0;
            if lower < -THETA_LIMIT {
                return Err(NoRoot);
            }
            at_lower = f(lower);
        }
        let mut at_upper = f(upper);
        while at_upper.0 < 0.0 {
            upper *= 2.0;
            if upper > THETA_LIMIT {
                return Err(NoRoot);
            }
            at_upper = f(upper);
        }
        if at_lower.0.is_nan() || at_upper.0.is_nan() {
            return Err(NoRoot);
        }
        if at_lower.0 == 0.0 {
            return Ok(lower);
        }
        if at_upper.0 == 0.0 {
            return Ok(upper);
        }
        let (mut x, mut fx) = if at_lower.0.abs() < at_upper.0.abs() {
            (lower, at_lower)
        } else {
            (upper, at_upper)
        };
        let (mut step, mut step_before) = (upper - lower, upper - lower);
        for _ in 0..MAX_STEPS {
            if upper - lower <= 2.0 * THETA_TOLERANCE {
                return Ok(f64::midpoint(lower, upper));
            }
            let newton = x - fx.0 / fx.1;
            let by_newton = fx.1 > 0.0
                && newton > lower
                && newton < upper
                && (2.0 * fx.0).abs() <= (step_before * fx.1).abs();
            step_before = step;
            let next = if by_newton {
                newton
            } else {
                f64::midpoint(lower, upper)
            };
            step = (next - x).abs();
            x = next;
            fx = f(x);
            if fx.0.is_nan() {
                return Err(NoRoot);
            }
            if fx.0 == 0.0 {
                return Ok(x);
            }
            if fx.0 < 0.0 {
                lower = x;
            } else {
                upper = x;
            }
            if by_newton && step < THETA_TOLERANCE {
                return Ok(x);
            }
        }
        Err(NoRoot)
    }

    /// The conditional maximum likelihood estimate of $\theta$, `None` at an end
    /// of the support.
    pub(crate) fn estimate(&self) -> Result<Option<f64>, NoRoot> {
        if self.x == self.lo || self.x == self.hi {
            return Ok(None);
        }
        Self::root(|theta| {
            #[expect(
                clippy::redundant_closure_for_method_calls,
                reason = "the method's path fixes the lifetime of the view, which the bound of `at` leaves free"
            )]
            let (mean, variance) = self.at(theta, |d| d.mean_with_derivative());
            (mean - self.x, variance)
        })
        .map(Some)
    }

    /// The $\theta$ at which $\Pr(T \ge t; \theta) = \alpha$, $-\infty$ when $t$ is the
    /// bottom of the support.
    pub(crate) fn lower(&self, alpha: f64) -> Result<f64, NoRoot> {
        if self.x == self.lo {
            return Ok(f64::NEG_INFINITY);
        }
        Self::root(|theta| {
            let (tail, slope) = self.at(theta, |d| d.sf_with_derivative(self.x - 1.0));
            (tail - alpha, slope)
        })
    }

    /// The $\theta$ at which $\Pr(T \le t; \theta) = \alpha$, $\infty$ when $t$ is the top
    /// of the support.
    pub(crate) fn upper(&self, alpha: f64) -> Result<f64, NoRoot> {
        if self.x == self.hi {
            return Ok(f64::INFINITY);
        }
        Self::root(|theta| {
            let (tail, slope) = self.at(theta, |d| d.cdf_with_derivative(self.x));
            (alpha - tail, -slope)
        })
    }

    /// The median unbiased estimate of $\theta$, `None` when the support has one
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Each root has a sign change of its function within the tolerance.
    #[test]
    fn the_roots_are_within_the_tolerance_of_a_sign_change() {
        let weights: [&[f64]; 3] = [
            &[0.0, 1.0, 2.5, 3.0, 2.0, 0.5, -1.0],
            &[0.0, f64::NEG_INFINITY, 4.0, -20.0, 30.0],
            &[-300.0, -100.0, 0.0, -2.0, -50.0, -400.0, -900.0, -1500.0],
        ];
        for w in weights {
            let base = Tilted::new(0.0, w).unwrap();
            let (lo, hi) = base.support();
            let mut x = lo;
            while x <= hi {
                if base.pmf(x) > 0.0 {
                    let c = Conditional::new(base.clone(), x);
                    let mean = |t: f64| base.with_slope(t).unwrap().mean() - x;
                    let sf = |t: f64| base.with_slope(t).unwrap().sf(x - 1.0);
                    let cdf = |t: f64| base.with_slope(t).unwrap().cdf(x);
                    let changes = |f: &dyn Fn(f64) -> f64, root: f64, target: f64| {
                        let a = f(root - THETA_TOLERANCE) - target;
                        let b = f(root + THETA_TOLERANCE) - target;
                        a * b <= 0.0
                    };
                    if let Some(t) = c.estimate().unwrap() {
                        assert!(changes(&mean, t, 0.0), "{w:?} {x} estimate {t}");
                    }
                    for alpha in [0.025, 0.5] {
                        let t = c.lower(alpha).unwrap();
                        assert!(
                            t.is_infinite() || changes(&sf, t, alpha),
                            "{w:?} {x} lower {t}"
                        );
                        let t = c.upper(alpha).unwrap();
                        assert!(
                            t.is_infinite() || changes(&cdf, t, alpha),
                            "{w:?} {x} upper {t}"
                        );
                    }
                }
                x += 1.0;
            }
        }
    }
}
