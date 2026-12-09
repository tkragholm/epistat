//! Times that are equal up to rounding error, made equal: the tie policy of
//! `survival::aeqSurv`.
//!
//! Two times that a data pipeline meant to be the same can differ in the last
//! bits, for example a date computed as `a + b - b`. The estimators treat
//! times as tied only when they are exactly equal, so such a pair would split
//! a tied event or start a risk set one step late. [`fix_times`] finds these
//! near-ties and replaces each by one common value before estimation.
//!
//! # Algorithm
//!
//! Let $y$ be the finite start and stop values pooled, sorted and
//! de-duplicated, with $n$ values and mean absolute value $m$. With the
//! tolerance $\text{tol}$, consecutive values $y_i$ and $y_{i+1}$ are tied when
//!
//! $$
//! \mathrm{dy} = y_{i+1} - y_i \le \text{tol} \quad\text{or}\quad \mathrm{dy} / m \le \text{tol}
//! $$
//!
//! which is the rule of `all.equal`: an absolute comparison for values near
//! zero and a relative one elsewhere. The default tolerance is
//! $\sqrt{\varepsilon}$ with $\varepsilon$ the machine epsilon `f64::EPSILON`, about 1.49e-8. Ties chain. A run of consecutive tied
//! values is one chain, and every value in it becomes the smallest of the
//! chain. A chain can therefore span more than $\text{tol}$ from end to end, because
//! each link is only compared with its neighbour. Every start and stop is then
//! replaced by the smallest value of its chain, and a value in no chain is
//! unchanged. When no consecutive pair is tied, nothing is returned and the
//! input stands.
//!
//! A row whose start and stop differed but became equal has lost its length,
//! and the call fails. A row that was already of length zero is left alone.
//! The status column is not touched, so it is not an argument.
//!
//! Zero has two representations, and a chain containing both becomes -0.0. R
//! keeps whichever came first.
//!
//! Only values of the input are returned, so the output does not depend on
//! how the replacement is computed. The replacement is a map of each value
//! through the sorted chain minima, and the sort is of values that compare
//! equal only when they are the same number, so the result is the same on any
//! number of threads.
//!
//! # The mean and where it can differ from R
//!
//! $m$ is the sum of the absolute values divided by $n$. The sum is the
//! correctly rounded sum ([`epistat_stats::sum::exact`]), then one division.
//! R's `mean` sums in `long double` and adds a second-pass correction. On
//! hardware where `long double` is the 80-bit format the two means can differ
//! in the last bit, and where it is `f64` (Apple silicon, the platform of the
//! reference tests) the correction is also in `f64`. A different $m$ changes
//! the outcome only for a pair whose $\mathrm{dy} / m$ lies exactly on $\text{tol}$ to within
//! one unit in the last place, which an input of day numbers or of times
//! measured to a fixed precision does not produce. A sum that overflows is an
//! error here, where R divides by infinity and ties everything.
//!
//! # Fast path
//!
//! If every finite value is an integer and $\text{tol} < 1$ and $\max\lvert y \rvert \cdot \text{tol} \le 1/2$,
//! no two values can be tied and the sort is skipped. Proof: distinct integers
//! differ by at least one, and the subtraction of two integers in `f64` is
//! monotone, so $\mathrm{dy} \ge 1$. Then $\mathrm{dy} \le \text{tol}$ is false since $\text{tol} < 1$. The mean
//! is at most $\max\lvert y \rvert$ up to the relative error of one sum, one division and
//! the rounding of $\mathrm{dy} / m$, at most a few units of $2^{-53}$, so
//!
//! $$
//! \mathrm{dy} / m \ge \frac{1 - 4 \cdot 2^{-53}}{\max\lvert y \rvert} \ge 2 (1 - 4 \cdot 2^{-53}) \text{tol} > \text{tol}
//! $$
//!
//! using $\max\lvert y \rvert \cdot \text{tol} \le 1/2$. Neither branch of the rule holds, so there is
//! no chain and the result is the same as the full computation. Day numbers
//! (about 2e4) are far inside the bound of about 3.3e7 at the default
//! tolerance.
//!
//! # Differences from `aeqSurv`
//!
//! - R ignores infinite start and stop values when it looks for ties, but then
//!   maps an infinite stop to the largest finite value and breaks on an
//!   infinite start. Here any value that is not finite is an error, as in the
//!   other estimators' checks.
//! - R accepts a negative tolerance and treats it as zero. Here a negative or
//!   non-finite tolerance is an error. `tolerance: 0.0` and [`TimeFix::Exact`]
//!   are the two ways to ask for no change.
//! - A start and stop of different lengths are an error.
//!
//! # References
//!
//! 1. Therneau TM. A Package for Survival Analysis in R. R package `survival`
//!    3.8: `aeqSurv`, and its help page, which describes the rule as that of
//!    `all.equal` and the replacement by the smaller value. The `timefix`
//!    argument of `coxph.control` and `survfit` switches it off.

use rayon::prelude::*;

use crate::check::{check_lengths, refuse_non_finite};
use crate::error::{Error, Result};

pub(crate) mod engine;
pub(crate) use engine::*;

/// How times that differ by rounding error are treated.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum TimeFix {
    /// Times are compared exactly and nothing changes.
    Exact,
    /// Times closer than the tolerance, absolutely or relative to the mean
    /// absolute time, are made equal. A tolerance of zero changes nothing.
    Aeq {
        /// The tolerance, finite and not negative.
        tolerance: f64,
    },
}

impl Default for TimeFix {
    /// `survival`'s default: `Aeq` with $\sqrt{\varepsilon}$, $\varepsilon$ being `f64::EPSILON`.
    fn default() -> Self {
        Self::Aeq {
            tolerance: f64::EPSILON.sqrt(),
        }
    }
}

/// Times after the tie policy, where it found a tie.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct FixedTimes {
    pub(crate) start: Option<Vec<f64>>,
    pub(crate) stop: Vec<f64>,
}

impl FixedTimes {
    /// The start times, or `None` when the input had none.
    #[must_use]
    pub fn start(&self) -> Option<&[f64]> {
        self.start.as_deref()
    }

    /// The stop times.
    #[must_use]
    pub fn stop(&self) -> &[f64] {
        &self.stop
    }
}

/// Whether the values are integers small enough that no two can be tied.
///
/// This is the fast path proved in the module documentation.
fn cannot_tie(start: Option<&[f64]>, stop: &[f64], tolerance: f64) -> bool {
    if tolerance >= 1.0 {
        return false;
    }
    let bound = 0.5 / tolerance;
    start
        .into_iter()
        .flatten()
        .chain(stop)
        .all(|&v| v.fract() == 0.0 && v.abs() <= bound)
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f64 = 1e-12;

    #[test]
    fn a_tied_pair_takes_the_smaller_value() {
        let stop = [1.0, 1.0 + EPS, 5.0];
        let fixed = fix_times(None, &stop, TimeFix::default()).unwrap().unwrap();
        assert_eq!(fixed.stop, [1.0, 1.0, 5.0]);
        assert!(fixed.start.is_none());
    }

    #[test]
    fn exact_zero_and_integers_change_nothing() {
        let stop = [1.0, 1.0 + EPS, 5.0];
        assert!(fix_times(None, &stop, TimeFix::Exact).unwrap().is_none());
        let zero = TimeFix::Aeq { tolerance: 0.0 };
        assert!(fix_times(None, &stop, zero).unwrap().is_none());
        let days = [1.0, 2.0, 3.0];
        assert!(
            fix_times(None, &days, TimeFix::default())
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn a_chain_spans_more_than_the_tolerance() {
        let link = 0.9 * f64::EPSILON.sqrt();
        let stop = [0.0, link, 2.0 * link, 3.0 * link, 1.0];
        let fixed = fix_times(None, &stop, TimeFix::default()).unwrap().unwrap();
        assert_eq!(fixed.stop, [0.0, 0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn a_row_that_loses_its_length_is_refused() {
        let start = [1.0];
        let stop = [1.0 + EPS];
        let error = fix_times(Some(&start), &stop, TimeFix::default()).unwrap_err();
        assert!(error.to_string().contains("effective length 0"));
        // A row of length zero from the start is left alone.
        let start = [1.0, 2.0];
        let stop = [1.0, 3.0];
        let fixed = fix_times(Some(&start), &stop, TimeFix::default()).unwrap();
        assert!(fixed.is_none());
        let start = [1.0, 1.0 + EPS, 4.0];
        let stop = [1.0, 2.0, 5.0];
        let fixed = fix_times(Some(&start), &stop, TimeFix::default())
            .unwrap()
            .unwrap();
        assert_eq!(fixed.start.unwrap(), [1.0, 1.0, 4.0]);
    }

    #[test]
    fn invalid_input_is_refused() {
        let bad = |tolerance| fix_times(None, &[1.0], TimeFix::Aeq { tolerance });
        assert!(bad(-1e-8).is_err());
        assert!(bad(f64::NAN).is_err());
        assert!(bad(f64::INFINITY).is_err());
        assert!(fix_times(None, &[1.0, f64::INFINITY], TimeFix::default()).is_err());
        assert!(fix_times(Some(&[f64::NAN]), &[1.0], TimeFix::default()).is_err());
        assert!(fix_times(Some(&[0.0]), &[1.0, 2.0], TimeFix::default()).is_err());
        assert!(fix_times(None, &[1e308, 1e308 + 1e292], TimeFix::default()).is_err());
    }

    #[test]
    fn the_fast_path_agrees_with_the_full_computation() {
        // Integers up to the bound: the full computation finds no tie either.
        let bound = (0.5 / f64::EPSILON.sqrt()).floor();
        let stop: Vec<f64> = (0..1000).map(|i| bound - f64::from(i)).collect();
        assert!(cannot_tie(None, &stop, f64::EPSILON.sqrt()));
        assert!(!cannot_tie(None, &[bound + 2.0], f64::EPSILON.sqrt()));
        assert!(
            fix_times(None, &stop, TimeFix::default())
                .unwrap()
                .is_none()
        );
    }
}
