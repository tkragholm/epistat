//! An estimate with its bootstrap replicates, and the algebra that builds
//! contrasts from such estimates replicate by replicate.
//!
//! A [`Replicated`] holds a point estimate and one draw per replicate. Either
//! may be undefined: the point when the estimate cannot be formed on the data,
//! a draw when it cannot be formed in that replicate, as a ratio whose
//! denominator is zero in it. An estimate with no draws at all was not
//! bootstrapped, and every contrast built from it has no draws either.
//!
//! Contrasts pair the draws by position, so both estimates must come from the
//! same replicates: the same seeds and, for estimates over parts of one
//! sample, the same draw of cluster weights. A draw of a contrast is undefined
//! when a draw it is built from is.
//!
//! A [`Replicated::weighted_sum`] adds its terms in the order given, with
//! [`epistat_stats::sum::compensated`], which gives the bits of Python's
//! `sum()` over floats.
//!
//! [`p_value`] is the two-sided bootstrap p-value of a null value: twice the
//! smaller share of the draws on either side of it, with one added to each
//! count and to the number of draws, as for a Monte Carlo p-value, so that it
//! is never zero \[1\]. A draw equal to the null counts on both sides.
//!
//! ```
//! use epistat_inference::bootstrap::{Replicated, p_value};
//!
//! let exposed = Replicated::new(Some(0.30), vec![Some(0.31), Some(0.28), None]);
//! let comparator = Replicated::new(Some(0.20), vec![Some(0.22), Some(0.0), Some(0.19)]);
//! let ratio = exposed.ratio(&comparator)?;
//! assert_eq!(ratio.point(), Some(0.30 / 0.20));
//! // The second replicate's comparator is zero and the third's exposed is
//! // missing, so only the first gives a ratio.
//! assert_eq!(ratio.defined().count(), 1);
//! assert_eq!(p_value(&[0.5, 1.5, 2.5], 1.0), Some(1.0));
//! # Ok::<(), epistat_inference::Error>(())
//! ```
//!
//! # References
//!
//! 1. Davison AC, Hinkley DV. Bootstrap methods and their application.
//!    Cambridge: Cambridge University Press; 1997. Section 4.4.

use epistat_core::{InputError, Interval, Level};
use epistat_stats::sum::Compensated;

use crate::Error;
use crate::interval::{Percentile, percentile};

/// A point estimate and its draws, one per bootstrap replicate, each `None`
/// where undefined. No draws means the estimate was not bootstrapped.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Replicated {
    point: Option<f64>,
    draws: Vec<Option<f64>>,
}

impl Replicated {
    /// An estimate from its point and its draws.
    #[must_use]
    pub const fn new(point: Option<f64>, draws: Vec<Option<f64>>) -> Self {
        Self { point, draws }
    }

    /// An estimate whose every draw is defined.
    #[must_use]
    pub fn with_draws(point: Option<f64>, draws: &[f64]) -> Self {
        Self::new(point, draws.iter().copied().map(Some).collect())
    }

    /// An estimate without a point or draws.
    #[must_use]
    pub const fn undefined() -> Self {
        Self::new(None, Vec::new())
    }

    /// The point estimate.
    #[must_use]
    pub const fn point(&self) -> Option<f64> {
        self.point
    }

    /// The draws, one per replicate.
    #[must_use]
    pub fn draws(&self) -> &[Option<f64>] {
        &self.draws
    }

    /// The defined draws, in replicate order.
    pub fn defined(&self) -> impl Iterator<Item = f64> + '_ {
        self.draws.iter().filter_map(|&draw| draw)
    }

    /// The defined draws that are finite, in replicate order.
    pub fn finite(&self) -> impl Iterator<Item = f64> + '_ {
        self.defined().filter(|draw| draw.is_finite())
    }

    /// The percentile interval of the defined draws, by linear interpolation.
    /// `None` with fewer than `min_draws` of them, and with a NaN among them,
    /// whose place in their order is unknown.
    #[must_use]
    pub fn percentile_interval(&self, level: Level, min_draws: usize) -> Option<Interval> {
        let mut draws: Vec<f64> = self.defined().collect();
        if draws.len() < min_draws {
            return None;
        }
        percentile(&mut draws, level, Percentile::Type7).ok()
    }

    /// The standard error: the standard deviation of the defined draws, with
    /// the divisor of a sample. `None` with fewer than two of them.
    #[must_use]
    pub fn standard_error(&self) -> Option<f64> {
        let draws: Vec<f64> = self.defined().collect();
        epistat_stats::moments::mean_sd(&draws, epistat_stats::moments::Divisor::NMinusOne)
            .map(|(_, sd)| sd)
    }

    /// `rule` of this estimate and `other`, point by point and replicate by
    /// replicate. A result is undefined where either operand is, or where
    /// `rule` returns `None`. With no draws on either side the result has none.
    ///
    /// # Errors
    ///
    /// [`InputError::Length`] when both have draws and their numbers differ.
    pub fn combine(
        &self,
        other: &Self,
        rule: impl Fn(f64, f64) -> Option<f64>,
    ) -> Result<Self, Error> {
        let pair = |a: Option<f64>, b: Option<f64>| rule(a?, b?);
        let point = pair(self.point, other.point);
        if self.draws.is_empty() || other.draws.is_empty() {
            return Ok(Self::new(point, Vec::new()));
        }
        if self.draws.len() != other.draws.len() {
            return Err(InputError::Length {
                what: "the draws of the second estimate",
                expected: self.draws.len(),
                found: other.draws.len(),
            }
            .into());
        }
        let draws = self
            .draws
            .iter()
            .zip(&other.draws)
            .map(|(&a, &b)| pair(a, b))
            .collect();
        Ok(Self::new(point, draws))
    }

    /// This estimate minus `other`.
    ///
    /// # Errors
    ///
    /// As [`combine`](Self::combine).
    pub fn difference(&self, other: &Self) -> Result<Self, Error> {
        self.combine(other, |a, b| Some(a - b))
    }

    /// This estimate divided by `other`, undefined unless `other` is positive.
    ///
    /// # Errors
    ///
    /// As [`combine`](Self::combine).
    pub fn ratio(&self, other: &Self) -> Result<Self, Error> {
        self.combine(other, |a, b| (b > 0.0).then(|| a / b))
    }

    /// This estimate as a share of `other`, undefined where `other` is zero.
    /// Unlike [`ratio`](Self::ratio), a negative `other` gives a share, as a
    /// part of a gap of either sign does.
    ///
    /// # Errors
    ///
    /// As [`combine`](Self::combine).
    pub fn share(&self, other: &Self) -> Result<Self, Error> {
        self.combine(other, |a, b| (b != 0.0).then(|| a / b))
    }

    /// The sum of each weight times its estimate, point by point and
    /// replicate by replicate, added in the order given.
    ///
    /// The point is undefined when any point is; with no terms it is 0. The
    /// result has no draws when any term has none, and a draw is undefined
    /// when any term's draw is.
    ///
    /// # Errors
    ///
    /// [`InputError::Length`] when two terms have different numbers of
    /// draws.
    pub fn weighted_sum(terms: &[(f64, &Self)]) -> Result<Self, Error> {
        let sum = |values: &mut dyn Iterator<Item = Option<f64>>| -> Option<f64> {
            let mut total = Compensated::new();
            for ((weight, _), value) in terms.iter().zip(values) {
                total.add(weight * value?);
            }
            Some(total.value())
        };
        let Some(point) = sum(&mut terms.iter().map(|(_, estimate)| estimate.point)) else {
            return Ok(Self::undefined());
        };
        if terms.iter().any(|(_, estimate)| estimate.draws.is_empty()) {
            return Ok(Self::new(Some(point), Vec::new()));
        }
        let n = terms
            .first()
            .map_or(0, |(_, estimate)| estimate.draws.len());
        if let Some((_, other)) = terms.iter().find(|(_, estimate)| estimate.draws.len() != n) {
            return Err(InputError::Length {
                what: "the draws of a term",
                expected: n,
                found: other.draws.len(),
            }
            .into());
        }
        let draws = (0..n)
            .map(|r| sum(&mut terms.iter().map(|(_, estimate)| estimate.draws[r])))
            .collect();
        Ok(Self::new(Some(point), draws))
    }

    /// [`p_value`] of `null` over the defined draws, `None` when there are
    /// none.
    #[must_use]
    pub fn p_value(&self, null: f64) -> Option<f64> {
        p_value(&self.defined().collect::<Vec<_>>(), null)
    }
}

/// The two-sided bootstrap p-value of `null`, `None` without draws.
///
/// With $R$ draws $b_r$, of which $n_{\le} = \sum_r \mathbf{1}(b_r \le \theta_0)$
/// are at most the null $\theta_0$ and $n_{\ge} = \sum_r \mathbf{1}(b_r \ge \theta_0)$
/// at least it, it is
///
/// $$
/// \min\Bigl(1, \thinspace 2 \min\Bigl(\frac{1 + n_{\le}}{R + 1}, \frac{1 + n_{\ge}}{R + 1}\Bigr)\Bigr),
/// $$
///
/// so at least $2 / (R + 1)$. A NaN draw counts on neither side.
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "counts of draws are far below 2^53"
)]
pub fn p_value(draws: &[f64], null: f64) -> Option<f64> {
    if draws.is_empty() {
        return None;
    }
    let total = (draws.len() + 1) as f64;
    let share = |count: usize| (count + 1) as f64 / total;
    let below = share(draws.iter().filter(|&&draw| draw <= null).count());
    let above = share(draws.iter().filter(|&&draw| draw >= null).count());
    Some(f64::min(1.0, 2.0 * below.min(above)))
}

#[cfg(test)]
mod tests {
    use epistat_core::Level;

    use super::{Replicated, p_value};

    fn bits(estimate: &Replicated) -> (Option<u64>, Vec<Option<u64>>) {
        (
            estimate.point().map(f64::to_bits),
            estimate
                .draws()
                .iter()
                .map(|d| d.map(f64::to_bits))
                .collect(),
        )
    }

    #[test]
    fn the_standard_error_is_over_the_defined_draws() {
        let draws = vec![Some(1.0), None, Some(3.0), Some(5.0)];
        assert_eq!(Replicated::new(None, draws).standard_error(), Some(2.0));
        assert_eq!(
            Replicated::new(None, vec![Some(1.0)]).standard_error(),
            None
        );
    }

    #[test]
    fn an_interval_needs_enough_draws_and_no_nan() {
        let estimate = |draws: &[f64]| Replicated::with_draws(Some(0.0), draws);
        let interval = |draws: &[f64], fewest| {
            let found = estimate(draws).percentile_interval(Level::P95, fewest);
            found.map(|i| (i.lower.unwrap(), i.upper.unwrap()))
        };
        // Between draws 0 and 1 the limits are the two probabilities, exact
        // but for the rounding of the interpolation.
        let (lower, upper) = interval(&[0.0, 1.0], 2).unwrap();
        assert!((lower - 0.025).abs() <= f64::EPSILON);
        assert!((upper - 0.975).abs() <= f64::EPSILON);
        assert_eq!(interval(&[0.0, 1.0], 3), None);
        assert_eq!(interval(&[0.0, f64::NAN, 1.0], 2), None);
        assert_eq!(interval(&[], 0), None);
    }

    #[test]
    fn a_contrast_is_undefined_where_an_operand_is() {
        let a = Replicated::new(Some(0.3), vec![Some(0.4), None, Some(0.2), Some(1.0)]);
        let b = Replicated::new(Some(0.1), vec![Some(0.1), Some(0.1), None, Some(0.0)]);
        let difference = a.difference(&b).unwrap();
        assert_eq!(difference.point(), Some(0.3 - 0.1));
        assert_eq!(difference.draws(), [Some(0.4 - 0.1), None, None, Some(1.0)]);
        let ratio = a.ratio(&b).unwrap();
        assert_eq!(ratio.draws(), [Some(0.4 / 0.1), None, None, None]);
        let share = a
            .share(&Replicated::with_draws(Some(-2.0), &[-2.0, 1.0, 1.0, 0.0]))
            .unwrap();
        assert_eq!(share.point(), Some(0.3 / -2.0));
        assert_eq!(share.draws(), [Some(0.4 / -2.0), None, Some(0.2), None]);
    }

    #[test]
    fn a_ratio_needs_a_positive_denominator() {
        let one = Replicated::with_draws(Some(1.0), &[1.0, 1.0, 1.0]);
        let below = Replicated::with_draws(Some(-1.0), &[-1.0, -0.0, f64::NAN]);
        let ratio = one.ratio(&below).unwrap();
        assert_eq!(ratio.point(), None);
        assert!(ratio.draws().iter().all(Option::is_none));
    }

    #[test]
    fn without_draws_on_either_side_a_contrast_has_none() {
        let a = Replicated::new(Some(1.0), Vec::new());
        let b = Replicated::with_draws(Some(2.0), &[1.0, 2.0]);
        let difference = a.difference(&b).unwrap();
        assert_eq!(difference.point(), Some(-1.0));
        assert_eq!(difference.draws(), []);
        assert_eq!(
            Replicated::undefined().difference(&b).unwrap(),
            Replicated::undefined()
        );
    }

    #[test]
    fn draws_of_different_lengths_are_refused() {
        let a = Replicated::with_draws(Some(1.0), &[1.0, 2.0]);
        let b = Replicated::with_draws(Some(1.0), &[1.0]);
        assert!(a.difference(&b).is_err());
        assert!(Replicated::weighted_sum(&[(1.0, &a), (1.0, &b)]).is_err());
    }

    /// The sum is compensated, as Python's `sum()` over floats is, and an
    /// undefined term makes its point or draw undefined.
    #[test]
    fn a_weighted_sum_adds_as_python_does() {
        let a = Replicated::with_draws(Some(1e100), &[1e100, 1.0]);
        let b = Replicated::new(Some(1.0), vec![Some(1.0), None]);
        let c = Replicated::with_draws(Some(-1e100), &[-1e100, 2.0]);
        let sum = Replicated::weighted_sum(&[(1.0, &a), (1.0, &b), (1.0, &c)]).unwrap();
        assert_eq!(
            bits(&sum),
            bits(&Replicated::new(Some(1.0), vec![Some(1.0), None]))
        );
        let negative_zero = Replicated::with_draws(Some(-0.0), &[-0.0]);
        let zero = Replicated::weighted_sum(&[(1.0, &negative_zero)]).unwrap();
        assert_eq!(
            bits(&zero),
            bits(&Replicated::with_draws(Some(0.0), &[0.0]))
        );
        let empty = Replicated::weighted_sum(&[]).unwrap();
        assert_eq!(empty, Replicated::new(Some(0.0), Vec::new()));
        let undefined = Replicated::new(None, vec![Some(1.0), Some(1.0)]);
        assert_eq!(
            Replicated::weighted_sum(&[(1.0, &a), (2.0, &undefined)]).unwrap(),
            Replicated::undefined()
        );
    }

    #[test]
    fn the_p_value_counts_ties_on_both_sides_and_is_never_zero() {
        assert_eq!(p_value(&[], 0.0), None);
        // Nine draws above zero: (1 + 0) / 10 below, doubled.
        let above: Vec<f64> = (1..=9).map(f64::from).collect();
        assert_eq!(p_value(&above, 0.0), Some(0.2));
        assert_eq!(p_value(&[0.0, 0.0, 0.0], 0.0), Some(1.0));
        assert_eq!(p_value(&[-1.0, 1.0, f64::NAN], 0.0), Some(1.0));
        assert_eq!(
            Replicated::new(Some(1.0), vec![Some(2.0), None, Some(3.0)]).p_value(0.0),
            Some(2.0 / 3.0)
        );
    }
}
