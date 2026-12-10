//! A discrete exponential family on consecutive integers: a distribution
//! with given weights, tilted by $\exp(\theta x)$.
//!
//! With base weights $w(x)$ on the integers $l, l + 1, \dots, h$, some of
//! which may be 0, the tilted distribution with slope $\theta$ is
//!
//! $$
//! \Pr(X = x; \theta) = \frac{w(x) \exp(\theta x)}{\sum_j w(j) \exp(\theta j)}.
//! $$
//!
//! Every conditional distribution of an exact test on a sufficient statistic
//! has this form, with $\theta$ the parameter the statistic is sufficient for:
//! Fisher's noncentral hypergeometric distribution, with $w$ the central
//! hypergeometric probabilities and $\theta$ the log odds ratio
//! ([`super::hypergeometric::Noncentral`]), and the distribution of a
//! sufficient statistic of exact conditional logistic regression, with $w$
//! the number of response vectors that give each value \[1\].
//!
//! # Algorithm
//!
//! [`Tilted`] holds $\log w(x)$, $-\infty$ where a weight is 0, and forms the
//! probabilities as
//!
//! $$
//! \Pr(X = x; \theta) = \frac{\exp(\log w(x) + \theta x - c)}{\sum_j \exp(\log w(j) + \theta j - c)},
//! $$
//!
//! with $c$ the largest exponent, so that neither large weights nor an
//! extreme $\theta$ overflow, and adds them in the order of the support. At
//! $\theta = -\infty$ all the mass is on the smallest point of the support and at
//! $\theta = \infty$ on the largest. The tails are sums of the point probabilities,
//! the upper one formed directly rather than as a complement.
//! [`Tilted::at_slope`] forms the probabilities at another slope in a buffer
//! the caller keeps, with the same bits, for a search that reads only a few
//! sums at each slope. The derivatives of the mean and the tails in $\theta$, by
//! which such a search can take Newton steps, are covariances with $X$: with
//! $\mu = \mathbb{E}(X; \theta)$,
//!
//! $$
//! \begin{aligned}
//! \frac{\partial}{\partial \theta} \mathbb{E}(X; \theta) &= \operatorname{Var}(X; \theta), \cr
//! \frac{\partial}{\partial \theta} \Pr(X > x; \theta) &= \sum_{u > x} (u - \mu) \Pr(X = u; \theta), \cr
//! \frac{\partial}{\partial \theta} \Pr(X \le x; \theta) &= \sum_{u \le x} (u - \mu) \Pr(X = u; \theta).
//! \end{aligned}
//! $$
//!
//! # References
//!
//! 1. Hirji KF, Mehta CR, Patel NR. Computing distributions for exact
//!    logistic regression. J Am Stat Assoc. 1987;82(400):1110-7.

use epistat_core::InputError;

use super::discrete::{floor_count, integer_point};
use crate::Error;

/// The largest magnitude, $2^{53}$, at which every integer is an exact `f64`.
const MAX_POINT: f64 = 9_007_199_254_740_992.0;

/// A discrete exponential family on consecutive integers: base weights
/// tilted by $\exp(\theta x)$.
///
/// The probabilities of the whole support are formed when it is built, in
/// $O(h - l)$ operations for a support from $l$ to $h$, and the methods read
/// them.
///
/// ```
/// use epistat_kernels::math;
/// use epistat_stats::dist::tilted::Tilted;
///
/// // Weights 1, 0, 2 and 1 on the points -1 to 2.
/// let base = Tilted::new(-1.0, &[0.0, f64::NEG_INFINITY, math::ln(2.0), 0.0])?;
/// assert_eq!(base.support(), (-1.0, 2.0));
/// assert!((base.pmf(1.0) - 0.5).abs() < 1e-15);
/// assert_eq!(base.pmf(0.0), 0.0);
/// let tilted = base.with_slope(1.0)?;
/// assert!(tilted.mean() > base.mean());
/// # Ok::<(), epistat_stats::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Tilted {
    lo: f64,
    slope: f64,
    ln_weights: Vec<f64>,
    probabilities: Vec<f64>,
}

impl Tilted {
    /// The distribution with base weights $\exp(\ell_i)$ on the integers
    /// $l + i$, with $\ell_i$ = `ln_weights[i]` and $l$ = `lowest`, at slope 0. Weights of `-inf` are points of
    /// zero weight, and those at either end are dropped, so that the
    /// support starts and ends at a point of positive weight.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when `lowest` is not an integer of magnitude at most
    /// $2^{53}$, a weight is NaN or `inf`, no weight is positive, or the
    /// support reaches past $2^{53}$.
    pub fn new(lowest: f64, ln_weights: &[f64]) -> Result<Self, Error> {
        if !(lowest.fract() == 0.0 && lowest.abs() <= MAX_POINT) {
            return Err(InputError::Domain {
                what: "lowest",
                value: lowest,
                domain: "an integer of magnitude at most 2^53",
                row: None,
            }
            .into());
        }
        if let Some(row) = ln_weights
            .iter()
            .position(|w| w.is_nan() || *w == f64::INFINITY)
        {
            return Err(InputError::NotFinite {
                what: "ln_weights",
                row,
                column: None,
            }
            .into());
        }
        let Some(first) = ln_weights.iter().position(|w| w.is_finite()) else {
            return Err(InputError::Empty {
                what: "positive weights",
            }
            .into());
        };
        let last = ln_weights
            .iter()
            .rposition(|w| w.is_finite())
            .unwrap_or(first);
        #[expect(
            clippy::cast_precision_loss,
            reason = "the offsets are checked against 2^53 just below"
        )]
        let (lo, hi) = (lowest + first as f64, lowest + last as f64);
        if hi > MAX_POINT {
            return Err(InputError::Domain {
                what: "support",
                value: hi,
                domain: "integers of magnitude at most 2^53",
                row: None,
            }
            .into());
        }
        let ln_weights = ln_weights[first..=last].to_vec();
        Ok(Self::from_logs(lo, ln_weights, 0.0))
    }

    /// The distribution on the same base weights at slope `slope`, which
    /// may be infinite, without checking the weights again. A search over
    /// the slope, such as that of a conditional maximum likelihood
    /// estimate, takes its steps through this.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a NaN `slope`.
    pub fn with_slope(&self, slope: f64) -> Result<Self, Error> {
        if slope.is_nan() {
            return Err(InputError::NotFinite {
                what: "slope",
                row: 0,
                column: None,
            }
            .into());
        }
        Ok(Self::from_logs(self.lo, self.ln_weights.clone(), slope))
    }

    /// The distribution with slope `slope`, not NaN, over a support starting
    /// at `lo` whose base weights have the logarithms `ln_weights`, the
    /// first and the last of them finite.
    pub(crate) fn from_logs(lo: f64, ln_weights: Vec<f64>, slope: f64) -> Self {
        let mut probabilities = Vec::new();
        fill(lo, &ln_weights, slope, &mut probabilities);
        Self {
            lo,
            slope,
            ln_weights,
            probabilities,
        }
    }

    /// The point probabilities of the distribution on the same base weights
    /// at slope `slope`, which may be infinite, formed in `buffer` without
    /// building a new distribution. A search over the slope that reads a few
    /// sums at each step takes them from this, with one buffer for every
    /// step. The probabilities have the bits of those of
    /// [`with_slope`](Self::with_slope) at the same slope.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a NaN `slope`.
    pub fn at_slope<'a>(
        &self,
        slope: f64,
        buffer: &'a mut Vec<f64>,
    ) -> Result<Probabilities<'a>, Error> {
        if slope.is_nan() {
            return Err(InputError::NotFinite {
                what: "slope",
                row: 0,
                column: None,
            }
            .into());
        }
        fill(self.lo, &self.ln_weights, slope, buffer);
        Ok(Probabilities {
            lo: self.lo,
            probabilities: buffer,
        })
    }

    /// The point probabilities and the sums of this distribution.
    fn view(&self) -> Probabilities<'_> {
        Probabilities {
            lo: self.lo,
            probabilities: &self.probabilities,
        }
    }

    /// The slope $\theta$.
    #[must_use]
    pub const fn slope(&self) -> f64 {
        self.slope
    }

    /// The smallest and the largest value of the support, each a point of
    /// positive weight.
    #[must_use]
    pub fn support(&self) -> (f64, f64) {
        #[expect(
            clippy::cast_precision_loss,
            reason = "the support lies within 2^53 of 0"
        )]
        let width = (self.probabilities.len() - 1) as f64;
        (self.lo, self.lo + width)
    }

    /// The logarithms of the base weights over the support, in order,
    /// `-inf` where a weight is 0.
    #[must_use]
    pub fn ln_weights(&self) -> &[f64] {
        &self.ln_weights
    }

    /// The point probabilities over the support, in order.
    #[must_use]
    pub fn probabilities(&self) -> &[f64] {
        &self.probabilities
    }

    /// The index of the integer $x$ in the support, if it is in it.
    fn index(&self, x: f64) -> Option<usize> {
        let (lo, hi) = self.support();
        let x = integer_point(x)?;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a whole number offset within the support"
        )]
        (x >= lo && x <= hi).then_some((x - lo) as usize)
    }

    /// $\Pr(X = x; \theta)$, 0 outside the support or for an $x$ that is not an
    /// integer, NaN for a NaN $x$.
    #[must_use]
    pub fn pmf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        self.index(x).map_or(0.0, |i| self.probabilities[i])
    }

    /// $\Pr(X \le x; \theta)$, the point probabilities summed upward from the
    /// bottom of the support, with $x$ taken down to an integer as
    /// $\lfloor x + 10^{-7} \rfloor$.
    #[must_use]
    pub fn cdf(&self, x: f64) -> f64 {
        self.view().cdf(x)
    }

    /// $\Pr(X > x; \theta)$, the point probabilities above $x$ summed upward,
    /// formed directly rather than as `1 - cdf`.
    #[must_use]
    pub fn sf(&self, x: f64) -> f64 {
        self.view().sf(x)
    }

    /// The mean, $\sum_x x \Pr(X = x; \theta)$.
    #[must_use]
    pub fn mean(&self) -> f64 {
        self.view().mean()
    }

    /// The variance, $\sum_x (x - \mu)^2 \Pr(X = x; \theta)$ about the [mean](Self::mean).
    #[must_use]
    pub fn variance(&self) -> f64 {
        self.view().variance()
    }
}

/// The point probabilities of a [`Tilted`] distribution at one slope, from
/// [`Tilted::at_slope`], with its tails and moments.
#[derive(Clone, Copy, Debug)]
pub struct Probabilities<'a> {
    lo: f64,
    probabilities: &'a [f64],
}

impl Probabilities<'_> {
    /// The point probabilities over the support, in order.
    #[must_use]
    pub const fn probabilities(&self) -> &[f64] {
        self.probabilities
    }

    /// $\Pr(X \le x; \theta)$, the point probabilities summed upward from the
    /// bottom of the support, with $x$ taken down to an integer as
    /// $\lfloor x + 10^{-7} \rfloor$.
    #[must_use]
    pub fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let x = floor_count(x);
        let mut at = self.lo;
        let mut total = 0.0;
        for &p in self.probabilities {
            if at > x {
                break;
            }
            total += p;
            at += 1.0;
        }
        total
    }

    /// $\Pr(X > x; \theta)$, the point probabilities above $x$ summed upward,
    /// formed directly rather than as `1 - cdf`.
    #[must_use]
    pub fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let x = floor_count(x);
        let mut at = self.lo;
        let mut total = 0.0;
        for &p in self.probabilities {
            if at > x {
                total += p;
            }
            at += 1.0;
        }
        total
    }

    /// The mean, $\sum_x x \Pr(X = x; \theta)$.
    #[must_use]
    pub fn mean(&self) -> f64 {
        let mut at = self.lo;
        let mut total = 0.0;
        for &p in self.probabilities {
            total += at * p;
            at += 1.0;
        }
        total
    }

    /// The variance, $\sum_x (x - \mu)^2 \Pr(X = x; \theta)$ about the [mean](Self::mean).
    #[must_use]
    pub fn variance(&self) -> f64 {
        let mean = self.mean();
        let mut at = self.lo;
        let mut total = 0.0;
        for &p in self.probabilities {
            let d = at - mean;
            total += d * d * p;
            at += 1.0;
        }
        total
    }

    /// $\Pr(X \le x; \theta)$ as [`cdf`](Self::cdf) gives it, and its derivative in
    /// $\theta$, $\sum_{u \le x} (u - \mu) \Pr(X = u; \theta)$, which is never positive.
    #[must_use]
    pub fn cdf_with_derivative(&self, x: f64) -> (f64, f64) {
        if x.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        let (mean, x) = (self.mean(), floor_count(x));
        let mut at = self.lo;
        let (mut total, mut slope) = (0.0, 0.0);
        for &p in self.probabilities {
            if at > x {
                break;
            }
            total += p;
            slope += (at - mean) * p;
            at += 1.0;
        }
        (total, slope)
    }

    /// $\Pr(X > x; \theta)$ as [`sf`](Self::sf) gives it, and its derivative in
    /// $\theta$, $\sum_{u > x} (u - \mu) \Pr(X = u; \theta)$, which is never negative.
    #[must_use]
    pub fn sf_with_derivative(&self, x: f64) -> (f64, f64) {
        if x.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        let (mean, x) = (self.mean(), floor_count(x));
        let mut at = self.lo;
        let (mut total, mut slope) = (0.0, 0.0);
        for &p in self.probabilities {
            if at > x {
                total += p;
                slope += (at - mean) * p;
            }
            at += 1.0;
        }
        (total, slope)
    }

    /// The [mean](Self::mean) and its derivative in $\theta$, the
    /// [variance](Self::variance).
    #[must_use]
    pub fn mean_with_derivative(&self) -> (f64, f64) {
        (self.mean(), self.variance())
    }
}

/// Fill `out` with the probabilities at slope `slope`, not NaN, of the base
/// weights with logarithms `ln_weights`, the first and the last finite, on
/// the support from `lo`.
fn fill(lo: f64, ln_weights: &[f64], slope: f64, out: &mut Vec<f64>) {
    let size = ln_weights.len();
    out.clear();
    out.resize(size, 0.0);
    if slope == f64::NEG_INFINITY {
        out[0] = 1.0;
    } else if slope == f64::INFINITY {
        out[size - 1] = 1.0;
    } else {
        let mut x = 0.0;
        for (p, &l) in out.iter_mut().zip(ln_weights) {
            *p = l + slope * (lo + x);
            x += 1.0;
        }
        let top = out.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
        for p in out.iter_mut() {
            *p -= top;
        }
        epistat_kernels::math::exp_in_place(out);
        let total: f64 = out.iter().sum();
        for p in out.iter_mut() {
            *p /= total;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuses_what_is_not_a_distribution() {
        assert!(Tilted::new(0.5, &[0.0]).is_err());
        assert!(Tilted::new(0.0, &[]).is_err());
        assert!(Tilted::new(0.0, &[f64::NEG_INFINITY]).is_err());
        assert!(Tilted::new(0.0, &[0.0, f64::NAN]).is_err());
        assert!(Tilted::new(0.0, &[f64::INFINITY]).is_err());
        assert!(
            Tilted::new(0.0, &[0.0])
                .unwrap()
                .with_slope(f64::NAN)
                .is_err()
        );
    }

    #[test]
    fn trims_zero_weights_at_the_ends() {
        let w = [
            f64::NEG_INFINITY,
            0.0,
            f64::NEG_INFINITY,
            0.0,
            f64::NEG_INFINITY,
        ];
        let d = Tilted::new(-3.0, &w).unwrap();
        assert_eq!(d.support(), (-2.0, 0.0));
        assert_eq!(d.probabilities(), &[0.5, 0.0, 0.5]);
        assert_eq!(d.pmf(-2.0), 0.5);
        assert_eq!(d.pmf(-1.0), 0.0);
        assert_eq!(d.pmf(-1.5), 0.0);
        assert_eq!(d.cdf(-2.0), 0.5);
        assert_eq!(d.sf(-2.0), 0.5);
        assert_eq!(d.mean(), -1.0);
        assert_eq!(d.variance(), 1.0);
    }

    #[test]
    fn a_slope_in_a_buffer_has_the_bits_of_a_new_distribution() {
        let d = Tilted::new(-2.0, &[0.3, f64::NEG_INFINITY, 1.0, -0.5, 2.0]).unwrap();
        let mut buffer = vec![9.0; 11];
        for slope in [f64::NEG_INFINITY, -3.5, 0.0, 0.25, 40.0, f64::INFINITY] {
            let new = d.with_slope(slope).unwrap();
            let at = d.at_slope(slope, &mut buffer).unwrap();
            assert_eq!(at.probabilities(), new.probabilities());
            for x in [-2.0, -0.5, 1.0, 2.0] {
                assert_eq!(at.cdf(x).to_bits(), new.cdf(x).to_bits());
                assert_eq!(at.sf(x).to_bits(), new.sf(x).to_bits());
            }
            assert_eq!(at.mean().to_bits(), new.mean().to_bits());
            assert_eq!(at.variance().to_bits(), new.variance().to_bits());
        }
        assert!(d.at_slope(f64::NAN, &mut buffer).is_err());
    }

    #[test]
    fn infinite_slopes_put_the_mass_on_an_end() {
        let d = Tilted::new(2.0, &[0.0, 1.0, 0.5]).unwrap();
        assert_eq!(d.with_slope(f64::NEG_INFINITY).unwrap().pmf(2.0), 1.0);
        assert_eq!(d.with_slope(f64::INFINITY).unwrap().pmf(4.0), 1.0);
        // A slope far beyond the weights' range overflows nothing.
        let far = d.with_slope(1e6).unwrap();
        assert_eq!(far.pmf(4.0), 1.0);
        assert_eq!(far.slope(), 1e6);
    }
}
