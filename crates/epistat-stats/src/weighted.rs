//! The weighted mean and the variance with reliability weights, the effective
//! sample size of a set of weights, and limits on weights and probabilities.
//!
//! # Algorithm
//!
//! With values $x_i$, weights $w_i > 0$ and $W = \sum_i w_i$, [`try_mean`] is
//!
//! $$
//! \bar x = \frac{1}{W} \sum_i w_i x_i,
//! $$
//!
//! and [`try_variance`] divides the weighted sum of squared deviations by a
//! divisor that follows the [`WeightKind`] of the weights:
//!
//! $$
//! s^2 = \frac{\sum_i w_i (x_i - \bar x)^2}{D},
//! \qquad
//! D = \begin{cases}
//! W - \sum_i w_i^2 / W & \text{prior weights,} \cr
//! W - 1 & \text{frequency weights.}
//! \end{cases}
//! $$
//!
//! The divisor for prior weights is the reliability-weight estimator \[1\],
//! that of R's `cov.wt(method = "unbiased")` \[2\]; the one for frequency
//! weights gives the variance of the expanded rows.
//! Prior weights give the relative importance of rows, not the number of
//! observations a row stands for, so multiplying every weight by a constant
//! does not change $s^2$. Frequency weights count rows, and the variance is
//! that of the data with each row repeated $w_i$ times. With unit weights
//! both divisors are $n - 1$. Sampling weights are refused, since the
//! variance of a weighted sample is a design-based quantity this function
//! does not estimate. The
//! deviations are taken from the mean in a second pass, not through
//! $\overline{x^2} - \bar x^2$, which loses precision for a large mean and a small
//! spread. Without weights every weight is 1.
//!
//! # Summation order
//!
//! [`try_mean`] forms each product $x_i w_i$, rounded once, and divides the
//! correctly rounded sum of the products by that of the weights
//! ([`crate::sum::exact`]). Each sum is the exact sum of its terms rounded
//! once, so the mean does not depend on the order of the rows and keeps its
//! digits for values and weights of any size. The unweighted mean divides the
//! correctly rounded sum of the values by the number of rows.
//!
//! [`try_variance`] adds $w_i$, $w_i^2$, $w_i x_i$ and the weighted squared
//! deviations with [`crate::sum::blocked`], the order of the polars float sum
//! over one chunk. The result depends on the order of the rows, as that sum
//! does. The unweighted case uses the row count for $W$ and $\sum_i w_i^2$.
//!
//! # Edge cases
//!
//! Rows with a weight of zero are dropped. [`CaseWeights`] refuses a weight
//! that is NaN, infinite or negative, and weights that are all zero. The two
//! functions then return an error when the values and weights differ in
//! length, a value is NaN or infinite, or no row remains and, for
//! [`try_variance`], when fewer than two rows remain, the divisor is not
//! positive, or the weights are sampling weights. [`try_mean`] also refuses a
//! mean whose sum of products is beyond the range of `f64`.
//!
//! # Agreement with other software
//!
//! The tests compare [`try_variance`] with R's `cov.wt()` on normalised weights,
//! which uses the same divisor, to $10^{-14}$ relative, and [`try_variance`]
//! with the float sum of one chunk in polars, bit for bit, on fixed data.
//!
//! # Effective sample size and limits
//!
//! [`effective_sample_size`] is Kish's $(\sum_i w_i)^2 / \sum_i w_i^2$ \[3\], which
//! does not depend on the scale of the weights. The sums run in the order
//! given; when the squares would overflow or lose precision, the weights are
//! divided by the largest first.
//!
//! [`WeightSummary`] is the number, sum, range, mean, coefficient of variation
//! and effective sample size of the weights of one group.
//!
//! [`WeightLimits`] cuts weights at fixed values or at R's type 1 quantiles of
//! the weights, as `TrialEmulation`'s `limit_weight` does, and
//! [`ProbabilityBounds`] keeps a fitted probability, such as a propensity
//! score, inside $[l, u]$ before it is inverted into a weight. Both
//! replace a value below the lower limit by the limit and one above the upper
//! by that, $\min(\max(w, l), u)$. [`quantile_limits`] gives the type 7
//! quantiles at which `ipw::ipwtm` truncates, with the rows of the order
//! statistics each interpolates.
//!
//! [`running_products`] multiplies factors along each unit's rows in time
//! order, as the weights of a treatment or censoring process over time are
//! formed \[4\].
//!
//! # References
//!
//! 1. Cochran WG. Sampling Techniques. 3rd ed. New York: Wiley; 1977.
//!    Section 2.
//! 2. R Core Team. `cov.wt` in the R package stats, method `"unbiased"`.
//! 3. Kish L. Survey Sampling. New York: Wiley; 1965, p. 427.
//! 4. Robins JM, Hernan MA, Brumback B. Marginal structural models and causal
//!    inference in epidemiology. Epidemiology. 2000;11(5):550-60.

use epistat_core::{CaseWeights, InputError, Probability, WeightKind};

use crate::Error;
use crate::sum::{blocked, compensated, exact};

/// The rows with a positive weight, as values and weights, or the reason
/// there are none to use. Without weights every row stays and `weights` is
/// empty.
fn usable(values: &[f64], weights: Option<&[f64]>) -> Result<(Vec<f64>, Vec<f64>), Error> {
    if let Some(row) = values.iter().position(|v| !v.is_finite()) {
        return Err(InputError::NotFinite {
            what: "values",
            row,
            column: None,
        }
        .into());
    }
    let Some(weights) = weights else {
        return Ok((values.to_vec(), Vec::new()));
    };
    if weights.len() != values.len() {
        return Err(InputError::Length {
            what: "weights",
            expected: values.len(),
            found: weights.len(),
        }
        .into());
    }
    if let Some(row) = weights.iter().position(|w| !w.is_finite()) {
        return Err(InputError::NotFinite {
            what: "weights",
            row,
            column: None,
        }
        .into());
    }
    if let Some(row) = weights.iter().position(|&w| w < 0.0) {
        return Err(InputError::Domain {
            what: "weights",
            value: weights[row],
            domain: "[0, inf)",
            row: Some(row),
        }
        .into());
    }
    let (x, w): (Vec<f64>, Vec<f64>) = values
        .iter()
        .zip(weights)
        .filter(|&(_, &w)| w > 0.0)
        .map(|(&x, &w)| (x, w))
        .unzip();
    Ok((x, w))
}

/// The weighted mean $\sum_i w_i x_i / \sum_i w_i$, or the mean when
/// `weights` is `None`, the same for every kind of weights.
///
/// The correctly rounded sum of the products $x_i w_i$ over that of the
/// weights, so the mean does not depend on the order of the rows. Rows with a
/// weight of 0 leave the mean.
///
/// ```
/// use epistat_core::CaseWeights;
/// use epistat_stats::weighted::try_mean;
///
/// let x = [1.0, 2.0, 4.0];
/// let w = CaseWeights::new(&[1.0, 0.0, 3.0])?;
/// assert_eq!(try_mean(&x, Some(w))?, 3.25);
/// assert_eq!(try_mean(&x, None)?, 7.0 / 3.0);
/// // A negative weight is refused where the weights are built.
/// assert!(CaseWeights::new(&[1.0, -1.0, 1.0]).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// [`Error::Input`] when a value is NaN or infinite, the weights differ in
/// length from the values, there are no values (`Empty`), or a product of a
/// value and its weight, or the sum of the products, is beyond the range of
/// `f64` (`NotFinite`).
pub fn try_mean(values: &[f64], weights: Option<CaseWeights<'_>>) -> Result<f64, Error> {
    mean_of(values, weights.as_ref().map(CaseWeights::as_slice))
}

/// The weighted variance of `values`, with the divisor of the weights'
/// kind as the [module](self) gives it, or the sample variance when
/// `weights` is `None`.
///
/// ```
/// use epistat_core::CaseWeights;
/// use epistat_stats::weighted::try_variance;
///
/// let x = [1.0, 2.0, 4.0];
/// // Frequency weights give the variance of 1, 2, 2, 4, 4, 4.
/// let counts = CaseWeights::frequency(&[1.0, 2.0, 3.0])?;
/// let expanded = [1.0, 2.0, 2.0, 4.0, 4.0, 4.0];
/// assert!((try_variance(&x, Some(counts))? - try_variance(&expanded, None)?).abs() < 1e-14);
/// assert!(try_variance(&x, Some(CaseWeights::sampling(&[1.0, 2.0, 3.0])?)).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// [`Error::Input`] when a value is NaN or infinite, the weights differ in
/// length from the values, or fewer than two rows have a positive weight
/// (`Empty`); [`Error::NonPositiveDivisor`] when the divisor is not
/// positive, as for one row that carries all of the prior weight or
/// frequency weights that sum to 1; and [`Error::UnsupportedWeights`] for
/// sampling weights.
pub fn try_variance(values: &[f64], weights: Option<CaseWeights<'_>>) -> Result<f64, Error> {
    let kind = weights
        .as_ref()
        .map_or(WeightKind::Prior, CaseWeights::kind);
    if kind == WeightKind::Sampling {
        return Err(Error::UnsupportedWeights {
            what: "the weighted variance",
            kind,
        });
    }
    variance_of(values, weights.as_ref().map(CaseWeights::as_slice), kind)
}

fn mean_of(values: &[f64], weights: Option<&[f64]>) -> Result<f64, Error> {
    let (x, w) = usable(values, weights)?;
    if x.is_empty() {
        let what = if weights.is_some() && !values.is_empty() {
            "rows with a positive weight"
        } else {
            "values"
        };
        return Err(InputError::Empty { what }.into());
    }
    if let Some(weights) = weights
        && let Some(row) =
            (0..values.len()).find(|&i| weights[i] > 0.0 && !(values[i] * weights[i]).is_finite())
    {
        return Err(InputError::NotFinite {
            what: "a value times its weight",
            row,
            column: None,
        }
        .into());
    }
    let (numerator, denominator) = if weights.is_some() {
        (exact(x.iter().zip(&w).map(|(&x, &w)| x * w)), exact(w))
    } else {
        (exact(x.iter().copied()), x.len() as f64)
    };
    if !numerator.is_finite() {
        return Err(InputError::Domain {
            what: "the sum of the values times their weights",
            value: numerator,
            domain: "finite",
            row: None,
        }
        .into());
    }
    if denominator > 0.0 {
        Ok(numerator / denominator)
    } else {
        Err(InputError::Empty {
            what: "rows with a positive weight",
        }
        .into())
    }
}

fn variance_of(values: &[f64], weights: Option<&[f64]>, kind: WeightKind) -> Result<f64, Error> {
    let (x, w) = usable(values, weights)?;
    if x.len() < 2 {
        return Err(InputError::Empty {
            what: "two rows with a positive weight",
        }
        .into());
    }
    let (total, squares, weighted_sum, weight_of) = if weights.is_some() {
        let products: Vec<f64> = x.iter().zip(&w).map(|(&x, &w)| x * w).collect();
        let squares: Vec<f64> = w.iter().map(|&w| w * w).collect();
        (blocked(&w), blocked(&squares), blocked(&products), w)
    } else {
        let n = x.len() as f64;
        let ones = vec![1.0; x.len()];
        let products: Vec<f64> = x.iter().map(|&x| x * 1.0).collect();
        (n, n, blocked(&products), ones)
    };
    if total <= 0.0 {
        return Err(InputError::Empty {
            what: "rows with a positive weight",
        }
        .into());
    }
    let divisor = match kind {
        WeightKind::Frequency => total - 1.0,
        _ => total - squares / total,
    };
    if divisor <= 0.0 {
        return Err(Error::NonPositiveDivisor {
            what: "the divisor of the weighted variance",
        });
    }
    let mean = weighted_sum / total;
    let deviations: Vec<f64> = x
        .iter()
        .zip(&weight_of)
        .map(|(&x, &w)| w * ((x - mean) * (x - mean)))
        .collect();
    Ok(blocked(&deviations) / divisor)
}

/// Kish's effective sample size, $(\sum_i w_i)^2 / \sum_i w_i^2$, of the weights.
///
/// The value does not depend on the scale of the weights: equal weights of any
/// size give their number. A zero weight is a unit that is not in the sample
/// and counts for nothing. The result is `None` when no weight is positive,
/// since there is no sample to have a size.
///
/// # Errors
///
/// [`Error::Input`] for the first weight that is negative or not finite.
pub fn effective_sample_size(weights: &[f64]) -> Result<Option<f64>, Error> {
    let mut largest = 0.0_f64;
    for (row, &weight) in weights.iter().enumerate() {
        if !weight.is_finite() {
            return Err(InputError::NotFinite {
                what: "weights",
                row,
                column: None,
            }
            .into());
        }
        if weight < 0.0 {
            return Err(InputError::Domain {
                what: "weights",
                value: weight,
                domain: "[0, inf)",
                row: None,
            }
            .into());
        }
        largest = largest.max(weight);
    }
    if largest == 0.0 {
        return Ok(None);
    }
    let sums = |scale: f64| {
        weights
            .iter()
            .fold((0.0_f64, 0.0_f64), |(sum, sum_sq), &weight| {
                let weight = weight / scale;
                (sum + weight, sum_sq + weight * weight)
            })
    };
    let (mut sum, mut sum_sq) = sums(1.0);
    // The squares are accurate while the largest one is a normal number, and
    // the sums are finite while they have not overflowed.
    let plain = largest * largest >= f64::MIN_POSITIVE
        && sum.is_finite()
        && sum_sq.is_finite()
        && (sum * sum).is_finite();
    if !plain {
        (sum, sum_sq) = sums(largest);
    }
    Ok(Some((sum * sum) / sum_sq))
}

/// The summary of the weights of one group, as `summary` of R's `WeightIt`
/// reports it.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeightSummary {
    n: usize,
    sum: f64,
    min: f64,
    max: f64,
    mean: f64,
    coefficient_of_variation: Option<f64>,
    effective_sample_size: Option<f64>,
}

impl WeightSummary {
    /// The summary of `weights`, `None` when there are none. The sums are
    /// compensated and added in the order given.
    #[must_use]
    pub fn new(weights: impl IntoIterator<Item = f64>) -> Option<Self> {
        let weights: Vec<f64> = weights.into_iter().collect();
        let n = weights.len();
        if n == 0 {
            return None;
        }
        let sum = compensated(weights.iter().copied());
        let sum_sq = compensated(weights.iter().map(|w| w * w));
        let mean = sum / n as f64;
        let coefficient_of_variation = (n > 1 && sum_sq > 0.0).then(|| {
            let ss = compensated(weights.iter().map(|w| (w - mean) * (w - mean)));
            (ss / (n - 1) as f64).sqrt() / mean
        });
        Some(Self {
            n,
            sum,
            min: weights.iter().copied().fold(f64::INFINITY, f64::min),
            max: weights.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            mean,
            coefficient_of_variation,
            effective_sample_size: (sum_sq > 0.0).then(|| sum * sum / sum_sq),
        })
    }

    /// The number of weights.
    #[must_use]
    pub const fn n(&self) -> usize {
        self.n
    }

    /// The sum of the weights.
    #[must_use]
    pub const fn sum(&self) -> f64 {
        self.sum
    }

    /// The smallest weight.
    #[must_use]
    pub const fn min(&self) -> f64 {
        self.min
    }

    /// The largest weight.
    #[must_use]
    pub const fn max(&self) -> f64 {
        self.max
    }

    /// The mean weight.
    #[must_use]
    pub const fn mean(&self) -> f64 {
        self.mean
    }

    /// The standard deviation, with divisor $n - 1$, over the mean. `None`
    /// for fewer than two weights and when every weight is 0.
    #[must_use]
    pub const fn coefficient_of_variation(&self) -> Option<f64> {
        self.coefficient_of_variation
    }

    /// Kish's effective sample size $(\sum_i w_i)^2 / \sum_i w_i^2$, the size
    /// of an unweighted sample with the same variance of its mean. `None` when
    /// every weight is 0.
    #[must_use]
    pub const fn effective_sample_size(&self) -> Option<f64> {
        self.effective_sample_size
    }
}

/// Where weights are cut.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WeightLimits {
    /// At the `lower` and `upper` quantiles of the weights, R's type 1 (the
    /// inverse of the empirical distribution function), as `TrialEmulation`
    /// takes them. [`WeightLimits::p99`] is its `"p99"`.
    Quantiles {
        /// The probability of the lower quantile.
        lower: Probability,
        /// The probability of the upper quantile.
        upper: Probability,
    },
    /// At fixed values, as its `"weight_limits"`.
    Values {
        /// The smallest weight kept.
        lower: f64,
        /// The largest weight kept.
        upper: f64,
    },
}

impl WeightLimits {
    /// The 1st and 99th percentiles, `TrialEmulation`'s `"p99"`.
    #[must_use]
    #[expect(
        clippy::missing_panics_doc,
        reason = "0.01 and 0.99 are probabilities, so it does not panic"
    )]
    pub fn p99() -> Self {
        Self::Quantiles {
            lower: Probability::new(0.01).expect("0.01 lies in [0, 1]"),
            upper: Probability::new(0.99).expect("0.99 lies in [0, 1]"),
        }
    }

    /// The weights cut to the limits: each weight below the lower limit set
    /// to it and each above the upper set to it.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for no weights, a weight that is negative or not
    /// finite, or limits with the lower above the upper.
    pub fn apply(self, weights: &[f64]) -> Result<Vec<f64>, Error> {
        if weights.is_empty() {
            return Err(InputError::Empty { what: "weights" }.into());
        }
        if let Some(row) = weights.iter().position(|w| !w.is_finite()) {
            return Err(InputError::NotFinite {
                what: "weights",
                row,
                column: None,
            }
            .into());
        }
        if let Some(&value) = weights.iter().find(|w| **w < 0.0) {
            return Err(InputError::Domain {
                what: "weights",
                value,
                domain: "[0, inf)",
                row: None,
            }
            .into());
        }
        let (lower, upper) = match self {
            Self::Quantiles { lower, upper } => {
                let (lower, upper) = (lower.value(), upper.value());
                ordered("limits", lower, upper)?;
                let mut sorted = weights.to_vec();
                sorted.sort_by(f64::total_cmp);
                let at = |p| {
                    crate::quantile::type1(&sorted, p).ok_or(InputError::Empty { what: "weights" })
                };
                (at(lower)?, at(upper)?)
            }
            Self::Values { lower, upper } => {
                ordered("limits", lower, upper)?;
                (lower, upper)
            }
        };
        Ok(weights.iter().map(|&w| w.max(lower).min(upper)).collect())
    }
}

/// $\text{lower} \le \text{upper}$, neither NaN.
fn ordered(what: &'static str, lower: f64, upper: f64) -> Result<(), InputError> {
    if lower.is_nan() || upper.is_nan() || lower > upper {
        return Err(InputError::Domain {
            what,
            value: lower,
            domain: "at most the upper limit",
            row: None,
        });
    }
    Ok(())
}

/// Bounds a fitted probability is kept within, such as $[0.01, 0.99]$ for a
/// propensity score before it is inverted into a weight.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProbabilityBounds {
    lower: f64,
    upper: f64,
}

impl ProbabilityBounds {
    /// The bounds `[lower, upper]`.
    ///
    /// ```
    /// use epistat_core::Probability;
    /// use epistat_stats::weighted::ProbabilityBounds;
    ///
    /// let trim = Probability::new(0.01)?;
    /// let bounds = ProbabilityBounds::new(trim, trim.complement())?;
    /// assert_eq!(bounds.apply(0.001), 0.01);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when `lower` is above `upper`.
    pub fn new(lower: Probability, upper: Probability) -> Result<Self, Error> {
        let (lower, upper) = (lower.value(), upper.value());
        ordered("lower bound", lower, upper)?;
        Ok(Self { lower, upper })
    }

    /// The lower bound.
    #[must_use]
    pub const fn lower(self) -> f64 {
        self.lower
    }

    /// The upper bound.
    #[must_use]
    pub const fn upper(self) -> f64 {
        self.upper
    }

    /// $p$ moved into the bounds $[l, u]$, $\min(\max(p, l), u)$.
    #[must_use]
    pub fn apply(self, p: f64) -> f64 {
        p.max(self.lower).min(self.upper)
    }
}

/// The running products of the factors of each unit's rows: `before[r]`, the
/// product over the rows of `r`'s unit visited before `r`, and `through[r]`,
/// that product times the factor of `r`.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct RunningProducts {
    /// The product over the earlier rows of the unit, 1 for its first row.
    pub before: Vec<f64>,
    /// The product over the rows of the unit up to and including the row.
    pub through: Vec<f64>,
}

/// The running products of `factor` over the rows of each unit, the weights of
/// a treatment or censoring process over time (Robins, Hernan and Brumback
/// 2000): with $f_j$ the factor of row $j$, `through[r]` is
///
/// $$
/// T_r = \prod_{j} f_j,
/// $$
///
/// the product over the rows $j$ of the unit of row $r$ visited up to and
/// including $r$.
///
/// `rows` visits the rows with each unit's rows together and in time order;
/// the product starts again at 1 where the unit changes. A row whose factor is
/// `None` is not in the product and carries the product before it. A row that
/// `rows` does not visit is NaN in both.
///
/// ```
/// use epistat_stats::weighted::running_products;
///
/// let unit = [0, 0, 0, 1, 1];
/// let factor = [2.0, 0.5, 3.0, 4.0, 1.5];
/// let p = running_products(&unit, 0..5, |r| (r != 1).then(|| factor[r]));
/// assert_eq!(p.through, [2.0, 2.0, 6.0, 4.0, 6.0]);
/// assert_eq!(p.before, [1.0, 2.0, 2.0, 1.0, 4.0]);
/// ```
pub fn running_products(
    unit: &[u32],
    rows: impl IntoIterator<Item = usize>,
    mut factor: impl FnMut(usize) -> Option<f64>,
) -> RunningProducts {
    let n = unit.len();
    let mut before = vec![f64::NAN; n];
    let mut through = vec![f64::NAN; n];
    let mut previous = None;
    let mut product = 1.0;
    for r in rows {
        if previous != Some(unit[r]) {
            product = 1.0;
            previous = Some(unit[r]);
        }
        before[r] = product;
        if let Some(f) = factor(r) {
            product *= f;
        }
        through[r] = product;
    }
    RunningProducts { before, through }
}

/// A limit of a truncation at a quantile of R's type 7, with what moves it:
/// $(1 - h) \thinspace w_{(j)} + h \thinspace w_{(j+1)}$, the two order statistics it
/// interpolates at the position $1 + (n - 1) p = j + h$, whose rows are
/// `rows.0` and `rows.1`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct QuantileLimit {
    /// The quantile.
    pub value: f64,
    /// The rows of the order statistics $j$ and $j + 1$ (the same row when
    /// $h$ is 0 or the position is the last).
    pub rows: (usize, usize),
    /// The share of the upper order statistic.
    pub h: f64,
}

/// The type 7 quantiles of `weights` at the probabilities of `bounds`, the
/// limits at which `ipw::ipwtm(trunc = )` truncates, with the rows of the
/// order statistics each interpolates, so that a variance can let the limits
/// move with the weights. Where weights tie at an order statistic, the first
/// row in the stable sort of the weights is taken. `None` for no weights or
/// a weight that is NaN.
#[must_use]
pub fn quantile_limits(weights: &[f64], bounds: ProbabilityBounds) -> Option<[QuantileLimit; 2]> {
    let mut by_weight: Vec<usize> = (0..weights.len()).collect();
    by_weight.sort_by(|&a, &b| weights[a].total_cmp(&weights[b]));
    let sorted: Vec<f64> = by_weight.iter().map(|&r| weights[r]).collect();
    let limit = |p: f64| -> Option<QuantileLimit> {
        let value = crate::quantile::type7(&sorted, p)?;
        let (j, k, h) = crate::quantile::type7_position(sorted.len(), p)?;
        Some(QuantileLimit {
            value,
            rows: (by_weight[j], by_weight[k]),
            h,
        })
    };
    Some([limit(bounds.lower())?, limit(bounds.upper())?])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The mean of `values` under prior weights given as a slice, `None`
    /// where it is refused.
    fn mean(values: &[f64], weights: Option<&[f64]>) -> Option<f64> {
        mean_of(values, weights).ok()
    }

    /// The variance under prior weights given as a slice, `None` where it is
    /// refused.
    fn variance(values: &[f64], weights: Option<&[f64]>) -> Option<f64> {
        variance_of(values, weights, WeightKind::Prior).ok()
    }

    fn p(value: f64) -> Probability {
        Probability::new(value).unwrap()
    }

    #[test]
    fn variance_with_unit_weights_is_the_sample_variance() {
        let x = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
        let ones = [1.0; 8];
        assert_eq!(
            variance(&x, None).unwrap().to_bits(),
            variance(&x, Some(&ones)).unwrap().to_bits()
        );
        assert_eq!(
            variance(&x, None).unwrap().to_bits(),
            (32.0_f64 / 7.0).to_bits()
        );
    }

    #[test]
    fn the_scale_of_the_weights_does_not_matter() {
        let x = [1.5, 2.25, 4.0, 7.5, 3.125, 9.0];
        let w = [1.0, 2.5, 0.5, 3.0, 1.25, 2.0];
        let scaled: Vec<f64> = w.iter().map(|w| w * 8.0).collect();
        assert_eq!(
            variance(&x, Some(&w)).unwrap().to_bits(),
            variance(&x, Some(&scaled)).unwrap().to_bits()
        );
        assert_eq!(
            mean(&x, Some(&w)).unwrap().to_bits(),
            mean(&x, Some(&scaled)).unwrap().to_bits()
        );
    }

    #[test]
    fn r_agrees_on_a_small_sample() {
        // R: cov.wt(cbind(x), wt = w / sum(w))$cov and weighted.mean(x, w).
        let x = [1.5, 2.25, 4.0, 7.5, 3.125, 9.0];
        let w = [1.0, 2.5, 0.5, 3.0, 1.25, 2.0];
        let v = variance(&x, Some(&w)).unwrap();
        assert!((v - 10.656_673_569_277_109).abs() <= 1e-14 * v);
        let m = mean(&x, Some(&w)).unwrap();
        assert!((m - 5.222_560_975_609_756).abs() <= 1e-15 * m);
    }

    #[test]
    fn non_positive_weights_drop_the_row_and_bad_input_is_none() {
        let x = [1.0, 2.0, 3.0, 100.0];
        let w = [1.0, 1.0, 1.0, 0.0];
        assert_eq!(mean(&x, Some(&w)).unwrap().to_bits(), 2.0_f64.to_bits());
        assert_eq!(variance(&x, Some(&w)).unwrap().to_bits(), 1.0_f64.to_bits());
        assert_eq!(mean(&x, Some(&w[..3])), None);
        assert_eq!(mean(&[f64::NAN], None), None);
        assert_eq!(mean(&[1.0], Some(&[f64::INFINITY])), None);
        assert_eq!(mean(&[], None), None);
        assert_eq!(mean(&[1.0], Some(&[0.0])), None);
        assert_eq!(variance(&[1.0], None), None);
        assert_eq!(variance(&[1.0, 2.0], Some(&[1.0, 0.0])), None);
        let one_row = CaseWeights::new(&[1.0, 0.0]).unwrap();
        assert!(matches!(
            try_variance(&[1.0, 2.0], Some(one_row)),
            Err(Error::Input(InputError::Empty { .. }))
        ));
    }

    #[test]
    fn the_checked_forms_give_the_bits_of_the_slice_forms() {
        let x = [3.0, 1.5, 7.25, 2.0, 9.5];
        let w = [0.5, 2.0, 0.0, 1.25, 3.0];
        let weights = CaseWeights::new(&w).unwrap();
        assert_eq!(
            try_mean(&x, Some(weights)).unwrap().to_bits(),
            mean(&x, Some(&w)).unwrap().to_bits()
        );
        assert_eq!(
            try_variance(&x, Some(weights)).unwrap().to_bits(),
            variance(&x, Some(&w)).unwrap().to_bits()
        );
        assert_eq!(
            try_variance(&x, None).unwrap().to_bits(),
            variance(&x, None).unwrap().to_bits()
        );
    }

    #[test]
    fn a_negative_weight_is_refused_not_dropped() {
        let x = [1.0, 100.0, 3.0];
        let w = [1.0, -5.0, 1.0];
        assert_eq!(mean(&x, Some(&w)), None);
        assert_eq!(variance(&x, Some(&w)), None);
        assert!(matches!(
            CaseWeights::new(&w),
            Err(InputError::Domain {
                what: "weights",
                row: Some(1),
                ..
            })
        ));
        assert_eq!(mean(&[1.0], Some(&[0.0])), None);
        assert_eq!(
            CaseWeights::new(&[0.0]),
            Err(InputError::AllZero { what: "weights" })
        );
        assert_eq!(
            try_mean(&[], None),
            Err(Error::Input(InputError::Empty { what: "values" }))
        );
    }

    #[test]
    fn small_terms_keep_their_digits_and_the_order_does_not_matter() {
        // Every product x w is near 1e-16, below the last decimal a sum to 15
        // places keeps.
        let x = [1e-9, 2e-9, 3e-9];
        let w = [1e-7; 3];
        let m = mean(&x, Some(&w)).unwrap();
        assert!((m - 2e-9).abs() <= 2e-9 * f64::EPSILON);
        assert!((mean(&[1e-14, 2e-14], None).unwrap() - 1.5e-14).abs() <= 1.5e-14 * f64::EPSILON);
        // Terms of both signs whose sum is zero.
        assert_eq!(
            mean(&[-1.0, 1.0], None).unwrap().to_bits(),
            0.0_f64.to_bits()
        );
        // A naive left-to-right sum gives 0 here; the exact sum gives 1.
        let x = [1e16, 1.0, -1e16];
        assert_eq!(mean(&x, None).unwrap().to_bits(), (1.0_f64 / 3.0).to_bits());
        let reversed = [-1e16, 1.0, 1e16];
        assert_eq!(
            mean(&reversed, None).unwrap().to_bits(),
            mean(&x, None).unwrap().to_bits()
        );
    }

    #[test]
    fn a_product_or_a_sum_beyond_the_range_of_a_double_is_refused() {
        assert!(matches!(
            try_mean(&[1.0, 1e300], Some(CaseWeights::new(&[1.0, 1e10]).unwrap())),
            Err(Error::Input(InputError::NotFinite { row: 1, .. }))
        ));
        assert!(matches!(
            try_mean(&[1e308, 1e308], None),
            Err(Error::Input(InputError::Domain { .. }))
        ));
    }

    /// For $x_i = ((7919 i + 13) \bmod 10007) / 97$ and
    /// $w_i = 0.25 + ((104729 i) \bmod 1009) / 403$, the bits of the weighted
    /// mean, the unweighted mean, the weighted variance and the unweighted
    /// variance. The means are CPython's `math.fsum(x * w) / math.fsum(w)`
    /// and `math.fsum(x) / n`. The variances are what a polars float sum over
    /// one chunk gives (polars 1.41.2).
    #[test]
    fn the_bits_agree_with_cpython_and_polars() {
        let cases: [(usize, [u64; 4]); 8] = [
            (
                2,
                [
                    0x4052_64E9_4087_BFA1,
                    0x4044_7A0F_D5C5_F02A,
                    0x40AA_08F4_76BC_5570,
                    0x40AA_08F4_76BC_556D,
                ],
            ),
            (
                3,
                [
                    0x4051_079F_8408_D395,
                    0x4047_B143_BD24_1198,
                    0x4086_C7D0_0280_9A72,
                    0x409B_F94A_3B83_5098,
                ],
            ),
            (
                127,
                [
                    0x404A_9E47_4899_8D86,
                    0x4049_E1EE_163C_4E63,
                    0x4085_DA89_7DC2_A0A8,
                    0x408C_4443_FBF1_69C2,
                ],
            ),
            (
                128,
                [
                    0x404A_9BD9_177B_E140,
                    0x4049_E1FA_B8BE_0547,
                    0x4085_8F9E_F211_A5CD,
                    0x408C_0B49_88F9_D87B,
                ],
            ),
            (
                129,
                [
                    0x404A_7CAF_D0B7_B111,
                    0x4049_CCAB_47CA_2714,
                    0x4085_8120_90FF_3F54,
                    0x408B_EFCD_CCFC_6F03,
                ],
            ),
            (
                300,
                [
                    0x404A_2CF2_DED2_465A,
                    0x4049_D604_FF30_CEA1,
                    0x408B_C608_BC97_215C,
                    0x408B_E6C6_42F0_F6F0,
                ],
            ),
            (
                1000,
                [
                    0x4049_E4CE_AB9E_20BB,
                    0x4049_D334_8D1F_3A0A,
                    0x408A_EEB3_0650_1F45,
                    0x408B_C500_683B_7D00,
                ],
            ),
            (
                5000,
                [
                    0x4049_CC0C_FC4B_51E9,
                    0x4049_CA2A_A853_118E,
                    0x408B_8E1F_289A_7EED,
                    0x408B_BBB8_8611_2E6F,
                ],
            ),
        ];
        for (n, expected) in cases {
            let x: Vec<f64> = (0..n)
                .map(|i| ((i * 7919 + 13) % 10007) as f64 / 97.0)
                .collect();
            let w: Vec<f64> = (0..n)
                .map(|i| 0.25 + ((i * 104_729) % 1009) as f64 / 403.0)
                .collect();
            let got = [
                mean(&x, Some(&w)).unwrap(),
                mean(&x, None).unwrap(),
                variance(&x, Some(&w)).unwrap(),
                variance(&x, None).unwrap(),
            ];
            for (g, e) in got.iter().zip(expected) {
                assert_eq!(g.to_bits(), e, "n = {n}");
            }
        }
    }

    #[test]
    fn a_summary_of_zero_weights_has_no_effective_sample_size() {
        let none = WeightSummary::new([0.0, 0.0]).unwrap();
        assert_eq!((none.n(), none.sum()), (2, 0.0));
        assert_eq!(none.effective_sample_size(), None);
        assert_eq!(none.coefficient_of_variation(), None);
        let some = WeightSummary::new([1.0, 3.0, 0.0]).unwrap();
        assert_eq!(some.effective_sample_size(), Some(1.6));
        assert_eq!(WeightSummary::new([]), None);
    }

    #[test]
    fn kish_effective_sample_size() {
        assert_eq!(effective_sample_size(&[2.0; 5]), Ok(Some(5.0)));
        assert_eq!(effective_sample_size(&[0.0, 0.0]), Ok(None));
        assert_eq!(effective_sample_size(&[]), Ok(None));
        // (1 + 3)^2 / (1 + 9).
        assert_eq!(effective_sample_size(&[1.0, 3.0, 0.0]), Ok(Some(1.6)));
        // Squares that underflow are scaled first.
        assert_eq!(effective_sample_size(&[1e-200, 1e-200]), Ok(Some(2.0)));
        assert!(effective_sample_size(&[1.0, -1.0]).is_err());
        assert!(effective_sample_size(&[1.0, f64::NAN]).is_err());
    }

    #[test]
    fn weight_limits_cut_at_values_and_quantiles() {
        let w = WeightLimits::Values {
            lower: 1.0,
            upper: 3.0,
        }
        .apply(&[5.0, 0.5, 2.0])
        .unwrap();
        assert_eq!(w, vec![3.0, 1.0, 2.0]);
        // quantile(1:10, c(0.1, 0.99), type = 1) in R is 1 and 10.
        let x: Vec<f64> = (1..=10).map(f64::from).collect();
        let cut = WeightLimits::Quantiles {
            lower: p(0.15),
            upper: p(0.85),
        }
        .apply(&x)
        .unwrap();
        assert_eq!(cut[0], 2.0);
        assert_eq!(cut[9], 9.0);
        assert_eq!(WeightLimits::p99().apply(&x).unwrap(), x);
        assert!(
            WeightLimits::Values {
                lower: 2.0,
                upper: 1.0
            }
            .apply(&[1.0])
            .is_err()
        );
        assert!(WeightLimits::p99().apply(&[]).is_err());
        assert!(WeightLimits::p99().apply(&[-1.0]).is_err());
        // A probability below 0 is refused where it is made, and quantile
        // limits out of order where they are applied.
        assert!(Probability::new(-0.1).is_err());
        assert!(
            WeightLimits::Quantiles {
                lower: p(0.6),
                upper: p(0.5)
            }
            .apply(&[1.0])
            .is_err()
        );
    }

    #[test]
    fn probability_bounds_clamp() {
        let b = ProbabilityBounds::new(p(0.01), p(0.99)).unwrap();
        assert_eq!(b.apply(0.0), 0.01);
        assert_eq!(b.apply(0.5), 0.5);
        assert_eq!(b.apply(1.0), 0.99);
        assert_eq!((b.lower(), b.upper()), (0.01, 0.99));
        assert!(ProbabilityBounds::new(p(0.6), p(0.4)).is_err());
        assert!(Probability::new(-0.1).is_err());
        assert!(Probability::new(f64::NAN).is_err());
    }

    #[test]
    fn quantile_limits_name_the_order_statistics_they_interpolate() {
        // Sorted, the weights are 1, 2, 3, 4, 5 at rows 1, 4, 0, 3, 2. The
        // 10% position 1.4 lies between rows 1 and 4, and the 75% position 4
        // is row 3.
        let w = [3.0, 1.0, 5.0, 4.0, 2.0];
        let [lo, hi] =
            quantile_limits(&w, ProbabilityBounds::new(p(0.1), p(0.75)).unwrap()).unwrap();
        assert_eq!(lo.rows, (1, 4));
        assert!((lo.h - 0.4).abs() < 1e-15);
        assert_eq!(
            lo.value,
            crate::quantile::type7(&[1.0, 2.0, 3.0, 4.0, 5.0], 0.1).unwrap()
        );
        assert_eq!((hi.rows, hi.h, hi.value), ((3, 3), 0.0, 4.0));
        assert!(quantile_limits(&[], ProbabilityBounds::new(p(0.1), p(0.9)).unwrap()).is_none());
    }
}
