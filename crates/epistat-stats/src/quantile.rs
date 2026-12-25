//! Sample quantiles, weighted and unweighted.
//!
//! The functions take a sample sorted ascending and a probability in $[0, 1]$.
//! Types 1 and 7 are those of Hyndman and Fan \[1\] and give the same doubles as
//! R's `quantile()`.
//!
//! # Algorithm
//!
//! Let $x_{(1)} \le \dots \le x_{(n)}$ be the order statistics, counted from one as R
//! defines them, and $p$ the probability. [`type7`], the default of R, uses
//!
//! $$
//! j = 1 + (n - 1) p, \qquad l = \lfloor j \rfloor, \qquad u = \lceil j \rceil, \qquad
//! h = j - l, \qquad Q(p) = (1 - h) \thinspace x_{(l)} + h \thinspace x_{(u)}.
//! $$
//!
//! When $h = 0$ or $x_{(l)} = x_{(u)}$ the result is $x_{(l)}$ unchanged, which is
//! what R does and avoids the rounding of $(1 - h) a + h b$ when both terms are
//! equal. The code subtracts one from $l$ and $u$ to index the slice.
//!
//! [`type1`] is the inverse of the empirical distribution function. With
//! $\epsilon$ the machine epsilon and $j = \lfloor n p + 4 \epsilon \rfloor$,
//!
//! $$
//! r = \begin{cases} j + 1 & \text{if } n p > j, \cr j & \text{otherwise,} \end{cases}
//! \qquad Q(p) = x_{(\min(\max(r, 1), n))}.
//! $$
//!
//! R adds the four epsilons, so that a product $n p$ which rounded to just below an
//! integer still counts as that integer.
//!
//! [`weighted_type1`] is the same rule on a weighted sample. With cumulative
//! weights $W_i = w_1 + \dots + w_i$ and total $W_n$,
//!
//! $$
//! Q(p) = x_{(i)} \quad \text{for the smallest } i \text{ with } w_i > 0 \text{ and } W_i \ge p W_n.
//! $$
//!
//! This is the inverse of the weighted empirical distribution function, the
//! rule numpy applies for `method="inverted_cdf"` with `weights`. With equal
//! weights $W_i = i w$ and the condition reads $i \ge n p$, which is [`type1`]
//! ($\lceil n p \rceil$ clamped to $1, \dots, n$). A value with weight zero is never
//! returned, so $p = 0$ gives the smallest value that has weight. A weight
//! that is a positive integer $k$ acts as $k$ copies of the value. Multiplying
//! all weights by a constant changes no result, apart from the rounding of the
//! sums when the weights are not exactly summable. The cumulative weights are
//! plain left-to-right sums, so a rank can differ by one from [`type1`] at a
//! boundary when equal weights such as 0.1 do not add up exactly.
//!
//! There is no weighted [`type7`] among the Hyndman and Fan types. Type 7
//! interpolates between order statistics at $1 + (n - 1) p$, a position that
//! counts observations, and weights do not say how many observations there
//! are. The frequency-weight form in Hmisc's `wtd.quantile` depends on the
//! scale of the weights. [`WeightedRule::Interpolated`] below is one form that
//! keeps type 7 under equal weights and does not depend on the scale, but it is
//! not a standard definition.
//!
//! # Weighted quantiles of a column
//!
//! [`weighted_quantiles`] takes an unsorted column with missing values and
//! returns several quantiles in one call. A row is used when its value is
//! present and its weight positive. The used rows are sorted by value, NaN
//! after every number and equal values in input order, with a stable parallel
//! merge sort. Then, under [`WeightedRule::InverseCdf`], with $W_k$ the running
//! sum of the weights in that order and $W_n$ the total, the quantile is the
//! first value whose $W_k$ reaches $p W_n$, found by a binary search, and the
//! last value when none does. [`QuantileSearch`] says what reaching means:
//!
//! $$
//! \text{Exact: } W_k \ge p W_n, \qquad
//! \text{Tolerant: } W_k \ge p W_n - \max(10^{-12}, 10^{-12} \lvert p W_n \rvert).
//! $$
//!
//! The tolerance keeps a running sum that rounds a little below the target,
//! such as ten weights of 0.1 at the median, from moving the result to the
//! next value. It is not derived from the rounding of the sum, which grows
//! with the number of rows, and is kept for agreement with an existing rule;
//! prefer `Exact`. The bootstrap of weighted quantile differences in
//! epistat-inference uses the same search.
//!
//! Under [`WeightedRule::Interpolated`] the weights are rescaled to sum to the
//! number of used rows $n$, by $w_k n / W$ with $W$ their compensated sum, and
//! value $k$ occupies the positions from the running sum of the rescaled
//! weights before it up to that sum plus its own. Rows of equal value are
//! ordered by weight, since the running sum adds them in that order. With
//! $j = p (n - 1)$, $l = \lfloor j \rfloor$, $u = \min(l + 1, n - 1)$
//! and $h = j - l$, the quantile is
//!
//! $$
//! Q(p) = \tilde x_l (1 - h) + \tilde x_u h,
//! $$
//!
//! where $\tilde x_i$ is the value whose stretch contains the whole position $i$,
//! the first value whose stretch ends above $i + 10^{-9}$. The $10^{-9}$ keeps a
//! rounding error at a boundary from moving the result to the next value; it
//! too is not derived. Without weights $\tilde x_i$ is the order statistic at $i$,
//! counted from 0, and the rule is [`type7`] with the product formed as written here, which
//! can differ from [`type7`] in the last bit.
//!
//! # Other forms
//!
//! - [`type7_ratio`] takes $p = a / b$ for integers $a$ = `numerator` and
//!   $b$ = `denominator`. The position
//!   $(n - 1) a$ is split by integer division by $b$ into $l$ and a remainder,
//!   and $h$ is the remainder over $b$. The probability is never rounded. The
//!   result can differ from [`type7`] in the last bits, because $h$ is formed
//!   differently.
//! - [`type7_counts`] is [`type7`] of the sample in which each value appears a
//!   whole number of times, R's `quantile(rep(x, counts), p)`, without
//!   forming that sample. With $N$ the total count the index is
//!   $1 + (N - 1) p$ as above, and the order statistic of rank $r$ is the
//!   first value whose running count reaches $r$. With counts of 1 it gives
//!   the doubles of [`type7`].
//! - [`type7_unsorted`] needs no sorted input. It selects the element at $l$ and
//!   then the element at $u$ among the larger ones, using `f64::total_cmp`, and
//!   reorders the slice. It returns the same doubles as [`type7`] on the sorted
//!   sample.
//!
//! A rounded-rank quantile, which is not a Hyndman and Fan type, is
//! [`crate::compat::rounded_rank`].
//!
//! # Edge cases
//!
//! All functions return `None` for an empty sample, for a sample that contains
//! NaN, and for $p$ outside $[0, 1]$, including NaN. A quantile of a sample with
//! a missing value does not exist, and a sort would place the NaN at one end and
//! return a number. The functions that take a sorted sample also return `None`
//! when a value is below the one before it, since an order statistic read from
//! an unsorted sample is a wrong number; sort the sample first, with
//! `sort_by(f64::total_cmp)`, or use [`type7_unsorted`]. [`weighted_type1`] also returns `None` for a negative or
//! non-finite weight, a total weight of zero or one that overflows, and for
//! values and weights of different lengths. Weights of zero are allowed.
//! [`type7_ratio`] also returns `None` for a zero denominator, a
//! numerator above the denominator, or an overflow in $(n - 1) a$. The
//! check for NaN and order reads the whole sample once, which is linear in its
//! length.
//!
//! # References
//!
//! 1. Hyndman RJ, Fan Y. Sample quantiles in statistical packages. The American
//!    Statistician 1996;50:361-365.

use rayon::slice::ParallelSliceMut;

/// R's type 7, the default of R and of most software: linear interpolation
/// between the order statistics at $1 + (n - 1) p$. `None` for a sample that
/// is not sorted ascending; [`type7_unsorted`] takes one in any order.
#[must_use]
pub fn type7(sorted: &[f64], p: f64) -> Option<f64> {
    if !sorted_without_nan(sorted) {
        return None;
    }
    let (lo, hi, h) = type7_position(sorted.len(), p)?;
    Some(interpolate(sorted[lo], sorted[hi], h))
}

/// [`type7`] for an unsorted sample, which it partially reorders.
#[must_use]
pub fn type7_unsorted(values: &mut [f64], p: f64) -> Option<f64> {
    if has_nan(values) {
        return None;
    }
    let (lo, hi, h) = type7_position(values.len(), p)?;
    values.select_nth_unstable_by(lo, f64::total_cmp);
    let low = values[lo];
    if hi == lo {
        return Some(low);
    }
    let (_, high, _) = values[lo + 1..].select_nth_unstable_by(hi - lo - 1, f64::total_cmp);
    Some(interpolate(low, *high, h))
}

/// [`type7`] at the probability `numerator / denominator`, which avoids
/// rounding the probability. `None` for a sample that is not sorted.
#[must_use]
pub fn type7_ratio(sorted: &[f64], numerator: usize, denominator: usize) -> Option<f64> {
    let n = sorted.len();
    if n == 0 || denominator == 0 || numerator > denominator || !sorted_without_nan(sorted) {
        return None;
    }
    let position = numerator.checked_mul(n - 1)?;
    let lo = position / denominator;
    let remainder = position % denominator;
    if remainder == 0 {
        return Some(sorted[lo]);
    }
    let h = remainder as f64 / denominator as f64;
    Some(interpolate(sorted[lo], sorted[lo + 1], h))
}

/// [`type7`] at each of `probabilities` of the sample in which `sorted[i]`
/// appears `counts[i]` times, R's `quantile(rep(sorted, counts),
/// probabilities, type = 7)`. A value with count 0 is not in the sample.
/// `None` for a sample that is not sorted, counts of another length than the
/// sample, a count that is not a whole number at least 0, a total count of 0
/// or above $2^{53}$, and a probability outside $[0, 1]$.
///
/// ```
/// use epistat_stats::quantile::{type7, type7_counts};
///
/// let got = type7_counts(&[1.0, 2.0, 3.0], &[1.0, 3.0, 0.0], &[0.5, 0.9]);
/// let repeated = [1.0, 2.0, 2.0, 2.0];
/// assert_eq!(got, Some(vec![2.0, type7(&repeated, 0.9).unwrap()]));
/// ```
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the total is a whole number checked against 2^53"
)]
pub fn type7_counts(sorted: &[f64], counts: &[f64], probabilities: &[f64]) -> Option<Vec<f64>> {
    if sorted.len() != counts.len()
        || !sorted_without_nan(sorted)
        || counts
            .iter()
            .any(|c| !(c.is_finite() && *c >= 0.0 && c.fract() == 0.0))
    {
        return None;
    }
    let mut cumulative = Vec::with_capacity(counts.len());
    let mut total = 0.0;
    for &c in counts {
        total += c;
        cumulative.push(total);
    }
    if total > 9_007_199_254_740_992.0 {
        return None;
    }
    // The value of zero-based rank `r`: the first whose running count passes
    // `r`, which has a positive count.
    let ranked = |r: usize| sorted[cumulative.partition_point(|&c| c <= r as f64)];
    probabilities
        .iter()
        .map(|&p| {
            let (lo, hi, h) = type7_position(total as usize, p)?;
            Some(interpolate(ranked(lo), ranked(hi), h))
        })
        .collect()
}

/// R's type 1, the inverse of the empirical distribution function: the
/// smallest order statistic whose rank is at least $n p$. `None` for a
/// sample that is not sorted.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the value is a non-negative position below the length"
)]
pub fn type1(sorted: &[f64], p: f64) -> Option<f64> {
    let n = sorted.len();
    if n == 0 || !(0.0..=1.0).contains(&p) || !sorted_without_nan(sorted) {
        return None;
    }
    // R adds four machine epsilons before taking the floor, so that n p
    // computed a rounding below an integer still counts as that integer.
    let np = n as f64 * p;
    let j = (np + 4.0 * f64::EPSILON).floor();
    let rank = if np > j { j as usize + 1 } else { j as usize };
    Some(sorted[rank.clamp(1, n) - 1])
}

/// The inverse of the weighted empirical distribution function: the smallest
/// value, among those with positive weight, whose cumulative weight reaches
/// $p$ times the total. `sorted` is ascending and `weights[i]` belongs to
/// `sorted[i]`; `None` when it is not sorted. With equal weights the result
/// is [`type1`].
#[must_use]
pub fn weighted_type1(sorted: &[f64], weights: &[f64], p: f64) -> Option<f64> {
    if sorted.is_empty()
        || sorted.len() != weights.len()
        || !(0.0..=1.0).contains(&p)
        || !sorted_without_nan(sorted)
        || weights.iter().any(|w| !w.is_finite() || *w < 0.0)
    {
        return None;
    }
    let total = crate::sum::lanes::sum(weights);
    if !total.is_finite() || total <= 0.0 {
        return None;
    }
    let target = p * total;
    let mut cumulative = 0.0;
    let mut last = None;
    for (x, w) in sorted.iter().zip(weights) {
        if *w > 0.0 {
            cumulative += w;
            last = Some(*x);
            if cumulative >= target {
                return last;
            }
        }
    }
    last
}

/// How the inverse of a weighted empirical distribution function finds the
/// first sorted value whose cumulative weight reaches the target $p$ times
/// the total. See the [module documentation](self).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum QuantileSearch {
    /// The first cumulative weight that is at least the target as
    /// floating-point numbers.
    Exact,
    /// A cumulative weight short of the target by at most $10^{-12}$ times the
    /// target, or by $10^{-12}$ for a target below 1, counts as reaching it. The
    /// tolerance is not derived and is kept for agreement with an existing
    /// rule.
    Tolerant,
}

impl QuantileSearch {
    /// The position in ascending `cumulative` weights, summing to `total`,
    /// of the first that reaches $p$ times `total` under this search, by a binary
    /// search, and the last position when none does. `None` when
    /// `cumulative` is empty.
    #[must_use]
    pub fn position(self, cumulative: &[f64], total: f64, p: f64) -> Option<usize> {
        let last = cumulative.len().checked_sub(1)?;
        let target = p * total;
        let cutoff = match self {
            Self::Exact => target,
            Self::Tolerant => target - (1e-12f64).max(target.abs() * 1e-12),
        };
        Some(cumulative.partition_point(|&c| c < cutoff).min(last))
    }
}

/// The rule [`weighted_quantiles`] applies. See the
/// [module documentation](self).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum WeightedRule {
    /// The smallest used value at which the weighted empirical distribution
    /// function reaches $p$, under the given search. With equal weights and
    /// [`QuantileSearch::Exact`], [`type1`] up to the rounding of the
    /// running sum.
    InverseCdf(QuantileSearch),
    /// Linear interpolation between order statistics at $p (n - 1)$, with
    /// the weights rescaled to sum to $n$ and each value stretched over its
    /// rescaled weight. With equal weights, [`type7`].
    Interpolated,
}

/// Several weighted quantiles of one column, in one call.
///
/// `values[i]` is `None` for a missing value. `weights` `None` gives every
/// row weight 1, and under [`WeightedRule::Interpolated`] takes the
/// unweighted formula. A row is used when its value is present and its
/// weight is present and positive; a missing or NaN weight drops the row.
/// The used rows are sorted by value, NaN after every number, so a present
/// NaN value takes part as the largest. Returns one entry per probability,
/// every entry `None` when no row is used. See the
/// [module documentation](self) for the rules.
///
/// # Errors
///
/// [`InputError::Length`] when `weights` differs in length from `values`,
/// [`InputError::Domain`] for a probability outside $[0, 1]$ or NaN, and
/// [`InputError::NotFinite`] for a used row with an infinite weight.
///
/// [`InputError::Length`]: epistat_core::InputError::Length
/// [`InputError::Domain`]: epistat_core::InputError::Domain
/// [`InputError::NotFinite`]: epistat_core::InputError::NotFinite
pub fn weighted_quantiles(
    values: &[Option<f64>],
    weights: Option<&[Option<f64>]>,
    probabilities: &[f64],
    rule: WeightedRule,
) -> Result<Vec<Option<f64>>, crate::Error> {
    if let Some(weights) = weights {
        epistat_core::check::same_length("weights", values.len(), weights.len())?;
    }
    for &p in probabilities {
        epistat_core::check::probability("probability", p)?;
    }
    let mut rows = Vec::with_capacity(values.len());
    for (i, value) in values.iter().enumerate() {
        let Some(value) = *value else { continue };
        let weight = match weights {
            None => 1.0,
            Some(weights) => match weights[i] {
                Some(w) if w > 0.0 => w,
                _ => continue,
            },
        };
        if weight.is_infinite() {
            return Err(epistat_core::InputError::NotFinite {
                what: "weight",
                row: i,
                column: None,
            }
            .into());
        }
        rows.push((value, weight));
    }
    if rows.is_empty() {
        return Ok(vec![None; probabilities.len()]);
    }
    let by_value = |a: &(f64, f64), b: &(f64, f64)| nan_last(a.0, b.0);
    Ok(match rule {
        WeightedRule::InverseCdf(search) => {
            rows.par_sort_by(by_value);
            let values: Vec<f64> = rows.iter().map(|&(v, _)| v).collect();
            let cumulative: Vec<f64> = rows
                .iter()
                .scan(0.0f64, |running, &(_, w)| {
                    *running += w;
                    Some(*running)
                })
                .collect();
            let total = cumulative[cumulative.len() - 1];
            if total <= 0.0 {
                return Ok(vec![None; probabilities.len()]);
            }
            probabilities
                .iter()
                .map(|&p| search.position(&cumulative, total, p).map(|at| values[at]))
                .collect()
        }
        WeightedRule::Interpolated => {
            let weighted = weights.is_some();
            if weighted {
                rows.par_sort_by(|a, b| by_value(a, b).then_with(|| a.1.total_cmp(&b.1)));
            } else {
                rows.par_sort_by(by_value);
            }
            let values: Vec<f64> = rows.iter().map(|&(v, _)| v).collect();
            let ends = weighted.then(|| stretch_ends(&rows));
            probabilities
                .iter()
                .map(|&p| Some(interpolated(&values, ends.as_deref(), p)))
                .collect()
        }
    })
}

/// Ascending order with NaN after every number and equal to NaN, and -0.0
/// equal to 0.0: the order polars sorts a float column in.
fn nan_last(a: f64, b: f64) -> std::cmp::Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => std::cmp::Ordering::Equal,
        (true, false) => std::cmp::Ordering::Greater,
        (false, true) => std::cmp::Ordering::Less,
        (false, false) => a.partial_cmp(&b).unwrap_or(std::cmp::Ordering::Equal),
    }
}

/// The end of each value's stretch on the position axis, for
/// [`WeightedRule::Interpolated`]: the running sum of the weights rescaled to
/// sum to the number of rows.
fn stretch_ends(rows: &[(f64, f64)]) -> Vec<f64> {
    let n = rows.len() as f64;
    let total = crate::sum::compensated(rows.iter().map(|&(_, w)| w));
    rows.iter()
        .scan(0.0f64, |running, &(_, w)| {
            *running += w * n / total;
            Some(*running)
        })
        .collect()
}

/// Quantile $p$ of sorted, non-empty `values` under
/// [`WeightedRule::Interpolated`], with `ends` from [`stretch_ends`] or
/// `None` for the unweighted rule.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the position is non-negative and below the length"
)]
fn interpolated(values: &[f64], ends: Option<&[f64]>, p: f64) -> f64 {
    let n = values.len();
    if n == 1 {
        return values[0];
    }
    let position = p * (n - 1) as f64;
    let lower = position as usize;
    let upper = (lower + 1).min(n - 1);
    let fraction = position - lower as f64;
    let at = |index: usize| -> f64 {
        ends.map_or(values[index], |ends| {
            let target = index as f64;
            let k = ends.partition_point(|&end| target >= end - 1e-9);
            values[k.min(n - 1)]
        })
    };
    at(lower) * (1.0 - fraction) + at(upper) * fraction
}

fn has_nan(sample: &[f64]) -> bool {
    sample.iter().any(|v| v.is_nan())
}

/// Whether `sample` holds no NaN and no value below the one before it, in
/// one pass.
pub(crate) fn sorted_without_nan(sample: &[f64]) -> bool {
    sample.first().is_none_or(|v| !v.is_nan()) && sample.windows(2).all(|pair| pair[0] <= pair[1])
}

/// Zero-based indices of the two order statistics and the weight of the
/// upper one, computed as R does from the one-based index $1 + (n - 1) p$.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the value is a non-negative position below the length"
)]
pub(crate) fn type7_position(n: usize, p: f64) -> Option<(usize, usize, f64)> {
    if n == 0 || !(0.0..=1.0).contains(&p) {
        return None;
    }
    let index = 1.0 + (n - 1) as f64 * p;
    let lo = index.floor();
    let hi = index.ceil();
    Some((lo as usize - 1, hi as usize - 1, index - lo))
}

/// $(1 - h) a + h b$, or $a$ when the two are equal, as R computes it.
#[expect(
    clippy::float_cmp,
    reason = "equal order statistics are returned unchanged, as R does"
)]
fn interpolate(a: f64, b: f64, h: f64) -> f64 {
    if h == 0.0 || a == b {
        a
    } else {
        (1.0 - h) * a + h * b
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counted_type7_is_type7_of_the_repeated_sample() {
        let values = [-1.5, 0.0, 0.25, 2.0, 7.0];
        let probabilities: Vec<f64> = (0..=20).map(|i| f64::from(i) / 20.0).collect();
        let ones = type7_counts(&values, &[1.0; 5], &probabilities).unwrap();
        let counts = [2_u32, 0, 3, 1, 4];
        let counted = type7_counts(&values, &counts.map(f64::from), &probabilities).unwrap();
        let mut repeated = Vec::new();
        for (v, c) in values.iter().zip(counts) {
            repeated.extend(std::iter::repeat_n(*v, c as usize));
        }
        for (k, &p) in probabilities.iter().enumerate() {
            assert_eq!(ones[k].to_bits(), type7(&values, p).unwrap().to_bits());
            assert_eq!(counted[k].to_bits(), type7(&repeated, p).unwrap().to_bits());
        }
        assert_eq!(type7_counts(&values, &[0.0; 5], &[0.5]), None);
        assert_eq!(
            type7_counts(&values, &[1.0, 1.0, 0.5, 1.0, 1.0], &[0.5]),
            None
        );
        assert_eq!(type7_counts(&values, &[1.0; 4], &[0.5]), None);
        assert_eq!(type7_counts(&[2.0, 1.0], &[1.0; 2], &[0.5]), None);
        assert_eq!(type7_counts(&values, &[1.0; 5], &[1.5]), None);
    }

    #[test]
    fn empty_samples_and_bad_probabilities_give_none() {
        assert_eq!(type7(&[], 0.5), None);
        assert_eq!(type1(&[], 0.5), None);
        assert_eq!(type7(&[1.0], 1.5), None);
        assert_eq!(type7(&[1.0], f64::NAN), None);
        assert_eq!(type7_ratio(&[1.0], 1, 0), None);
        assert_eq!(type7_ratio(&[1.0], 3, 2), None);
    }

    #[test]
    fn a_nan_in_the_sample_gives_none() {
        let sample = [1.0, 2.0, f64::NAN];
        assert_eq!(type7(&sample, 0.5), None);
        assert_eq!(type1(&sample, 0.5), None);
        assert_eq!(type7_ratio(&sample, 1, 2), None);
        assert_eq!(type7_unsorted(&mut [f64::NAN, 1.0, 2.0], 0.5), None);
        assert_eq!(type7(&[f64::NAN], 0.5), None);
    }

    #[test]
    fn an_unsorted_sample_gives_none() {
        let unsorted = [5.0, 1.0, 2.0, 9.0, 3.0];
        assert_eq!(type7(&unsorted, 0.25), None);
        assert_eq!(type1(&unsorted, 0.25), None);
        assert_eq!(type7_ratio(&unsorted, 1, 4), None);
        assert_eq!(weighted_type1(&unsorted, &[1.0; 5], 0.25), None);
        assert_eq!(crate::compat::rounded_rank(&unsorted, 0.25), None);
        let mut copy = unsorted;
        assert_eq!(type7_unsorted(&mut copy, 0.25), Some(2.0));
        // Ties and signed zeros are in order.
        assert_eq!(type7(&[-0.0, 0.0, 0.0, 1.0], 0.5), Some(0.0));
        assert_eq!(type1(&[0.0, -0.0], 1.0), Some(-0.0));
    }

    #[test]
    fn the_unsorted_and_ratio_forms_agree_with_the_sorted_one() {
        let sorted = [-3.0, 0.25, 1.0, 1.0, 2.5, 8.0, 13.0];
        for (numerator, denominator) in [(0, 4), (1, 4), (1, 3), (1, 2), (5, 7), (4, 4)] {
            let p = numerator as f64 / denominator as f64;
            let mut shuffled = [8.0, 1.0, -3.0, 13.0, 2.5, 1.0, 0.25];
            let expected = type7(&sorted, p).unwrap();
            assert_eq!(
                type7_unsorted(&mut shuffled, p).unwrap().to_bits(),
                expected.to_bits()
            );
            let ratio = type7_ratio(&sorted, numerator, denominator).unwrap();
            assert!((ratio - expected).abs() <= 1e-15 * expected.abs().max(1.0));
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the weights are small non-negative integers"
    )]
    fn repeated(values: &[f64], weights: &[f64]) -> Vec<f64> {
        values
            .iter()
            .zip(weights)
            .flat_map(|(x, w)| std::iter::repeat_n(*x, *w as usize))
            .collect()
    }

    const PROBABILITIES: [f64; 13] = [
        0.0, 0.01, 0.1, 0.25, 0.3, 0.5, 0.6, 0.7, 0.75, 0.9, 0.99, 0.999, 1.0,
    ];

    #[test]
    fn equal_weights_give_type1_to_the_bit() {
        let sorted = [-3.0, 0.25, 1.0, 1.0, 2.5, 8.0, 13.0, 21.0, 34.0, 55.0];
        for w in [1.0, 2.0, 0.5, 4.0] {
            let weights = vec![w; sorted.len()];
            for n in 1..=sorted.len() {
                for p in PROBABILITIES {
                    assert_eq!(
                        weighted_type1(&sorted[..n], &weights[..n], p).map(f64::to_bits),
                        type1(&sorted[..n], p).map(f64::to_bits),
                        "n {n} p {p} w {w}"
                    );
                }
            }
        }
    }

    #[test]
    fn integer_weights_equal_the_repeated_sample_to_the_bit() {
        let values = [-2.0, 0.5, 1.0, 3.0, 3.5, 9.0];
        let weights = [3.0, 1.0, 0.0, 5.0, 2.0, 1.0];
        let expanded = repeated(&values, &weights);
        for p in PROBABILITIES
            .into_iter()
            .chain([0.05, 0.2, 0.45, 0.55, 0.8])
        {
            assert_eq!(
                weighted_type1(&values, &weights, p).map(f64::to_bits),
                type1(&expanded, p).map(f64::to_bits),
                "p {p}"
            );
        }
    }

    #[test]
    fn scaling_the_weights_changes_nothing() {
        let values = [1.0, 2.0, 4.0, 8.0, 16.0];
        let weights = [0.5, 1.5, 1.0, 2.0, 0.25];
        for scale in [2.0, 8.0, 0.125, 1024.0] {
            let scaled: Vec<f64> = weights.iter().map(|w| w * scale).collect();
            for p in PROBABILITIES {
                assert_eq!(
                    weighted_type1(&values, &scaled, p).map(f64::to_bits),
                    weighted_type1(&values, &weights, p).map(f64::to_bits),
                    "p {p} scale {scale}"
                );
            }
        }
    }

    #[test]
    fn zero_weights_are_never_returned() {
        let values = [1.0, 2.0, 3.0, 4.0];
        let weights = [0.0, 1.0, 1.0, 0.0];
        assert_eq!(weighted_type1(&values, &weights, 0.0), Some(2.0));
        assert_eq!(weighted_type1(&values, &weights, 1.0), Some(3.0));
        assert_eq!(weighted_type1(&values, &weights, 0.5), Some(2.0));
    }

    #[test]
    fn weighted_type1_is_none_where_it_is_undefined() {
        let values = [1.0, 2.0];
        assert_eq!(weighted_type1(&[], &[], 0.5), None);
        assert_eq!(weighted_type1(&values, &[1.0], 0.5), None);
        assert_eq!(weighted_type1(&values, &[1.0, 1.0], 1.5), None);
        assert_eq!(weighted_type1(&values, &[1.0, 1.0], -0.1), None);
        assert_eq!(weighted_type1(&values, &[1.0, 1.0], f64::NAN), None);
        assert_eq!(weighted_type1(&[1.0, f64::NAN], &[1.0, 1.0], 0.5), None);
        assert_eq!(weighted_type1(&values, &[1.0, f64::NAN], 0.5), None);
        assert_eq!(weighted_type1(&values, &[1.0, -1.0], 0.5), None);
        assert_eq!(weighted_type1(&values, &[1.0, f64::INFINITY], 0.5), None);
        assert_eq!(weighted_type1(&values, &[0.0, 0.0], 0.5), None);
        assert_eq!(weighted_type1(&values, &[f64::MAX, f64::MAX], 0.5), None);
    }
}

#[cfg(test)]
mod weighted_tests {
    use super::{QuantileSearch, WeightedRule, type7, weighted_quantiles};

    const PROBABILITIES: [f64; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];
    const INVERSE: WeightedRule = WeightedRule::InverseCdf(QuantileSearch::Tolerant);

    fn some(values: &[f64]) -> Vec<Option<f64>> {
        values.iter().copied().map(Some).collect()
    }

    fn quantiles(values: &[f64], weights: Option<&[f64]>, rule: WeightedRule) -> Vec<f64> {
        let weights = weights.map(some);
        weighted_quantiles(&some(values), weights.as_deref(), &PROBABILITIES, rule)
            .unwrap()
            .into_iter()
            .map(Option::unwrap)
            .collect()
    }

    /// Equal weights give R's `quantile(x, type = 1)`: 1 1 2 3 4 for 1..4.
    #[test]
    fn inverse_cdf_with_equal_weights_is_type_one() {
        let x = [4.0, 1.0, 3.0, 2.0];
        for search in [QuantileSearch::Exact, QuantileSearch::Tolerant] {
            let rule = WeightedRule::InverseCdf(search);
            let got = quantiles(&x, None, rule);
            assert_eq!(got, vec![1.0, 1.0, 2.0, 3.0, 4.0]);
            assert_eq!(quantiles(&x, Some(&[1.0; 4]), rule), got);
        }
    }

    /// The first running weight falls short of half the total by far less
    /// than $10^{-12}$: the tolerant search counts that as the median, the exact
    /// one does not.
    #[test]
    fn only_the_tolerant_search_forgives_a_near_miss() {
        let weights = [0.5 - 1e-15, 0.5 + 1e-15];
        assert!(weights[0] < f64::midpoint(weights[0], weights[1]));
        assert_eq!(quantiles(&[1.0, 2.0], Some(&weights), INVERSE)[2], 1.0);
        let exact = WeightedRule::InverseCdf(QuantileSearch::Exact);
        assert_eq!(quantiles(&[1.0, 2.0], Some(&weights), exact)[2], 2.0);
    }

    #[test]
    fn the_search_finds_the_first_cumulative_weight_reaching_the_target() {
        let cumulative = [1.0, 2.0, 3.0, 4.0];
        for search in [QuantileSearch::Exact, QuantileSearch::Tolerant] {
            assert_eq!(search.position(&cumulative, 4.0, 0.5), Some(1));
            assert_eq!(search.position(&cumulative, 4.0, 0.0), Some(0));
            assert_eq!(search.position(&cumulative, 4.0, 1.0), Some(3));
            // A target past the total gives the last position.
            assert_eq!(search.position(&cumulative, 5.0, 1.0), Some(3));
            assert_eq!(search.position(&[], 1.0, 0.5), None);
        }
        let short = [0.5 - 1e-15, 1.0];
        assert_eq!(QuantileSearch::Tolerant.position(&short, 1.0, 0.5), Some(0));
        assert_eq!(QuantileSearch::Exact.position(&short, 1.0, 0.5), Some(1));
    }

    #[test]
    fn inverse_cdf_weight_moves_the_quantile() {
        let got = quantiles(&[1.0, 2.0], Some(&[3.0, 1.0]), INVERSE);
        assert_eq!(got[2], 1.0);
    }

    /// R's `quantile(1:4, type = 7)`: 1.00 1.75 2.50 3.25 4.00.
    #[test]
    fn interpolated_without_weights_is_type_seven() {
        let got = quantiles(&[1.0, 2.0, 3.0, 4.0], None, WeightedRule::Interpolated);
        assert_eq!(got, vec![1.0, 1.75, 2.5, 3.25, 4.0]);
        let x = [3.0, 1.0, 4.0, 1.5, 9.0, 2.5, 2.5];
        let mut sorted = x.to_vec();
        sorted.sort_by(f64::total_cmp);
        for (p, q) in PROBABILITIES
            .iter()
            .zip(quantiles(&x, None, WeightedRule::Interpolated))
        {
            let r = type7(&sorted, *p).unwrap();
            assert!((q - r).abs() <= 1e-15 * r.abs(), "p {p}: {q} and {r}");
        }
    }

    /// Equal weights give every value a stretch of one, the unweighted rule.
    #[test]
    fn interpolated_with_equal_weights_is_unweighted() {
        let x = [3.0, 1.0, 4.0, 1.5, 9.0, 2.5];
        let plain = quantiles(&x, None, WeightedRule::Interpolated);
        let equal = quantiles(&x, Some(&[0.25; 6]), WeightedRule::Interpolated);
        assert_eq!(plain, equal);
    }

    /// Weights 1, 1, 1, 3 rescale to stretches ending at 2/3, 4/3, 2 and 4, so
    /// positions 1 and 2 fall on 2 and 4: the median at 1.5 is 3.0, and the
    /// upper quartile at 2.25 lies wholly in the last value.
    #[test]
    fn interpolated_weights_stretch_the_values() {
        let got = quantiles(
            &[1.0, 2.0, 3.0, 4.0],
            Some(&[1.0, 1.0, 1.0, 3.0]),
            WeightedRule::Interpolated,
        );
        assert_eq!(got, vec![1.0, 1.75, 3.0, 4.0, 4.0]);
    }

    #[test]
    fn one_row_is_every_quantile() {
        for rule in [INVERSE, WeightedRule::Interpolated] {
            assert_eq!(quantiles(&[7.5], Some(&[0.3]), rule), vec![7.5; 5]);
        }
    }

    #[test]
    fn missing_values_and_non_positive_weights_drop_the_row() {
        let values = [Some(1.0), None, Some(3.0), Some(4.0), Some(5.0), Some(6.0)];
        let weights = [
            Some(1.0),
            Some(1.0),
            Some(0.0),
            Some(-1.0),
            None,
            Some(f64::NAN),
        ];
        for rule in [INVERSE, WeightedRule::Interpolated] {
            let got = weighted_quantiles(&values, Some(&weights), &[0.5], rule).unwrap();
            assert_eq!(got, vec![Some(1.0)]);
        }
    }

    #[test]
    fn a_present_nan_sorts_after_every_number() {
        let got =
            weighted_quantiles(&some(&[f64::NAN, 1.0, 2.0]), None, &[0.0, 1.0], INVERSE).unwrap();
        assert_eq!(got[0], Some(1.0));
        assert!(got[1].unwrap().is_nan());
    }

    #[test]
    fn no_usable_row_gives_none_for_each_probability() {
        for rule in [INVERSE, WeightedRule::Interpolated] {
            let got = weighted_quantiles(&[None, None], None, &[0.25, 0.5], rule).unwrap();
            assert_eq!(got, vec![None, None]);
            let none: Vec<Option<f64>> = weighted_quantiles(&[], None, &[0.5], rule).unwrap();
            assert_eq!(none, vec![None]);
        }
    }

    #[test]
    fn bad_input_is_refused() {
        let values = some(&[1.0, 2.0]);
        assert!(weighted_quantiles(&values, None, &[1.5], INVERSE).is_err());
        assert!(weighted_quantiles(&values, None, &[f64::NAN], INVERSE).is_err());
        assert!(weighted_quantiles(&values, Some(&some(&[1.0])), &[0.5], INVERSE).is_err());
        let infinite = some(&[1.0, f64::INFINITY]);
        assert!(weighted_quantiles(&values, Some(&infinite), &[0.5], INVERSE).is_err());
    }
}
