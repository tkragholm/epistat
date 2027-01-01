//! The balance statistics of [`crate::balance`] on slices and summaries,
//! for callers that hold the values of each group already. A table goes
//! through [`BalanceTable`](crate::balance::BalanceTable) and
//! [`KolmogorovSmirnov`](crate::balance::KolmogorovSmirnov).
//!
//! Each function returns [`Error::Undefined`] when the statistic is
//! undefined, as for an empty group or a pooled variance that is not
//! positive, and [`Error::Input`] for weights that are negative or not
//! finite and groups whose lengths differ. A caller that fills a table of
//! several statistics keeps an undefined one as a null by matching
//! [`Concept::Undefined`](epistat_core::Concept::Undefined).
//!
//! # Formulas
//!
//! [`smd`] is the standardised mean difference of a continuous variable \[2\], and
//! [`smd_proportion`] the same for a binary variable from its proportions \[1\]:
//!
//! $$
//! d = \frac{\bar x_a - \bar x_b}{\sqrt{(s_a^2 + s_b^2) / 2}}, \qquad
//! d = \frac{p_a - p_b}{\sqrt{\bigl(p_a (1 - p_a) + p_b (1 - p_b)\bigr) / 2}},
//! $$
//!
//! with $\bar x$ the means, $s^2$ the variances and $p$ the proportions of
//! groups $a$ and $b$. The denominator is not weighted by group size.
//! [`variance_ratio`] is $s_a^2 / s_b^2$.
//!
//! [`ecdf_distance`] compares the empirical distribution functions $F_a$ and
//! $F_b$ at every distinct value $v_1, \dots, v_K$ in the pooled sample, and returns
//!
//! $$
//! \text{mean} = \frac{1}{K} \sum_k \bigl\lvert F_a(v_k) - F_b(v_k) \bigr\rvert, \qquad
//! \text{max} = \max_k \bigl\lvert F_a(v_k) - F_b(v_k) \bigr\rvert.
//! $$
//!
//! The maximum is the Kolmogorov-Smirnov statistic. [`ecdf_distance_weighted`]
//! is the same on weighted points, and [`ecdf_gaps_sorted`] gives the gaps
//! themselves. [`eqq_distance`] does the same
//! for the empirical quantile functions \[3\]. For groups of equal size it
//! compares the order statistics pair by pair. Otherwise it reads both groups at
//! $N = \max(n_a, n_b)$ probabilities $k / (N - 1)$, $k = 0, \dots, N - 1$, with the
//! type 7 quantile. Both functions ignore non-finite values and return `None` if a
//! group has none left.
//!
//! [`cramers_v`] is $\sqrt{\chi^2 / n}$ for the two-way table of group by
//! category, with the expected count of a cell the product of its row and
//! group totals over $n$. With two groups the usual divisor
//! $\min(\text{rows} - 1, \text{columns} - 1)$ is 1. Categories absent from both groups are
//! skipped, and so is a group with an expected count of exactly zero, which
//! only happens when that group is empty.
//! [`cramers_v_weighted`] is the same on weights, which are scale free.
//!
//! [`eqq_distance_weighted`] is the weighted quantile distance of MatchIt's
//! `summary()`: the larger group is read at the smaller group's cumulative
//! weights as a step function, where [`eqq_distance`] interpolates.
//!
//! # Kolmogorov-Smirnov test
//!
//! [`ks_test`] is R's two-sample `ks.test`: the largest gap between the two
//! empirical distribution functions, with the exact p-value given ties below
//! $m n = 10000$ and Kolmogorov's limit above. The method is in the
//! documentation of the `ks` submodule's functions.
//!
//! # References
//!
//! 1. Austin PC. Balance diagnostics for comparing the distribution of baseline
//!    covariates between treatment groups in propensity-score matched samples.
//!    Statistics in Medicine 2009;28:3083-3107.
//! 2. Cohen J. Statistical Power Analysis for the Behavioral Sciences. 2nd ed.
//!    Hillsdale: Lawrence Erlbaum Associates; 1988.
//! 3. Ho DE, Imai K, King G, Stuart EA. MatchIt: nonparametric preprocessing for
//!    parametric causal inference. Journal of Statistical Software
//!    2011;42(8):1-28.

mod ks;

use epistat_core::{InputError, check};
use epistat_stats::quantile;
use epistat_stats::sum::lanes;

use crate::error::{Error, undefined};

pub use ks::{kolmogorov_upper, ks_statistic, ks_statistic_sorted, ks_test};

/// The mean and variance of a covariate in one group, the two numbers
/// [`smd`] takes from each.
///
/// The variance, not the standard deviation, is the field, and
/// [`Moments::from_sd`] builds one from the standard deviation that tables
/// and `cobalt` report, so the two cannot be confused.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moments {
    /// The mean.
    pub mean: f64,
    /// The variance.
    pub variance: f64,
}

impl Moments {
    /// The moments of a group with mean `mean` and standard deviation `sd`.
    #[must_use]
    pub fn from_sd(mean: f64, sd: f64) -> Self {
        Self {
            mean,
            variance: sd * sd,
        }
    }
}

/// Standardised mean difference of a continuous variable between groups `a`
/// and `b`, the difference in means over the square root of the mean of the
/// two variances (Cohen 1988).
///
/// ```
/// use epistat_epi::engine::balance::{Moments, smd};
///
/// let treated = Moments::from_sd(52.0, 10.0);
/// let control = Moments { mean: 50.0, variance: 100.0 };
/// assert_eq!(smd(treated, control)?, 0.2);
/// # Ok::<(), epistat_epi::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::Input`] for a mean or variance that is not finite, and
/// [`Error::Undefined`] when the mean of the variances is not positive.
pub fn smd(a: Moments, b: Moments) -> Result<f64, Error> {
    check::finite("moments", &[a.mean, a.variance, b.mean, b.variance])?;
    let pooled = f64::midpoint(a.variance, b.variance);
    if pooled > 0.0 {
        Ok((a.mean - b.mean) / pooled.sqrt())
    } else {
        Err(undefined(
            "the standardised mean difference",
            "the mean of the two variances is not positive",
        ))
    }
}

/// Standardised mean difference of a binary variable from its two
/// proportions (Austin 2009).
///
/// # Errors
///
/// [`Error::Input`] for a proportion outside `[0, 1]`, and
/// [`Error::Undefined`] when both proportions are 0 or 1.
pub fn smd_proportion(p_a: f64, p_b: f64) -> Result<f64, Error> {
    check::probability("p_a", p_a)?;
    check::probability("p_b", p_b)?;
    let pooled = f64::midpoint(p_a * (1.0 - p_a), p_b * (1.0 - p_b));
    if pooled > 0.0 {
        Ok((p_a - p_b) / pooled.sqrt())
    } else {
        Err(undefined(
            "the standardised mean difference",
            "both proportions are 0 or 1",
        ))
    }
}

/// $s_a^2 / s_b^2$, the variance of group $a$ over that of group $b$.
///
/// # Errors
///
/// [`Error::Input`] for a variance that is negative or not finite, and
/// [`Error::Undefined`] when `variance_b` is 0.
pub fn variance_ratio(variance_a: f64, variance_b: f64) -> Result<f64, Error> {
    check::weights("variances", &[variance_a, variance_b])?;
    if variance_b > 0.0 {
        Ok(variance_a / variance_b)
    } else {
        Err(undefined("the variance ratio", "the second variance is 0"))
    }
}

/// The mean and the maximum absolute difference between the two empirical
/// distribution functions, taken over the pooled distinct values. The
/// maximum is the Kolmogorov-Smirnov statistic.
///
/// Non-finite values are ignored.
///
/// # Errors
///
/// [`Error::Undefined`] when a group has no finite value.
pub fn ecdf_distance(a: &[f64], b: &[f64]) -> Result<(f64, f64), Error> {
    let a = sorted_finite(a).ok_or_else(empty_group)?;
    let b = sorted_finite(b).ok_or_else(empty_group)?;
    let (mut sum, mut max, mut points) = (0.0_f64, 0.0_f64, 0usize);
    for gap in ecdf_gaps_sorted(&a, &b) {
        sum += gap;
        max = max.max(gap);
        points += 1;
    }
    Ok((sum / points as f64, max))
}

/// The absolute difference between the two empirical distribution functions
/// at each distinct value of the pooled sample, in ascending order of value.
///
/// Both samples are given in ascending order, without NaN, and neither is
/// empty. Negative and positive zero are one value.
pub fn ecdf_gaps_sorted<'a>(a: &'a [f64], b: &'a [f64]) -> impl Iterator<Item = f64> + 'a {
    let (na, nb) = (a.len() as f64, b.len() as f64);
    let (mut i, mut j) = (0, 0);
    std::iter::from_fn(move || {
        let point = match (a.get(i), b.get(j)) {
            (Some(&x), Some(&y)) => x.min(y),
            (Some(&x), None) => x,
            (None, Some(&y)) => y,
            (None, None) => return None,
        };
        while i < a.len() && a[i] <= point {
            i += 1;
        }
        while j < b.len() && b[j] <= point {
            j += 1;
        }
        Some((i as f64 / na - j as f64 / nb).abs())
    })
}

/// The mean and the maximum absolute difference between two weighted
/// empirical distribution functions.
///
/// Each point is a value, whether it belongs to the first group, and a
/// non-negative weight. The two distribution functions are evaluated at every
/// distinct value among all points, units of weight zero included, and each
/// group's weights are scaled to sum to one. A point of weight zero adds an
/// evaluation point and no mass. Negative and positive zero are one value.
/// This is the definition in the documentation of MatchIt's `summary.matchit()`.
///
/// # Errors
///
/// As [`ecdf_distance_weighted_ordered`], and [`Error::Input`] for more
/// than `u32::MAX` points.
pub fn ecdf_distance_weighted(points: &[(f64, bool, f64)]) -> Result<(f64, f64), Error> {
    let n = check::fits_u32("points", points.len())?;
    let mut order: Vec<u32> = (0..n).collect();
    order.sort_by(|&left, &right| points[left as usize].0.total_cmp(&points[right as usize].0));
    ecdf_distance_weighted_ordered(points, &order)
}

/// [`ecdf_distance_weighted`] with the points' order given: `order` lists the
/// indices of `points` in ascending order of value under `f64::total_cmp`,
/// units that tie in their original order. The same order serves any weights
/// on the same values.
///
/// # Errors
///
/// [`Error::Input`] for a weight that is negative or not finite, and
/// [`Error::Undefined`] when a group has no positive weight.
pub fn ecdf_distance_weighted_ordered(
    points: &[(f64, bool, f64)],
    order: &[u32],
) -> Result<(f64, f64), Error> {
    if let Some(row) = points.iter().position(|p| !p.2.is_finite() || p.2 < 0.0) {
        return Err(weight_error(points[row].2, row));
    }
    let total = |first: bool| {
        points
            .iter()
            .filter(|(_, in_first, _)| *in_first == first)
            .map(|(_, _, weight)| *weight)
            .sum::<f64>()
    };
    let (total_first, total_second) = (total(true), total(false));
    if !(total_first > 0.0 && total_second > 0.0) {
        return Err(empty_group());
    }

    let (mut cumulative_first, mut cumulative_second) = (0.0_f64, 0.0_f64);
    let (mut sum, mut max, mut distinct) = (0.0_f64, 0.0_f64, 0usize);
    let mut idx = 0;
    while idx < order.len() {
        let value = points[order[idx] as usize].0;
        while idx < order.len()
            && points[order[idx] as usize].0.partial_cmp(&value) == Some(std::cmp::Ordering::Equal)
        {
            let (_, in_first, weight) = points[order[idx] as usize];
            if in_first {
                cumulative_first += weight;
            } else {
                cumulative_second += weight;
            }
            idx += 1;
        }
        let gap = (cumulative_first / total_first - cumulative_second / total_second).abs();
        sum += gap;
        max = max.max(gap);
        distinct += 1;
    }
    Ok((sum / distinct as f64, max))
}

/// The mean and the maximum absolute difference between the two empirical
/// quantile functions (Ho, Imai, King and Stuart 2011).
///
/// Groups of equal size compare their order statistics. Otherwise both are
/// read at $\max(n_a, n_b)$ evenly spaced probabilities from 0 to 1 by R's
/// type 7 quantile. Non-finite values are ignored.
///
/// # Errors
///
/// [`Error::Undefined`] when a group has no finite value.
pub fn eqq_distance(a: &[f64], b: &[f64]) -> Result<(f64, f64), Error> {
    let a = sorted_finite(a).ok_or_else(empty_group)?;
    let b = sorted_finite(b).ok_or_else(empty_group)?;
    let gaps: Vec<f64> = if a.len() == b.len() {
        a.iter().zip(&b).map(|(x, y)| (x - y).abs()).collect()
    } else {
        let points = a.len().max(b.len());
        (0..points)
            .map(|k| {
                let qa = quantile::type7_ratio(&a, k, points - 1).unwrap_or(a[0]);
                let qb = quantile::type7_ratio(&b, k, points - 1).unwrap_or(b[0]);
                (qa - qb).abs()
            })
            .collect()
    };
    let max = gaps.iter().fold(0.0_f64, |m, &g| m.max(g));
    Ok((lanes::sum(&gaps) / gaps.len() as f64, max))
}

/// The mean and the maximum absolute difference between the two weighted
/// empirical quantile functions, as `summary()` of MatchIt reports them.
///
/// Each group is given as its values and a non-negative weight per value.
/// Units of weight zero and non-finite values carry no mass. The weights of a
/// group are scaled to sum to one.
///
/// Both groups are compared at the cumulative weights of the group with fewer
/// units of positive weight. The other group is read there as a step function:
/// at a cumulative weight `p` it returns the value of the last unit whose
/// cumulative weight is at most `p`, or its smallest value when there is none.
/// If both groups have the same number of units of positive weight their
/// order statistics are compared in pairs. When the two groups together take at
/// most five distinct values, counting those of units without weight, the
/// larger group is read at the cumulative weights of its distinct values
/// instead. A value counts for the cumulative weight at which it is
/// reached, so a `p` equal to the weight of the smaller values returns the next
/// value.
///
/// At $p = 1$ the step function returns the largest value of the larger group
/// with positive weight. MatchIt's few-valued branch returns the largest value
/// of the pooled sample there, which differs when the larger group does not
/// reach it. That is a defect in `MatchIt` 4.8.2, and this function does not
/// reproduce it.
///
/// # Errors
///
/// [`Error::Input`] when the lengths of a group's values and weights differ
/// or a weight is negative or not finite, and [`Error::Undefined`] when a
/// group has no unit of positive weight.
pub fn eqq_distance_weighted(
    a: &[f64],
    weights_a: &[f64],
    b: &[f64],
    weights_b: &[f64],
) -> Result<(f64, f64), Error> {
    let group_a = QuantileGroup::new(a, weights_a)?;
    let group_b = QuantileGroup::new(b, weights_b)?;
    eqq_distance_of_groups(&group_a, &group_b)
}

/// [`eqq_distance_weighted`] for groups already in ascending order of value.
///
/// Each group is given as finite values in ascending order, with negative and
/// positive zero counted as equal and units that tie in their original order,
/// the weight of each unit, and the total weight of the group summed in the
/// original order before sorting. The result is the same as that of
/// [`eqq_distance_weighted`] on the unsorted group, bit for bit. This lets a
/// caller that needs the distance under several weightings sort once.
///
/// # Errors
///
/// [`Error::Input`] when the lengths of a group's values and weights differ
/// or a weight is negative or not finite, and [`Error::Undefined`] when a
/// group has no unit of positive weight.
pub fn eqq_distance_weighted_sorted(
    a: &[f64],
    weights_a: &[f64],
    total_a: f64,
    b: &[f64],
    weights_b: &[f64],
    total_b: f64,
) -> Result<(f64, f64), Error> {
    let group_a = QuantileGroup::from_sorted(a, weights_a, total_a)?;
    let group_b = QuantileGroup::from_sorted(b, weights_b, total_b)?;
    eqq_distance_of_groups(&group_a, &group_b)
}

#[expect(
    clippy::float_cmp,
    reason = "values are compared for being the same sample value"
)]
fn eqq_distance_of_groups(
    group_a: &QuantileGroup,
    group_b: &QuantileGroup,
) -> Result<(f64, f64), Error> {
    if group_a.values.is_empty() || group_b.values.is_empty() {
        return Err(empty_group());
    }
    let mut pooled: Vec<f64> = group_a
        .all_values
        .iter()
        .chain(&group_b.all_values)
        .copied()
        .collect();
    pooled.sort_by(|p, q| p.partial_cmp(q).unwrap_or(std::cmp::Ordering::Equal));
    pooled.dedup_by(|x, y| *x == *y);
    let few_values = pooled.len() <= 5;

    let (small, large) = if group_a.values.len() <= group_b.values.len() {
        (group_a, group_b)
    } else {
        (group_b, group_a)
    };
    let gaps: Vec<f64> = if small.values.len() == large.values.len() {
        small
            .values
            .iter()
            .zip(&large.values)
            .map(|(x, y)| (x - y).abs())
            .collect()
    } else {
        let probabilities = cumulative_probabilities(&small.weights);
        let read = if few_values {
            large.read_at_distinct_values(&pooled, &probabilities)
        } else {
            large.read_as_steps(&probabilities)
        };
        small
            .values
            .iter()
            .zip(&read)
            .map(|(x, y)| (x - y).abs())
            .collect()
    };
    let max = gaps.iter().fold(0.0_f64, |m, &g| m.max(g));
    Ok((lanes::sum(&gaps) / gaps.len() as f64, max))
}

/// Cumulative sums of the weights scaled to end at one.
fn cumulative_probabilities(weights: &[f64]) -> Vec<f64> {
    let mut running = 0.0_f64;
    let sums: Vec<f64> = weights
        .iter()
        .map(|w| {
            running += w;
            running
        })
        .collect();
    let last = running;
    sums.into_iter().map(|s| s / last).collect()
}

/// One group's units of positive weight in ascending order of value, with
/// weights scaled to sum to one over the whole group.
struct QuantileGroup {
    all_values: Vec<f64>,
    values: Vec<f64>,
    weights: Vec<f64>,
}

impl QuantileGroup {
    fn new(values: &[f64], weights: &[f64]) -> Result<Self, Error> {
        check_group(values, weights)?;
        let mut units: Vec<(f64, f64)> = values
            .iter()
            .copied()
            .zip(weights.iter().copied())
            .filter(|(x, _)| x.is_finite())
            .collect();
        // The total is summed in the order given, before sorting.
        let given: Vec<f64> = units.iter().map(|u| u.1).collect();
        let total = lanes::sum(&given);
        // Negative and positive zero are one value, so units that tie keep
        // their given order.
        units.sort_by(|p, q| p.0.partial_cmp(&q.0).unwrap_or(std::cmp::Ordering::Equal));
        let sorted_values: Vec<f64> = units.iter().map(|u| u.0).collect();
        let sorted_weights: Vec<f64> = units.iter().map(|u| u.1).collect();
        Ok(Self::scaled(sorted_values, &sorted_weights, total))
    }

    /// The group from values that are finite and already ascending, with the
    /// total weight summed in the original order.
    fn from_sorted(values: &[f64], weights: &[f64], total: f64) -> Result<Self, Error> {
        check_group(values, weights)?;
        Ok(Self::scaled(values.to_vec(), weights, total))
    }

    fn scaled(all_values: Vec<f64>, weights: &[f64], total: f64) -> Self {
        let positive: Vec<(f64, f64)> = all_values
            .iter()
            .copied()
            .zip(weights.iter().copied())
            .filter(|u| u.1 > 0.0)
            .collect();
        Self {
            all_values,
            values: positive.iter().map(|u| u.0).collect(),
            weights: positive.iter().map(|u| u.1 / total).collect(),
        }
    }

    /// The value of the last unit whose cumulative weight is at most each
    /// probability, or the smallest value when there is none.
    fn read_as_steps(&self, probabilities: &[f64]) -> Vec<f64> {
        let cumulative = cumulative_probabilities(&self.weights);
        probabilities
            .iter()
            .map(|&p| {
                let reached = cumulative.partition_point(|&c| c <= p);
                self.values[reached.saturating_sub(1)]
            })
            .collect()
    }

    #[expect(
        clippy::float_cmp,
        reason = "values are compared for being the same sample value"
    )]
    /// The distinct value at each probability, where the distinct values of
    /// `pooled` in ascending order take the share of the group's weight that
    /// their units have.
    fn read_at_distinct_values(&self, pooled: &[f64], probabilities: &[f64]) -> Vec<f64> {
        let total = lanes::sum(&self.weights);
        let mass: Vec<f64> = pooled
            .iter()
            .map(|&value| {
                let at_value: f64 = self
                    .values
                    .iter()
                    .zip(&self.weights)
                    .filter(|(x, _)| **x == value)
                    .map(|(_, w)| *w)
                    .sum();
                at_value / total
            })
            .collect();
        let mut edges = vec![0.0_f64];
        edges.extend(cumulative_probabilities(&mass));
        let top = self.values[self.values.len() - 1];
        probabilities
            .iter()
            .map(|&p| {
                let reached = edges.partition_point(|&e| e <= p);
                if p >= edges[edges.len() - 1] {
                    top
                } else {
                    pooled[reached.max(1) - 1]
                }
            })
            .collect()
    }
}

/// Cramér's V of a categorical variable across two groups from the weight of
/// each category in each group.
///
/// With weights of one it is [`cramers_v`] on counts, and it does not depend
/// on the scale of the weights. Categories without weight in both groups are
/// skipped.
///
/// MatchIt and cobalt have no Cramér's V, so there is no R reference. The
/// weighted form treats the weights as counts.
///
/// # Errors
///
/// [`Error::Input`] when the slices differ in length or a weight is
/// negative or not finite, and [`Error::Undefined`] when the total weight is
/// 0.
pub fn cramers_v_weighted(weights_a: &[f64], weights_b: &[f64]) -> Result<f64, Error> {
    check::same_length("weights_b", weights_a.len(), weights_b.len())?;
    check::weights("weights_a", weights_a)?;
    check::weights("weights_b", weights_b)?;
    let total_a = lanes::sum(weights_a);
    let total_b = lanes::sum(weights_b);
    let n = total_a + total_b;
    if n <= 0.0 {
        return Err(no_total());
    }
    let mut chi2 = 0.0;
    for (&ca, &cb) in weights_a.iter().zip(weights_b) {
        let row = ca + cb;
        if row == 0.0 {
            continue;
        }
        let expected_a = row * total_a / n;
        let expected_b = row * total_b / n;
        if expected_a > 0.0 {
            chi2 += ((ca - expected_a) * (ca - expected_a)) / expected_a;
        }
        if expected_b > 0.0 {
            chi2 += ((cb - expected_b) * (cb - expected_b)) / expected_b;
        }
    }
    Ok((chi2 / n).sqrt())
}

/// Cramér's V of a categorical variable across two groups, from the count of
/// each category in each group.
///
/// Categories absent from both groups are skipped.
///
/// # Errors
///
/// [`Error::Input`] when the slices differ in length, and
/// [`Error::Undefined`] when both groups are empty.
pub fn cramers_v(counts_a: &[usize], counts_b: &[usize]) -> Result<f64, Error> {
    check::same_length("counts_b", counts_a.len(), counts_b.len())?;
    let total_a: usize = counts_a.iter().sum();
    let total_b: usize = counts_b.iter().sum();
    let total = total_a + total_b;
    if total == 0 {
        return Err(no_total());
    }
    let (na, nb, n) = (total_a as f64, total_b as f64, total as f64);
    let mut chi2 = 0.0;
    for (&ca, &cb) in counts_a.iter().zip(counts_b) {
        let row = (ca + cb) as f64;
        if row == 0.0 {
            continue;
        }
        let expected_a = row * na / n;
        let expected_b = row * nb / n;
        if expected_a > 0.0 {
            chi2 += ((ca as f64 - expected_a) * (ca as f64 - expected_a)) / expected_a;
        }
        if expected_b > 0.0 {
            chi2 += ((cb as f64 - expected_b) * (cb as f64 - expected_b)) / expected_b;
        }
    }
    // Two groups, so min(rows - 1, columns - 1) is 1 for two or more
    // categories.
    Ok((chi2 / n).sqrt())
}

/// The error of a statistic with a group that has no value or no weight.
const fn empty_group() -> Error {
    undefined("the distance between the groups", "a group is empty")
}

/// The error of Cramér's V over groups without weight.
const fn no_total() -> Error {
    undefined("Cramér's V", "both groups are empty")
}

/// The error of a weight that is negative or not finite, at `row`.
const fn weight_error(value: f64, row: usize) -> Error {
    if value.is_finite() {
        Error::Input(InputError::Domain {
            what: "weight",
            value,
            domain: "[0, inf)",
            row: Some(row),
        })
    } else {
        Error::Input(InputError::NotFinite {
            what: "weight",
            row,
            column: None,
        })
    }
}

/// A group's values and weights of one length, the weights finite and not
/// negative.
fn check_group(values: &[f64], weights: &[f64]) -> Result<(), Error> {
    check::same_length("weights", values.len(), weights.len())?;
    check::weights("weights", weights)?;
    Ok(())
}

fn sorted_finite(values: &[f64]) -> Option<Vec<f64>> {
    let mut sorted: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return None;
    }
    sorted.sort_by(f64::total_cmp);
    Some(sorted)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn undefined_statistics_are_none() {
        assert_eq!(
            smd(
                Moments {
                    mean: 1.0,
                    variance: 0.0
                },
                Moments {
                    mean: 0.0,
                    variance: 0.0
                }
            )
            .ok(),
            None
        );
        assert_eq!(smd_proportion(1.0, 1.0).ok(), None);
        assert_eq!(variance_ratio(1.0, 0.0).ok(), None);
        assert_eq!(ecdf_distance(&[], &[1.0]).ok(), None);
        assert_eq!(eqq_distance(&[f64::NAN], &[1.0]).ok(), None);
        assert_eq!(cramers_v(&[0, 0], &[0, 0]).ok(), None);
    }

    #[test]
    fn identical_groups_are_balanced() {
        let x = [1.0, 2.0, 2.0, 5.0];
        assert_eq!(ecdf_distance(&x, &x).ok(), Some((0.0, 0.0)));
        assert_eq!(eqq_distance(&x, &x).ok(), Some((0.0, 0.0)));
        assert_eq!(cramers_v(&[3, 5], &[6, 10]).ok(), Some(0.0));
    }

    #[test]
    fn known_values() {
        assert!(
            (smd(Moments::from_sd(1.0, 1.0), Moments::from_sd(0.0, 1.0)).unwrap() - 1.0).abs()
                < 1e-15
        );
        assert!((smd_proportion(0.5, 0.5).unwrap()).abs() < 1e-15);
        // The mean of the variances 0.25 and 0.09 is 0.17.
        let apart = smd_proportion(0.5, 0.1).unwrap();
        assert!((apart - 0.4 / 0.17_f64.sqrt()).abs() < 1e-15);
        // Disjoint supports: the empirical distribution functions differ by 1
        // at the top of the lower group.
        let (_, ks) = ecdf_distance(&[0.0, 1.0], &[2.0, 3.0]).unwrap();
        assert!((ks - 1.0).abs() < 1e-15);
        // A shift by 2 moves every quantile by 2.
        let (mean, max) = eqq_distance(&[0.0, 1.0, 2.0], &[2.0, 3.0, 4.0, 2.5]).unwrap();
        assert!(mean > 0.0 && max <= 2.0 + 1e-12);
        // Perfect association between group and category.
        assert!((cramers_v(&[10, 0], &[0, 10]).unwrap() - 1.0).abs() < 1e-12);
    }

    /// Sorting by hand with the ties kept in order, as the caller of the sorted
    /// form does, gives the unsorted form's result bit for bit.
    #[test]
    fn weighted_eqq_sorted_form_equals_the_unsorted_form() {
        let a = [2.0, -0.0, 0.0, 1.0, 2.0, 0.0, 3.5, 1.0];
        let wa = [0.1, 0.3, 0.7, 0.2, 1.1, 0.0, 0.4, 0.9];
        let b = [1.0, 0.0, -0.0, 2.0, 2.0];
        let wb = [0.3, 0.1, 0.7, 0.2, 0.5];
        let sorted = |values: &[f64], weights: &[f64]| {
            let mut units: Vec<(f64, f64)> = values
                .iter()
                .copied()
                .zip(weights.iter().copied())
                .collect();
            units.sort_by(|p, q| p.0.partial_cmp(&q.0).unwrap());
            let (v, w): (Vec<f64>, Vec<f64>) = units.into_iter().unzip();
            (v, w, lanes::sum(weights))
        };
        let ((va, swa, ta), (vb, swb, tb)) = (sorted(&a, &wa), sorted(&b, &wb));
        let expected = eqq_distance_weighted(&a, &wa, &b, &wb).unwrap();
        let got = eqq_distance_weighted_sorted(&va, &swa, ta, &vb, &swb, tb).unwrap();
        assert_eq!(expected.0.to_bits(), got.0.to_bits());
        assert_eq!(expected.1.to_bits(), got.1.to_bits());
    }

    #[test]
    fn weighted_eqq_with_equal_counts_compares_order_statistics() {
        let a = [3.0, 1.0, 2.0];
        let b = [2.5, 4.0, 0.0];
        let weights = [1.0, 2.0, 5.0];
        // Sorted: 1, 2, 3 against 0, 2.5, 4 whatever the positive weights.
        let (mean, max) = eqq_distance_weighted(&a, &weights, &b, &weights).unwrap();
        assert!((mean - (1.0 + 0.5 + 1.0) / 3.0).abs() < 1e-15);
        assert!((max - 1.0).abs() < 1e-15);
    }

    #[test]
    fn weighted_eqq_reads_the_larger_group_as_a_step_function() {
        // Six distinct values, so the step branch applies. The smaller group
        // has cumulative weights 0.5 and 1. The larger group has cumulative
        // weights 0.25, 0.5, 0.75 and 1 at 10, 20, 30 and 40, so it reads 20
        // at 0.5 (the last unit not above it) and 40 at 1.
        let small = [11.0, 45.0];
        let large = [10.0, 20.0, 30.0, 40.0];
        let (mean, max) = eqq_distance_weighted(&small, &[1.0, 1.0], &large, &[1.0; 4]).unwrap();
        assert!((mean - 7.0).abs() < 1e-15);
        assert!((max - 9.0).abs() < 1e-15);
        // Zero weights remove units from the comparison but not their values
        // from the count of distinct values.
        let with_zero =
            eqq_distance_weighted(&[11.0, 45.0, 99.0], &[1.0, 1.0, 0.0], &large, &[1.0; 4])
                .unwrap();
        assert_eq!(with_zero, (mean, max));
    }

    #[test]
    fn weighted_eqq_few_values_read_the_largest_value_of_the_larger_group() {
        // Larger group: 1 1 1 2. Smaller group: 2 3. At p = 0.5 the larger
        // group reads 1 and at p = 1 its own maximum, 2, so the gaps are 1 and 1.
        let (mean, max) =
            eqq_distance_weighted(&[2.0, 3.0], &[1.0, 1.0], &[1.0, 1.0, 1.0, 2.0], &[1.0; 4])
                .unwrap();
        assert!((mean - 1.0).abs() < 1e-15);
        assert!((max - 1.0).abs() < 1e-15);
    }

    #[test]
    fn weighted_eqq_is_undefined_without_weight_in_a_group() {
        assert_eq!(
            eqq_distance_weighted(&[1.0, 2.0], &[0.0, 0.0], &[1.0], &[1.0]).ok(),
            None
        );
        assert_eq!(
            eqq_distance_weighted(&[1.0], &[-1.0], &[1.0], &[1.0]).ok(),
            None
        );
        assert_eq!(
            eqq_distance_weighted(&[1.0], &[1.0, 1.0], &[1.0], &[1.0]).ok(),
            None
        );
    }

    #[test]
    fn weighted_cramers_v_matches_a_hand_computation() {
        // Weights 2 and 1 against 1 and 2: n = 6, every expected weight is
        // 1.5, chi-square = 4 * 0.25 / 1.5 = 2/3 and V = sqrt(2/3 / 6) = 1/3.
        let v = cramers_v_weighted(&[2.0, 1.0], &[1.0, 2.0]).unwrap();
        assert!((v - 1.0 / 3.0).abs() < 1e-15);
        let scaled = cramers_v_weighted(&[5.0, 2.5], &[2.5, 5.0]).unwrap();
        assert!((scaled - v).abs() < 1e-15);
        // Weights of one are the counts.
        let counts = cramers_v(&[3, 5, 0], &[6, 2, 0]).unwrap();
        let weights = cramers_v_weighted(&[3.0, 5.0, 0.0], &[6.0, 2.0, 0.0]).unwrap();
        assert_eq!(counts.to_bits(), weights.to_bits());
        assert_eq!(cramers_v_weighted(&[0.0], &[0.0]).ok(), None);
        assert_eq!(cramers_v_weighted(&[1.0], &[-1.0]).ok(), None);
    }

    #[test]
    fn weighted_cramers_v_does_not_depend_on_the_weight_scale() {
        let a = [3.0, 1.0, 2.0];
        let b = [1.0, 3.0, 2.0];
        let base = cramers_v_weighted(&a, &b).unwrap();
        let scaled_a: Vec<f64> = a.iter().map(|v| v * 1e-13).collect();
        let scaled_b: Vec<f64> = b.iter().map(|v| v * 1e-13).collect();
        let small = cramers_v_weighted(&scaled_a, &scaled_b).unwrap();
        // Scaling by a power of ten changes each term by a few rounding errors.
        assert!((base - small).abs() < 1e-12, "{base} {small}");
    }

    #[test]
    fn weighted_ecdf_with_unit_weights_matches_the_unweighted_distance() {
        let case = [1.0, 2.0, 2.0, 5.0];
        let control = [0.5, 2.0, 4.0];
        let points: Vec<(f64, bool, f64)> = case
            .iter()
            .map(|value| (*value, true, 1.0))
            .chain(control.iter().map(|value| (*value, false, 1.0)))
            .collect();
        let weighted = ecdf_distance_weighted(&points).unwrap();
        let plain = ecdf_distance(&case, &control).unwrap();
        assert!((weighted.0 - plain.0).abs() < 1e-15);
        assert!((weighted.1 - plain.1).abs() < 1e-15);
    }

    #[test]
    fn weighted_ecdf_counts_zero_weight_points_as_evaluation_points() {
        // The point at 9 carries no mass but is an evaluation point where the
        // two distribution functions already agree at one, so the mean gap is a third.
        let points = [(1.0, true, 1.0), (2.0, false, 1.0), (9.0, false, 0.0)];
        let (mean, max) = ecdf_distance_weighted(&points).unwrap();
        assert!((max - 1.0).abs() < 1e-15);
        assert!((mean - 1.0 / 3.0).abs() < 1e-15);
    }

    #[test]
    fn weighted_ecdf_is_undefined_without_mass_in_a_group() {
        assert_eq!(ecdf_distance_weighted(&[(1.0, true, 1.0)]).ok(), None);
        assert_eq!(
            ecdf_distance_weighted(&[(1.0, true, 1.0), (2.0, false, 0.0)]).ok(),
            None
        );
    }

    /// The gaps are those of the empirical distribution functions evaluated by
    /// counting, at each distinct pooled value, ties and signed zeros included.
    #[test]
    fn ecdf_gaps_follow_the_counting_definition() {
        let a = [-1.0, -0.0, 0.0, 2.0, 2.0, 5.0];
        let b = [0.0, 1.0, 2.0, 7.0];
        let mut pooled: Vec<f64> = a.iter().chain(&b).copied().collect();
        pooled.sort_by(f64::total_cmp);
        pooled.dedup();
        let expected: Vec<f64> = pooled
            .iter()
            .map(|&point| {
                let fa = a.partition_point(|&v| v <= point) as f64 / a.len() as f64;
                let fb = b.partition_point(|&v| v <= point) as f64 / b.len() as f64;
                (fa - fb).abs()
            })
            .collect();
        let got: Vec<f64> = ecdf_gaps_sorted(&a, &b).collect();
        assert_eq!(got.len(), expected.len());
        for (g, e) in got.iter().zip(&expected) {
            assert_eq!(g.to_bits(), e.to_bits());
        }
    }
}
