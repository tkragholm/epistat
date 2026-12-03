//! Differences between two arms in weighted means and weighted quantiles,
//! over many windows of rows, under the fractional random weight cluster
//! bootstrap.
//!
//! # Algorithm
//!
//! Every row has a weight `w_i`, a cluster `g(i)` and an arm, exposed or
//! comparator. A window is a list of rows, and a row may be in several
//! windows. Replicate `r` gives cluster `g` the weight `u_g` of
//! `epistat_rng::dirichlet_weights(G, seeds[r])`, `G` independent `Exp(1)`
//! variates scaled to sum to `G`, and row `i` the weight `w_i u_g(i)`.
//!
//! [`mean_differences`] gives, for a value `y` and a window, the
//! weighted mean of `y` among the exposed rows of the window minus that among
//! the comparator rows:
//!
//! ```text
//! sum_g u_g A_g / sum_g u_g B_g  -  sum_g u_g C_g / sum_g u_g D_g
//! ```
//!
//! where `A_g` and `B_g` are the sums of `w_i y_i` and of `w_i` over the
//! exposed rows of cluster `g` in the window, and `C_g` and `D_g` the same
//! over its comparator rows. These four per-cluster sums do not depend on the
//! draw, so they are formed once, in row order, and each replicate reads them
//! through [`ClusterSums`]: its cost is a dot product over the clusters,
//! whatever the number of rows. The difference is [`mean_difference`] of the
//! four totals.
//!
//! [`quantile_differences`] gives, for each probability `p`, the
//! weighted quantile of `y` among the exposed rows of a window minus that
//! among its comparator rows, by the inverse of the weighted empirical
//! distribution function: with an arm's usable rows sorted by value and `W_k`
//! the cumulative replicate weight of the first `k` of them, the quantile is
//! the first sorted value with `W_k >= p W_n` \[3\]. The sort and the arm of
//! each row are found once per window. A replicate forms the cumulative
//! weights of each arm in sorted order and searches them.
//!
//! The point estimate of each statistic is the same computation with every
//! cluster weight equal to 1.
//!
//! # Rows that are not used
//!
//! A row whose value is NaN, which is how a caller passes a missing value, is
//! left out of that value's statistics rather than counted as zero. A row
//! whose weight is NaN, zero or negative is left out of every statistic. A
//! statistic is undefined, `None`, in a replicate in which either arm has no
//! positive total weight in the window.
//!
//! # Clusters
//!
//! Clusters are numbered by their codes, `0` to `G - 1`, with `G` one more
//! than the largest code. A code that no row carries still takes part in the
//! draw, so the weights of the other clusters, which are scaled to sum to
//! `G`, depend on it. Codes from a dense recoding have no such gaps.
//!
//! # Determinism
//!
//! The per-cluster sums of a window add their rows in window order, and each
//! replicate total adds its clusters in code order from `-0.0`, as
//! [`ClusterSums`] does. Under [`QuantileSearch::Exact`] rows of equal value
//! keep their window order, so the cumulative weights are the running sums of
//! a sequential pass. Under [`QuantileSearch::Tolerant`] the sort is unstable,
//! deterministic for given input but with rows of equal value in no stated
//! order. Each replicate depends on its seed alone, so the result is the same
//! on any number of threads.
//!
//! # References
//!
//! 1. Rubin DB. The Bayesian bootstrap. Ann Stat. 1981;9(1):130-4.
//! 2. Xu L, Gotwalt C, Hong Y, King CB, Meeker WQ. Applications of the
//!    fractional-random-weight bootstrap. Am Stat. 2020;74(4):345-58.
//! 3. Hyndman RJ, Fan Y. Sample quantiles in statistical packages. Am Stat.
//!    1996;50(4):361-5. Definition 1, which this is with equal weights.

use epistat_core::{InputError, check};
use epistat_rng::dirichlet_weights;
use rayon::prelude::*;

use super::{ClusterSums, Replicated, mean_difference};
use crate::{Error, check_length};

/// The per-cluster sums of one statistic, in the order of
/// [`mean_difference`]: exposed numerator and denominator, comparator
/// numerator and denominator.
const ARM_SUMS: usize = 4;

/// The rows of a comparison of two arms: a weight, a cluster code and an arm
/// for each row.
#[derive(Clone, Copy, Debug)]
pub struct ArmRows<'a> {
    weight: &'a [f64],
    cluster: &'a [u32],
    exposed: &'a [bool],
    clusters: usize,
}

impl<'a> ArmRows<'a> {
    /// The rows from their weights, cluster codes and arms, `true` for the
    /// exposed arm. The number of clusters is one more than the largest code,
    /// 0 without rows.
    ///
    /// # Errors
    ///
    /// [`InputError::Length`] when the three columns differ in length.
    pub fn new(weight: &'a [f64], cluster: &'a [u32], exposed: &'a [bool]) -> Result<Self, Error> {
        check_length("cluster", weight.len(), cluster.len())?;
        check_length("exposed", weight.len(), exposed.len())?;
        let clusters = cluster.iter().copied().max().map_or(0, |m| m as usize + 1);
        Ok(Self {
            weight,
            cluster,
            exposed,
            clusters,
        })
    }

    /// The number of rows.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.weight.len()
    }

    /// Whether there are no rows.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.weight.is_empty()
    }

    /// The number of clusters the weights are drawn over.
    #[must_use]
    pub const fn clusters(&self) -> usize {
        self.clusters
    }

    /// Refuse a window row past the last row.
    fn check_windows(&self, windows: &[&[u32]]) -> Result<(), Error> {
        let n = self.len();
        for window in windows {
            if let Some(&row) = window.iter().find(|&&row| row as usize >= n) {
                return Err(InputError::NotBelow {
                    what: "a row of a window",
                    value: f64::from(row),
                    limit: n as f64,
                }
                .into());
            }
        }
        Ok(())
    }

    /// Add one statistic's rows to its [`ARM_SUMS`] per-cluster columns,
    /// which `columns` holds one after the other. A cluster absent from the
    /// window adds nothing.
    fn accumulate(&self, columns: &mut [f64], rows: &[u32], value: &[f64]) {
        let (exposed_numerator, rest) = columns.split_at_mut(self.clusters);
        let (exposed_denominator, rest) = rest.split_at_mut(self.clusters);
        let (comparator_numerator, comparator_denominator) = rest.split_at_mut(self.clusters);
        for &row in rows {
            let i = row as usize;
            if value[i].is_nan() {
                continue;
            }
            // Written as a positive test, so that a NaN weight is left out.
            let w = self.weight[i];
            if w.is_nan() || w <= 0.0 {
                continue;
            }
            let g = self.cluster[i] as usize;
            let (numerator, denominator) = if self.exposed[i] {
                (&mut *exposed_numerator, &mut *exposed_denominator)
            } else {
                (&mut *comparator_numerator, &mut *comparator_denominator)
            };
            // Two roundings, not `mul_add`: the product and then the sum.
            numerator[g] += value[i] * w;
            denominator[g] += w;
        }
    }
}

/// Bootstrap the difference of weighted means between the arms for each of
/// several value columns over each of several windows of rows.
///
/// Value column `k` over window `s` is statistic `k * windows.len() + s`.
/// Replicate `r` draws the cluster weights from `seeds[r]`, once, and every
/// statistic reads them, so the statistics are resampled together. Seeds from
/// `epistat_rng::replicate_seeds` make replicate `r` depend on the root seed
/// and `r` only. See the [module documentation](self) for the method.
///
/// Returns one [`Replicated`] per statistic, with one draw per seed. A draw,
/// or the point, is `None` where an arm of the window has no positive weight.
/// Without rows every draw and point is `None`.
///
/// # Errors
///
/// [`InputError::Length`] when a value column differs in length from the
/// rows, [`InputError::NotBelow`] when a window holds a row past the last,
/// and [`InputError::NotFinite`] when a per-cluster sum is NaN or infinite,
/// as from an infinite value or weight.
pub fn mean_differences(
    rows: &ArmRows<'_>,
    values: &[&[f64]],
    windows: &[&[u32]],
    seeds: &[u64],
) -> Result<Vec<Replicated>, Error> {
    for value in values {
        check_length("value column", rows.len(), value.len())?;
    }
    rows.check_windows(windows)?;
    let n_windows = windows.len();
    let n_statistics = values.len() * n_windows;
    let clusters = rows.clusters;
    if clusters == 0 {
        return Ok(vec![
            Replicated::new(None, vec![None; seeds.len()]);
            n_statistics
        ]);
    }
    let mut buffer = vec![0.0; n_statistics * ARM_SUMS * clusters];
    buffer
        .par_chunks_mut(ARM_SUMS * clusters)
        .enumerate()
        .for_each(|(statistic, columns)| {
            rows.accumulate(
                columns,
                windows[statistic % n_windows],
                values[statistic / n_windows],
            );
        });
    let sums = ClusterSums::from_column_major(clusters, n_statistics * ARM_SUMS, buffer)?;
    let differences = |totals: &[f64]| -> Vec<Option<f64>> {
        totals
            .as_chunks::<ARM_SUMS>()
            .0
            .iter()
            .map(|&arms| mean_difference(arms))
            .collect()
    };
    let per_replicate = sums.map_replicates(seeds, differences)?;
    let points = differences(&sums.totals(&vec![1.0; clusters])?);
    Ok(points
        .into_iter()
        .enumerate()
        .map(|(statistic, point)| {
            let draws = per_replicate.iter().map(|row| row[statistic]).collect();
            Replicated::new(point, draws)
        })
        .collect())
}

/// How [`quantile_differences`] finds the first sorted value whose
/// cumulative weight reaches the target `p` times the total.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum QuantileSearch {
    /// The first value whose cumulative weight is at least the target as
    /// floating-point numbers. Rows of equal value keep their order in the
    /// window, so the cumulative weights are those of a sequential running
    /// sum of the rows in that order.
    Exact,
    /// A cumulative weight short of the target by at most `1e-12` times the
    /// target, or by `1e-12` for a target below 1, counts as reaching it.
    /// Rows of equal value are sorted in no stated order. The tolerance is
    /// not derived from the rounding of the cumulative sum, which grows with
    /// the number of rows; it keeps agreement with an existing rule that
    /// used it. Prefer [`Exact`](Self::Exact).
    Tolerant,
}

/// One arm of one window, its usable rows sorted by value.
struct SortedArm {
    value: Vec<f64>,
    weight: Vec<f64>,
    cluster: Vec<u32>,
}

impl SortedArm {
    fn build(
        rows: &ArmRows<'_>,
        window: &[u32],
        exposed: bool,
        value: &[f64],
        search: QuantileSearch,
    ) -> Self {
        let mut kept: Vec<u32> = window
            .iter()
            .copied()
            .filter(|&row| {
                let i = row as usize;
                rows.exposed[i] == exposed && !value[i].is_nan() && rows.weight[i] > 0.0
            })
            .collect();
        let order = |&a: &u32, &b: &u32| {
            value[a as usize]
                .partial_cmp(&value[b as usize])
                .unwrap_or(std::cmp::Ordering::Equal)
        };
        match search {
            QuantileSearch::Exact => kept.sort_by(order),
            QuantileSearch::Tolerant => kept.sort_unstable_by(order),
        }
        Self {
            value: kept.iter().map(|&r| value[r as usize]).collect(),
            weight: kept.iter().map(|&r| rows.weight[r as usize]).collect(),
            cluster: kept.iter().map(|&r| rows.cluster[r as usize]).collect(),
        }
    }

    /// The quantiles under cluster weights `weights`, `None` for an arm
    /// without rows or without positive total weight. `cumulative` is
    /// working space.
    fn quantiles(
        &self,
        weights: &[f64],
        probabilities: &[f64],
        cumulative: &mut Vec<f64>,
        search: QuantileSearch,
    ) -> Option<Vec<f64>> {
        if self.value.is_empty() {
            return None;
        }
        cumulative.clear();
        cumulative.reserve(self.value.len());
        let mut running = 0.0f64;
        for (w, g) in self.weight.iter().zip(&self.cluster) {
            running += w * weights[*g as usize];
            cumulative.push(running);
        }
        let total = running;
        if total <= 0.0 {
            return None;
        }
        Some(
            probabilities
                .iter()
                .map(|&p| inverse_cdf(&self.value, cumulative, total, p, search))
                .collect(),
        )
    }
}

/// The first of the sorted, non-empty `values` whose cumulative weight
/// reaches `p * total` under `search`, by a binary search, and the last value
/// when none does.
fn inverse_cdf(
    values: &[f64],
    cumulative: &[f64],
    total: f64,
    p: f64,
    search: QuantileSearch,
) -> f64 {
    let target = p * total;
    let cutoff = match search {
        QuantileSearch::Exact => target,
        QuantileSearch::Tolerant => target - (1e-12f64).max(target.abs() * 1e-12),
    };
    let position = cumulative
        .partition_point(|&c| c < cutoff)
        .min(values.len() - 1);
    values[position]
}

/// The quantile differences of both arms under `weights`, `None` when an arm
/// has none.
fn arm_differences(
    (exposed, comparator): &(SortedArm, SortedArm),
    weights: &[f64],
    probabilities: &[f64],
    cumulative: &mut Vec<f64>,
    search: QuantileSearch,
) -> Option<Vec<f64>> {
    let exposed = exposed.quantiles(weights, probabilities, cumulative, search)?;
    let comparator = comparator.quantiles(weights, probabilities, cumulative, search)?;
    Some(
        exposed
            .iter()
            .zip(&comparator)
            .map(|(x, y)| x - y)
            .collect(),
    )
}

/// Bootstrap the difference of weighted quantiles between the arms, for each
/// window and each probability.
///
/// Replicate `r` draws the cluster weights from `seeds[r]`, as
/// [`mean_differences`] does, so a mean and a quantile of one window
/// drawn with the same seeds come from the same reweighted rows. See the
/// [module documentation](self) for the method and `search` for how the
/// quantile is found.
///
/// Returns, for each window, one [`Replicated`] per probability, with one
/// draw per seed. A replicate in which an arm of the window has no usable
/// row is `None` for every probability, and so is the point.
///
/// # Errors
///
/// [`InputError::Domain`] for a probability outside `[0, 1]` or NaN,
/// [`InputError::Length`] when `value` differs in length from the rows, and
/// [`InputError::NotBelow`] when a window holds a row past the last.
pub fn quantile_differences(
    rows: &ArmRows<'_>,
    value: &[f64],
    windows: &[&[u32]],
    probabilities: &[f64],
    seeds: &[u64],
    search: QuantileSearch,
) -> Result<Vec<Vec<Replicated>>, Error> {
    for &p in probabilities {
        check::probability("probability", p)?;
    }
    check_length("value", rows.len(), value.len())?;
    rows.check_windows(windows)?;
    let clusters = rows.clusters;
    if clusters == 0 {
        let undefined = Replicated::new(None, vec![None; seeds.len()]);
        return Ok(vec![vec![undefined; probabilities.len()]; windows.len()]);
    }
    let arms: Vec<(SortedArm, SortedArm)> = windows
        .par_iter()
        .map(|window| {
            (
                SortedArm::build(rows, window, true, value, search),
                SortedArm::build(rows, window, false, value, search),
            )
        })
        .collect();
    let per_replicate: Vec<Vec<Option<Vec<f64>>>> = seeds
        .par_iter()
        .map_init(
            || (Vec::new(), Vec::new()),
            |(weights, cumulative), &seed| {
                dirichlet_weights(clusters, seed, weights);
                arms.iter()
                    .map(|arm| arm_differences(arm, weights, probabilities, cumulative, search))
                    .collect()
            },
        )
        .collect();
    let ones = vec![1.0; clusters];
    let mut cumulative = Vec::new();
    Ok(arms
        .iter()
        .enumerate()
        .map(|(window, arm)| {
            let point = arm_differences(arm, &ones, probabilities, &mut cumulative, search);
            (0..probabilities.len())
                .map(|at| {
                    let draws = per_replicate
                        .iter()
                        .map(|row| row[window].as_ref().map(|d| d[at]))
                        .collect();
                    Replicated::new(point.as_ref().map(|d| d[at]), draws)
                })
                .collect()
        })
        .collect())
}

#[cfg(test)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "the test frames have far fewer rows than u32::MAX"
)]
mod tests {
    use super::*;
    use epistat_rng::replicate_seed;
    use epistat_testkit::assert_same_on_threads;

    fn seeds(n: u64, root: u64) -> Vec<u64> {
        (0..n).map(|r| replicate_seed(root, r)).collect()
    }

    fn bits(estimate: &Replicated) -> Vec<Option<u64>> {
        estimate
            .draws()
            .iter()
            .map(|d| d.map(f64::to_bits))
            .collect()
    }

    /// The difference under explicit cluster weights, computed from the rows.
    fn by_hand(rows: &ArmRows<'_>, value: &[f64], window: &[u32], weights: &[f64]) -> Option<f64> {
        let mut sums = vec![0.0; ARM_SUMS * rows.clusters()];
        rows.accumulate(&mut sums, window, value);
        let sums = ClusterSums::from_column_major(rows.clusters(), ARM_SUMS, sums).unwrap();
        let t = sums.totals(weights).unwrap();
        mean_difference([t[0], t[1], t[2], t[3]])
    }

    #[test]
    fn each_draw_is_the_difference_under_that_replicates_weights() {
        let clusters = 2 * 1024 + 333;
        let n = 3 * clusters;
        let cluster: Vec<u32> = (0..n).map(|i| (i % clusters) as u32).collect();
        let exposed: Vec<bool> = (0..n).map(|i| (i * 7) % 5 < 2).collect();
        let weight: Vec<f64> = (0..n).map(|i| 0.2 + ((i * 13) % 17) as f64 / 9.0).collect();
        let value: Vec<f64> = (0..n)
            .map(|i| {
                if i % 29 == 0 {
                    f64::NAN
                } else {
                    ((i * 7919) % 10_007) as f64 / 7.0 - 300.0
                }
            })
            .collect();
        let rows = ArmRows::new(&weight, &cluster, &exposed).unwrap();
        let all: Vec<u32> = (0..n as u32).collect();
        let exposed_only: Vec<u32> = all
            .iter()
            .copied()
            .filter(|&i| exposed[i as usize])
            .collect();
        let seeds = seeds(11, 5);
        let out = mean_differences(&rows, &[&value], &[&all, &exposed_only], &seeds).unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[1].defined().count(), 0, "one arm is empty");
        assert_eq!(out[1].point(), None);
        let mut weights = Vec::new();
        for (&seed, draw) in seeds.iter().zip(out[0].draws()) {
            dirichlet_weights(clusters, seed, &mut weights);
            let want = by_hand(&rows, &value, &all, &weights).unwrap();
            assert_eq!(draw.unwrap().to_bits(), want.to_bits());
        }
        let point = by_hand(&rows, &value, &all, &vec![1.0; clusters]).unwrap();
        assert_eq!(out[0].point().unwrap().to_bits(), point.to_bits());
    }

    #[test]
    fn several_value_columns_draw_what_separate_calls_draw() {
        let n = 40_usize;
        let cluster: Vec<u32> = (0..n).map(|i| (i / 3) as u32).collect();
        let exposed: Vec<bool> = (0..n).map(|i| (i / 3) % 3 == 0).collect();
        let weight: Vec<f64> = (0..n)
            .map(|i| if (i / 3) % 3 == 0 { 1.0 } else { 0.3 })
            .collect();
        let values: Vec<Vec<f64>> = (0..4_usize)
            .map(|k| {
                (0..n)
                    .map(|i| {
                        if (i + k) % 11 == 0 {
                            f64::NAN
                        } else {
                            ((i * (k + 3)) % 7) as f64 / 7.0
                        }
                    })
                    .collect()
            })
            .collect();
        let first: Vec<u32> = (0..20).collect();
        let second: Vec<u32> = (10..40).collect();
        let windows: [&[u32]; 3] = [&first, &second, &[0, 1, 2]];
        let rows = ArmRows::new(&weight, &cluster, &exposed).unwrap();
        let seeds = seeds(30, 9);
        let views: Vec<&[f64]> = values.iter().map(Vec::as_slice).collect();
        let joint = mean_differences(&rows, &views, &windows, &seeds).unwrap();
        let separate: Vec<Replicated> = views
            .iter()
            .flat_map(|value| mean_differences(&rows, &[value], &windows, &seeds).unwrap())
            .collect();
        assert_eq!(joint.len(), separate.len());
        for (a, b) in joint.iter().zip(&separate) {
            assert_eq!(bits(a), bits(b));
        }
        assert_eq!(joint[2].defined().count(), 0);
    }

    #[test]
    fn the_difference_is_the_weighted_means_subtracted() {
        // Exposed: 1 and 0 at weight 1, mean 0.5. Comparator: 1 at 0.25 and
        // 0 at 0.75, mean 0.25. A missing value is left out, not counted as 0.
        let value = [1.0, 0.0, 1.0, 0.0, f64::NAN];
        let weight = [1.0, 1.0, 0.25, 0.75, 1.0];
        let cluster = [0, 1, 2, 3, 0];
        let exposed = [true, true, false, false, true];
        let rows = ArmRows::new(&weight, &cluster, &exposed).unwrap();
        let window: Vec<u32> = (0..5).collect();
        let out = mean_differences(&rows, &[&value], &[&window], &seeds(3, 1)).unwrap();
        assert!((out[0].point().unwrap() - 0.25).abs() < 1e-15);
        assert_eq!(out[0].draws().len(), 3);
    }

    #[test]
    fn no_rows_give_undefined_draws() {
        let rows = ArmRows::new(&[], &[], &[]).unwrap();
        let out = mean_differences(&rows, &[&[]], &[&[]], &seeds(4, 1)).unwrap();
        assert_eq!(out, vec![Replicated::new(None, vec![None; 4])]);
        let q = quantile_differences(
            &rows,
            &[],
            &[&[]],
            &[0.5],
            &seeds(2, 1),
            QuantileSearch::Exact,
        )
        .unwrap();
        assert_eq!(q, vec![vec![Replicated::new(None, vec![None; 2])]]);
    }

    #[test]
    fn bad_input_is_refused() {
        let weight = [1.0, 1.0];
        let cluster = [0, 1];
        let exposed = [true, false];
        assert!(ArmRows::new(&weight, &[0], &exposed).is_err());
        let rows = ArmRows::new(&weight, &cluster, &exposed).unwrap();
        assert!(mean_differences(&rows, &[&[1.0]], &[&[0]], &[1]).is_err());
        assert!(mean_differences(&rows, &[&[1.0, 2.0]], &[&[0, 2]], &[1]).is_err());
        let inf = [f64::INFINITY, 1.0];
        assert!(mean_differences(&rows, &[&inf], &[&[0, 1]], &[1]).is_err());
        for p in [1.5, -0.1, f64::NAN] {
            let search = QuantileSearch::Exact;
            assert!(
                quantile_differences(&rows, &[1.0, 2.0], &[&[0, 1]], &[p], &[1], search).is_err()
            );
        }
    }

    #[test]
    fn the_median_is_the_first_value_reaching_half_the_weight() {
        // Four equal weights in each arm: the median target 2 is reached at
        // the second value, so the median is 2, not the 2.5 of interpolation.
        let value = [1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0];
        let weight = [1.0; 8];
        let cluster = [0, 1, 2, 3, 4, 5, 6, 7];
        let exposed = [true, true, true, true, false, false, false, false];
        let rows = ArmRows::new(&weight, &cluster, &exposed).unwrap();
        let window: Vec<u32> = (0..8).collect();
        for search in [QuantileSearch::Exact, QuantileSearch::Tolerant] {
            let out = quantile_differences(
                &rows,
                &value,
                &[&window],
                &[0.25, 0.5, 0.75],
                &seeds(2, 3),
                search,
            )
            .unwrap();
            let points: Vec<f64> = out[0].iter().map(|q| q.point().unwrap()).collect();
            assert_eq!(points, vec![1.0, 2.0, 3.0]);
        }
    }

    #[test]
    fn only_the_tolerant_search_counts_a_near_miss() {
        let short = 0.5 - 1e-15;
        let value = [1.0, 2.0, 0.0];
        let weight = [short, 0.5 + 1e-15, 1.0];
        let cluster = [0, 0, 1];
        let exposed = [true, true, false];
        let rows = ArmRows::new(&weight, &cluster, &exposed).unwrap();
        let window = [0, 1, 2];
        let median = |search| {
            quantile_differences(&rows, &value, &[&window], &[0.5], &[1], search).unwrap()[0][0]
                .point()
                .unwrap()
        };
        assert_eq!(median(QuantileSearch::Tolerant), 1.0);
        assert_eq!(median(QuantileSearch::Exact), 2.0);
    }

    #[test]
    fn each_quantile_draw_is_the_one_under_that_replicates_weights() {
        let n = 300_usize;
        let cluster: Vec<u32> = (0..n).map(|i| (i % 37) as u32).collect();
        let exposed: Vec<bool> = (0..n).map(|i| i % 3 == 0).collect();
        let weight: Vec<f64> = (0..n)
            .map(|i| {
                if i % 50 == 7 {
                    0.0
                } else {
                    0.5 + (i % 4) as f64
                }
            })
            .collect();
        let value: Vec<f64> = (0..n).map(|i| ((i * 31) % 23) as f64).collect();
        let rows = ArmRows::new(&weight, &cluster, &exposed).unwrap();
        let window: Vec<u32> = (0..n as u32).rev().collect();
        let probabilities = [0.0, 0.1, 0.5, 0.9, 1.0];
        let seeds = seeds(9, 4);
        let search = QuantileSearch::Exact;
        let out = quantile_differences(&rows, &value, &[&window], &probabilities, &seeds, search)
            .unwrap();
        let mut weights = Vec::new();
        for (r, &seed) in seeds.iter().enumerate() {
            dirichlet_weights(37, seed, &mut weights);
            let arm = |wanted: bool, p: f64| -> f64 {
                let mut kept: Vec<usize> = window
                    .iter()
                    .map(|&i| i as usize)
                    .filter(|&i| exposed[i] == wanted && weight[i] > 0.0)
                    .collect();
                kept.sort_by(|&a, &b| value[a].total_cmp(&value[b]));
                let total: f64 = kept
                    .iter()
                    .map(|&i| weight[i] * weights[cluster[i] as usize])
                    .sum();
                let mut running = 0.0;
                for &i in &kept {
                    running += weight[i] * weights[cluster[i] as usize];
                    if running >= p * total {
                        return value[i];
                    }
                }
                value[*kept.last().unwrap()]
            };
            for (at, &p) in probabilities.iter().enumerate() {
                let want = arm(true, p) - arm(false, p);
                assert_eq!(out[0][at].draws()[r], Some(want), "replicate {r} p {p}");
            }
        }
    }

    #[test]
    fn replicates_do_not_depend_on_threads() {
        let n = 5_000_usize;
        let cluster: Vec<u32> = (0..n).map(|i| (i % 701) as u32).collect();
        let exposed: Vec<bool> = (0..n).map(|i| i % 3 == 1).collect();
        let weight: Vec<f64> = (0..n).map(|i| 0.1 + (i % 9) as f64).collect();
        let value: Vec<f64> = (0..n).map(|i| (i as f64).sin()).collect();
        let window: Vec<u32> = (0..n as u32).collect();
        let half: Vec<u32> = (0..n as u32 / 2).collect();
        let rows = ArmRows::new(&weight, &cluster, &exposed).unwrap();
        let seeds = seeds(40, 8);
        assert_same_on_threads(|| {
            let mut out: Vec<Option<f64>> = Vec::new();
            for estimate in mean_differences(&rows, &[&value], &[&window, &half], &seeds).unwrap() {
                out.extend(estimate.draws());
            }
            for search in [QuantileSearch::Exact, QuantileSearch::Tolerant] {
                let quantiles = quantile_differences(
                    &rows,
                    &value,
                    &[&window, &half],
                    &[0.5, 0.9],
                    &seeds,
                    search,
                )
                .unwrap();
                for estimate in quantiles.iter().flatten() {
                    out.extend(estimate.draws());
                }
            }
            out.into_iter()
                .map(|d| d.unwrap_or(f64::NAN))
                .collect::<Vec<_>>()
        });
    }
}
