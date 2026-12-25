//! Bootstrap replicates whose draws depend only on the seed and the
//! replicate number.
//!
//! [`bootstrap`] is the bootstrap of any estimator: it refits a
//! specification on resampled rows or clusters ([`Resample`]) and collects
//! a statistic of each fit as [`Replicates`], with its standard error and
//! percentile interval. The other functions are bootstraps of particular
//! statistics that need no refit.
//!
//! Each function takes a [`Bootstrap`], the number of replicates and a root
//! seed. Replicate $r$ draws from the stream seeded with
//! [`replicate_seed`]`(seed, r)`, so a replicate is the same whichever thread
//! computes it and in whatever order. The output is the same on any number
//! of threads.
//!
//! # Method
//!
//! [`multiplier`] is the multiplier bootstrap of an asymptotically linear
//! estimator \[1\], here with Rademacher multipliers \[2\]. Given the estimate
//! $\hat\theta$ and its influence function $\psi$ over $n$ units, each replicate is
//!
//! $$
//! \hat\theta + \frac{1}{n} \sum_{i=1}^{n} s_i \psi_i, \qquad \Pr(s_i = 1) = \Pr(s_i = -1) = 1/2.
//! $$
//!
//! The signs come from the bits of `SplitMix64` outputs, 64 per output, lowest
//! bit first, a set bit meaning $+1$. The values are not centred.
//!
//! [`cluster_totals`] is the pairs cluster bootstrap \[3\]\[4\], reduced to what
//! an estimator that is linear in per-cluster totals needs. Each replicate
//! draws $G$ of the $G$ clusters with replacement. If cluster $g$ is drawn
//! $k_g$ times, then for each column $v$ the replicate total is
//!
//! $$
//! T = \sum_{g=1}^{G} k_g v_g.
//! $$
//!
//! The caller builds a ratio or other statistic from the totals, one row of
//! a [`Matrix`] per replicate. The counts
//! $k_g$ come from `epistat_rng::resample_counts`, which draws each cluster
//! index with the multiply-and-shift mapping of `Stream::below`, so the
//! draws carry its negligible bias. All columns use the same counts within a
//! replicate. [`cluster_mean_difference`] is one such statistic: the mean of a
//! value in one group of rows minus its mean in another, from four totals per
//! replicate, undefined in a replicate that draws no row of a group.
//!
//! [`ClusterSums`] is the fractional random weight bootstrap of per-cluster
//! sums: each replicate gives every cluster a Dirichlet weight with mean one
//! rather than a count, and an estimator built from weighted sums over rows,
//! such as a difference of weighted means ([`mean_difference`]), reads the
//! reweighted totals without returning to the rows.
//! [`weighted::mean_differences`] and [`weighted::quantile_differences`] are
//! two such estimators over many windows of rows at once: the difference
//! between two arms in a weighted mean, and in weighted quantiles.
//! [`standardised::mean_differences`] draws the same weights but sums each
//! window's rows exactly, and averages the differences of several windows with
//! the shares of a reference mix.
//!
//! [`unit_counts_of`] gives those counts themselves, one replicate at a time,
//! for a bootstrap that draws $n$ units with replacement and refits on each
//! replicate: replicate $r$ is `resample_counts(n, replicate_seed(seed, r))`.
//! A caller refits replicate by replicate, in parallel if it likes, and
//! never holds the counts of every replicate, which at 999 replicates of
//! $10^7$ units would be 40 GB.
//!
//! # Determinism
//!
//! Replicates are computed in parallel, each from its own seed, and written to
//! its own slot. Inside a replicate the sums run in cluster order. The result
//! is therefore identical, to the bit, for any number of threads.
//!
//! # Edge cases
//!
//! - An empty influence function is [`InputError::Empty`], and one with a
//!   value that is not finite is [`InputError::NotFinite`].
//! - No columns is [`InputError::Empty`], columns of different lengths
//!   are [`InputError::Length`] and a value that is not finite is
//!   [`InputError::NotFinite`]. Columns of length zero give an empty
//!   result.
//! - Zero replicates give an empty result.
//!
//! # References
//!
//! 1. Callaway B, Sant'Anna PHC. Difference-in-differences with multiple time
//!    periods. J Econom. 2021;225(2):200-30.
//! 2. Liu RY. Bootstrap procedures under some non-i.i.d. models. Ann Stat.
//!    1988;16(4):1696-1708.
//! 3. Efron B. Bootstrap methods: another look at the jackknife. Ann Stat.
//!    1979;7(1):1-26.
//! 4. Efron B, Tibshirani RJ. An introduction to the bootstrap. New York:
//!    Chapman & Hall; 1993.

#[cfg(doc)]
use epistat_core::InputError;
use epistat_core::{Bootstrap, Matrix, check};
use epistat_rng::{Stream, rademacher_sum, rademacher_sums, replicate_seed, resample_counts};
use epistat_stats::sum::{exact, exact_by_group, lanes};
use rayon::prelude::*;

use crate::{Error, check_length, empty};

mod cluster_sums;
pub use cluster_sums::{ClusterSums, mean_difference};

mod refit;
pub use refit::{Replicates, Resample, bootstrap, bootstrap_with};

mod replicated;
pub use replicated::{Replicated, p_value};

pub mod arms;
pub mod standardised;
pub mod weighted;

/// Replicates of a linear estimator under the Rademacher multiplier
/// bootstrap: $\hat\theta + \sum_i s_i \psi_i / n$ with independent signs $s_i$.
/// Replicate $r$ draws its signs from `replicate_seed(seed, r)`.
///
/// # Errors
///
/// [`InputError::Empty`] for an empty influence function and
/// [`InputError::NotFinite`] for a value of it that is not finite.
pub fn multiplier(estimate: f64, psi: &[f64], bootstrap: Bootstrap) -> Result<Vec<f64>, Error> {
    if psi.is_empty() {
        return Err(empty("influence function"));
    }
    epistat_core::check::finite("influence function", psi)?;
    let Bootstrap { replicates, seed } = bootstrap;
    let n = psi.len() as f64;
    let mut out = vec![0.0; replicates];
    out.par_chunks_mut(LANES)
        .enumerate()
        .for_each(|(block, chunk)| {
            let first = (block * LANES) as u64;
            if chunk.len() == LANES {
                let mut streams: [Stream; LANES] =
                    std::array::from_fn(|l| Stream::seeded(replicate_seed(seed, first + l as u64)));
                let sums = rademacher_sums(psi, &mut streams);
                for (slot, sum) in chunk.iter_mut().zip(sums) {
                    *slot = estimate + sum / n;
                }
            } else {
                for (l, slot) in chunk.iter_mut().enumerate() {
                    let mut stream = Stream::seeded(replicate_seed(seed, first + l as u64));
                    *slot = estimate + rademacher_sum(psi, &mut stream) / n;
                }
            }
        });
    Ok(out)
}

/// Replicates drawn side by side in [`multiplier`].
const LANES: usize = 8;

/// Totals of per-cluster columns under the pairs cluster bootstrap: each
/// replicate draws $G$ of the $G$ clusters with replacement, and a cluster
/// drawn $k$ times contributes $k$ times its values. Replicate $r$ draws from
/// `replicate_seed(seed, r)`.
///
/// Returns one row per replicate and one column per column of `columns`, or
/// no rows when the columns have length zero.
///
/// # Errors
///
/// [`InputError::Empty`] for no columns, [`InputError::Length`] when they
/// differ in length, and [`InputError::NotFinite`] for a NaN or infinite
/// value, at its row and column, or for a total that overflows.
pub fn cluster_totals(columns: &[&[f64]], bootstrap: Bootstrap) -> Result<Matrix<f64>, Error> {
    let totals = cluster_totals_flat(columns, bootstrap)?;
    let rows = if totals.is_empty() {
        0
    } else {
        bootstrap.replicates
    };
    Ok(Matrix::new(rows, columns.len(), totals)?)
}

/// [`cluster_totals`] as `replicates * columns.len()` totals, replicate by
/// replicate, empty for columns of length zero.
fn cluster_totals_flat(columns: &[&[f64]], bootstrap: Bootstrap) -> Result<Vec<f64>, Error> {
    let Bootstrap { replicates, seed } = bootstrap;
    let clusters = columns
        .first()
        .ok_or_else(|| empty("per-cluster columns"))?
        .len();
    for (index, column) in columns.iter().enumerate() {
        check_length("per-cluster column", clusters, column.len())?;
        check::finite_column("per-cluster column", index, column)?;
    }
    if clusters == 0 {
        return Ok(Vec::new());
    }
    let width = columns.len();
    let mut totals = vec![0.0; replicates * width];
    totals
        .par_chunks_mut(width)
        .enumerate()
        .for_each(|(r, row)| {
            let counts = resample_counts(clusters, replicate_seed(seed, r as u64));
            for (slot, column) in row.iter_mut().zip(columns) {
                *slot = lanes::sum_map2(&counts, column, |k, v| f64::from(k) * v);
            }
        });
    Ok(totals)
}

/// The difference of two group means, with its pairs cluster bootstrap, from
/// [`cluster_mean_difference`].
#[derive(Clone, Debug, PartialEq)]
pub struct MeanDifference {
    /// Rows in the first and in the second group.
    pub n: [usize; 2],
    /// The mean of each group, `None` for a group without rows.
    pub means: [Option<f64>; 2],
    /// The first mean minus the second, at the point and in each replicate,
    /// undefined where a group has no row.
    pub difference: Replicated,
}

/// The mean of `value` over the rows with `group` `Some(true)` minus its mean
/// over the rows with `Some(false)`, at the point and in each replicate of
/// the pairs cluster bootstrap of [`cluster_totals`]. Rows with `None` belong
/// to neither group but their clusters are drawn: the clusters are every
/// label of `cluster`, numbered in the order of the labels.
///
/// The value sum and the row count of each group within each cluster are
/// correctly rounded sums ([`epistat_stats::sum::exact_by_group`]), so they
/// do not depend on the order of the rows. Each mean is the sum of the
/// per-cluster sums, taken in cluster order, over the number of rows.
///
/// # Errors
///
/// [`InputError::Length`] when the columns differ in length, and
/// [`InputError::NotFinite`] for a value of a row in a group that is not
/// finite.
pub fn cluster_mean_difference(
    cluster: &[u32],
    value: &[f64],
    group: &[Option<bool>],
    bootstrap: Bootstrap,
) -> Result<MeanDifference, Error> {
    check_length("value", cluster.len(), value.len())?;
    check_length("group", cluster.len(), group.len())?;
    let mut labels = cluster.to_vec();
    labels.sort_unstable();
    labels.dedup();
    let mut n = [0_usize; 2];
    let mut local = Vec::with_capacity(cluster.len());
    for ((label, &v), &g) in cluster.iter().zip(value).zip(group) {
        if let Some(first) = g {
            check::finite("value", &[v])?;
            n[usize::from(!first)] += 1;
        }
        // Every label is among the distinct ones, of which there are at most
        // `u32::MAX + 1`, so its position is a `u32`.
        let at = labels.binary_search(label).unwrap_or_default();
        local.push(u32::try_from(at).unwrap_or(u32::MAX));
    }
    // Value sum and row count of the first group, then of the second, per
    // cluster, each correctly rounded.
    let cells = exact_by_group(&local, labels.len(), 4, |row, out| {
        out.fill(0.0);
        if let Some(first) = group[row] {
            let at = if first { 0 } else { 2 };
            out[at] = value[row];
            out[at + 1] = 1.0;
        }
    })
    .map_err(Error::Sum)?;
    #[expect(clippy::cast_precision_loss, reason = "row counts are far below 2^53")]
    let mean =
        |at: usize, rows: usize| (rows > 0).then(|| cells[at].iter().sum::<f64>() / rows as f64);
    let means = [mean(0, n[0]), mean(2, n[1])];
    let draws = if labels.is_empty() {
        Vec::new()
    } else {
        let views: Vec<&[f64]> = cells.iter().map(Vec::as_slice).collect();
        cluster_totals_flat(&views, bootstrap)?
            .as_slice()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|t| (t[1] != 0.0 && t[3] != 0.0).then(|| t[0] / t[1] - t[2] / t[3]))
            .collect()
    };
    let point = means[0].zip(means[1]).map(|(a, b)| a - b);
    Ok(MeanDifference {
        n,
        means,
        difference: Replicated::new(point, draws),
    })
}

/// The difference of two weighted group means, the weights fixed, with the
/// pairs cluster bootstrap of [`cluster_totals`]: [`cluster_mean_difference`]
/// with a weight for each row.
///
/// Each group's mean is $\sum_i w_i y_i / \sum_i w_i$ over its rows. Within each
/// cluster the two sums of each group are correctly rounded sums
/// ([`epistat_stats::sum::exact_by_group`]), and the point adds the clusters'
/// sums with [`epistat_stats::sum::exact`], so neither depends on the order of
/// the rows. A replicate totals the clusters' sums over its draw, each cluster
/// as often as it is drawn, and its difference is undefined where a group's
/// total weight is not positive, as the point's is. The weights are not
/// redrawn: they are those of the full sample. `n` counts the rows of each
/// group, whatever their weight. Rows with `None` belong to neither group but
/// their clusters are drawn, numbered in the order of the labels.
///
/// # Errors
///
/// [`InputError::Length`] when the columns differ in length, and
/// [`InputError::NotFinite`] for a value or weight of a row in a group that
/// is not finite.
pub fn cluster_weighted_mean_difference(
    cluster: &[u32],
    value: &[f64],
    weight: &[f64],
    group: &[Option<bool>],
    bootstrap: Bootstrap,
) -> Result<MeanDifference, Error> {
    check_length("value", cluster.len(), value.len())?;
    check_length("weight", cluster.len(), weight.len())?;
    check_length("group", cluster.len(), group.len())?;
    let mut labels = cluster.to_vec();
    labels.sort_unstable();
    labels.dedup();
    let mut n = [0_usize; 2];
    let mut local = Vec::with_capacity(cluster.len());
    for (((label, &v), &w), &g) in cluster.iter().zip(value).zip(weight).zip(group) {
        if let Some(first) = g {
            check::finite("value", &[v])?;
            check::finite("weight", &[w])?;
            n[usize::from(!first)] += 1;
        }
        let at = labels.binary_search(label).unwrap_or_default();
        local.push(u32::try_from(at).unwrap_or(u32::MAX));
    }
    // Weighted value sum and weight of the first group, then of the second,
    // per cluster, each correctly rounded.
    let cells = exact_by_group(&local, labels.len(), 4, |row, out| {
        out.fill(0.0);
        if let Some(first) = group[row] {
            let at = if first { 0 } else { 2 };
            out[at] = weight[row] * value[row];
            out[at + 1] = weight[row];
        }
    })
    .map_err(Error::Sum)?;
    let total = |at: usize| exact(cells[at].iter().copied());
    let mean = |at: usize| {
        let denominator = total(at + 1);
        (denominator > 0.0).then(|| total(at) / denominator)
    };
    let means = [mean(0), mean(2)];
    let draws = if labels.is_empty() {
        Vec::new()
    } else {
        let views: Vec<&[f64]> = cells.iter().map(Vec::as_slice).collect();
        cluster_totals_flat(&views, bootstrap)?
            .as_slice()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|t| (t[1] > 0.0 && t[3] > 0.0).then(|| t[0] / t[1] - t[2] / t[3]))
            .collect()
    };
    let point = means[0].zip(means[1]).map(|(a, b)| a - b);
    Ok(MeanDifference {
        n,
        means,
        difference: Replicated::new(point, draws),
    })
}

/// How often each of `n` units is drawn, with replacement, in replicate
/// `replicate` of `bootstrap`: $n$ counts summing to $n$, from
/// `resample_counts(n, replicate_seed(seed, replicate))`.
///
/// The draws depend on the seed and the replicate number only, so replicates
/// may be drawn in any order and on any thread. The function does not check
/// `replicate` against `bootstrap.replicates`; the caller loops over
/// `0..bootstrap.replicates`.
#[must_use]
pub fn unit_counts_of(n: usize, bootstrap: Bootstrap, replicate: usize) -> Vec<u32> {
    resample_counts(n, replicate_seed(bootstrap.seed, replicate as u64))
}

#[cfg(test)]
mod tests {
    use super::*;
    use epistat_core::Seed;
    use epistat_kernels::math;
    use epistat_testkit::assert_same_on_threads;

    #[test]
    fn replicates_do_not_depend_on_threads() {
        let psi: Vec<f64> = (0..5_000).map(|i| f64::from(i % 13) - 6.0).collect();
        let columns: Vec<f64> = (0..300).map(|i| f64::from(i % 5)).collect();
        assert_same_on_threads(|| {
            let mut out = multiplier(1.0, &psi, Bootstrap::new(500, Seed(42))).unwrap();
            out.extend(
                cluster_totals(&[&columns, &columns], Bootstrap::new(200, Seed(7)))
                    .unwrap()
                    .as_slice(),
            );
            let bootstrap = Bootstrap::new(50, Seed(3));
            let counts: Vec<Vec<u32>> = (0..bootstrap.replicates)
                .into_par_iter()
                .map(|r| unit_counts_of(37, bootstrap, r))
                .collect();
            out.extend(counts.into_iter().flatten().map(f64::from));
            out
        });
    }

    #[test]
    fn a_cluster_total_matches_its_resample_counts() {
        let values = [1.0, 10.0, 100.0];
        let totals = cluster_totals(&[&values], Bootstrap::new(3, Seed(5))).unwrap();
        // One row per replicate, one column per column of sums.
        assert_eq!((totals.n_rows(), totals.n_columns()), (3, 1));
        for (r, &total) in totals.as_slice().iter().enumerate() {
            let counts = resample_counts(3, replicate_seed(Seed(5), r as u64));
            assert_eq!(unit_counts_of(3, Bootstrap::new(3, Seed(5)), r), counts);
            let expected: f64 = counts
                .iter()
                .zip(values)
                .map(|(&k, v)| f64::from(k) * v)
                .sum();
            assert_eq!(total.to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn multiplier_replicates_centre_on_the_estimate() {
        let psi = vec![1.0; 64];
        let draws = multiplier(3.0, &psi, Bootstrap::new(2_000, Seed(1))).unwrap();
        let mean = draws.iter().sum::<f64>() / 2_000.0;
        assert!((mean - 3.0).abs() < 0.01);
    }

    #[test]
    fn multiplier_equals_one_replicate_at_a_time() {
        for n in [1usize, 5, 64, 65, 1_000] {
            let psi: Vec<f64> = (0..n)
                .map(|i| {
                    if i % 11 == 3 {
                        -0.0
                    } else {
                        math::cos(i as f64) * 1e-2
                    }
                })
                .collect();
            for replicates in [0usize, 1, 7, 8, 9, 16, 17, 100] {
                let want: Vec<f64> = (0..replicates as u64)
                    .map(|r| {
                        let mut stream = Stream::seeded(replicate_seed(Seed(3), r));
                        0.25 + rademacher_sum(&psi, &mut stream) / n as f64
                    })
                    .collect();
                let bootstrap = Bootstrap::new(replicates, Seed(3));
                assert_same_on_threads(|| multiplier(0.25, &psi, bootstrap).unwrap());
                let got = multiplier(0.25, &psi, bootstrap).unwrap();
                let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(
                    bits(&got),
                    bits(&want),
                    "n = {n}, replicates = {replicates}"
                );
            }
        }
    }

    #[test]
    fn the_mean_difference_reads_four_totals_per_replicate() {
        let cluster = [3, 3, 8, 8, 1, 1, 5];
        let value = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 9.0];
        let group = [
            Some(true),
            Some(false),
            Some(true),
            Some(false),
            Some(true),
            Some(false),
            None,
        ];
        let got =
            cluster_mean_difference(&cluster, &value, &group, Bootstrap::new(40, Seed(3))).unwrap();
        assert_eq!(got.n, [3, 3]);
        assert_eq!(got.means, [Some(2.0 / 3.0), Some(2.0 / 3.0)]);
        assert_eq!(got.difference.point(), Some(0.0));
        // Clusters 1, 3, 5 and 8 in label order: the first group's sums and
        // counts, then the second's. Cluster 5 holds only the ungrouped row
        // but is drawn.
        let cells: [&[f64]; 4] = [
            &[0.0, 1.0, 0.0, 1.0],
            &[1.0, 1.0, 0.0, 1.0],
            &[1.0, 0.0, 0.0, 1.0],
            &[1.0, 1.0, 0.0, 1.0],
        ];
        let totals = cluster_totals(&cells, Bootstrap::new(40, Seed(3))).unwrap();
        let expected: Vec<Option<f64>> = totals
            .as_slice()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|t| (t[1] != 0.0 && t[3] != 0.0).then(|| t[0] / t[1] - t[2] / t[3]))
            .collect();
        assert_eq!(got.difference.draws(), expected.as_slice());
    }

    #[test]
    fn an_empty_group_has_no_mean_and_no_difference() {
        let got = cluster_mean_difference(
            &[0, 1],
            &[1.0, 2.0],
            &[Some(true), None],
            Bootstrap::new(5, Seed(1)),
        )
        .unwrap();
        assert_eq!(got.means, [Some(1.0), None]);
        assert_eq!(got.difference.point(), None);
        assert!(got.difference.draws().iter().all(Option::is_none));
        assert!(
            cluster_mean_difference(&[0], &[f64::NAN], &[Some(true)], Bootstrap::new(5, Seed(1)))
                .is_err()
        );
    }

    #[test]
    fn the_weighted_difference_reads_weighted_totals_per_replicate() {
        let cluster = [3, 3, 8, 8, 1, 1, 5];
        let value = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 9.0];
        let weight = [1.0, 0.5, 2.0, 0.25, 1.0, 0.0, 7.0];
        let group = [
            Some(true),
            Some(false),
            Some(true),
            Some(false),
            Some(true),
            Some(false),
            None,
        ];
        let bootstrap = Bootstrap::new(40, Seed(3));
        let got =
            cluster_weighted_mean_difference(&cluster, &value, &weight, &group, bootstrap).unwrap();
        assert_eq!(got.n, [3, 3]);
        assert_eq!(got.means, [Some(3.0 / 4.0), Some(0.25 / 0.75)]);
        assert_eq!(got.difference.point(), Some(3.0 / 4.0 - 0.25 / 0.75));
        // Clusters 1, 3, 5 and 8 in label order.
        let cells: [&[f64]; 4] = [
            &[0.0, 1.0, 0.0, 2.0],
            &[1.0, 1.0, 0.0, 2.0],
            &[0.0, 0.0, 0.0, 0.25],
            &[0.0, 0.5, 0.0, 0.25],
        ];
        let totals = cluster_totals(&cells, bootstrap).unwrap();
        let expected: Vec<Option<f64>> = totals
            .as_slice()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|t| (t[1] > 0.0 && t[3] > 0.0).then(|| t[0] / t[1] - t[2] / t[3]))
            .collect();
        assert_eq!(got.difference.draws(), expected.as_slice());
        let unweighted =
            cluster_weighted_mean_difference(&cluster, &value, &[1.0; 7], &group, bootstrap)
                .unwrap();
        let reference = cluster_mean_difference(&cluster, &value, &group, bootstrap).unwrap();
        assert_eq!(unweighted, reference);
        assert!(
            cluster_weighted_mean_difference(&[0], &[1.0], &[f64::NAN], &[Some(true)], bootstrap)
                .is_err()
        );
    }
}
