//! Bootstrap replicates whose draws depend only on the seed and the
//! replicate number.
//!
//! Each function takes a [`Bootstrap`], the number of replicates and a root
//! seed. Replicate `r` draws from the stream seeded with
//! [`replicate_seed`]`(seed, r)`, so a replicate is the same whichever thread
//! computes it and in whatever order. The output is the same on any number
//! of threads.
//!
//! # Method
//!
//! [`multiplier`] is the multiplier bootstrap of an asymptotically linear
//! estimator \[1\], here with Rademacher multipliers \[2\]. Given the estimate
//! and its influence function `psi`, each replicate is
//!
//! ```text
//! estimate + sum_i s_i psi_i / n,      s_i = +1 or -1 with probability 1/2
//! ```
//!
//! The signs come from the bits of `SplitMix64` outputs, 64 per output, lowest
//! bit first, a set bit meaning `+1`. The values are not centred.
//!
//! [`cluster_totals`] is the pairs cluster bootstrap \[3\]\[4\], reduced to what
//! an estimator that is linear in per-cluster totals needs. Each replicate
//! draws `G` of the `G` clusters with replacement. If cluster `g` is drawn
//! `k_g` times, then for each column `v` the replicate total is
//!
//! ```text
//! T = sum_g k_g v_g
//! ```
//!
//! The caller builds a ratio or other statistic from the totals. The counts
//! `k_g` come from `epistat_rng::resample_counts`, which draws each cluster
//! index with the multiply-and-shift mapping of `Stream::below`, so the
//! draws carry its negligible bias. The output holds `replicates * columns`
//! totals, replicate by replicate. All columns use the same counts within a
//! replicate.
//!
//! [`ClusterSums`] is the fractional random weight bootstrap of per-cluster
//! sums: each replicate gives every cluster a Dirichlet weight with mean one
//! rather than a count, and an estimator built from weighted sums over rows,
//! such as a difference of weighted means ([`mean_difference`]), reads the
//! reweighted totals without returning to the rows.
//!
//! [`unit_counts_of`] gives those counts themselves, one replicate at a time,
//! for a bootstrap that draws `n` units with replacement and refits on each
//! replicate: replicate `r` is `resample_counts(n, replicate_seed(seed, r))`.
//! A caller refits replicate by replicate, in parallel if it likes, and
//! never holds the counts of every replicate, which at 999 replicates of
//! 10^7 units would be 40 GB.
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
use epistat_core::{Bootstrap, check};
use epistat_rng::{Stream, rademacher_sum, rademacher_sums, replicate_seed, resample_counts};
use epistat_stats::sum::lanes;
use rayon::prelude::*;

use crate::{Error, check_length, empty};

mod cluster_sums;
pub use cluster_sums::{ClusterSums, mean_difference};

mod replicated;
pub use replicated::{Replicated, p_value};

/// Replicates of a linear estimator under the Rademacher multiplier
/// bootstrap: `estimate + sum(s_i psi_i) / n` with independent signs `s_i`.
/// Replicate `r` draws its signs from `replicate_seed(seed, r)`.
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
                let mut streams: [Stream; LANES] = std::array::from_fn(|l| {
                    Stream::seeded(replicate_seed(seed.value(), first + l as u64))
                });
                let sums = rademacher_sums(psi, &mut streams);
                for (slot, sum) in chunk.iter_mut().zip(sums) {
                    *slot = estimate + sum / n;
                }
            } else {
                for (l, slot) in chunk.iter_mut().enumerate() {
                    let mut stream = Stream::seeded(replicate_seed(seed.value(), first + l as u64));
                    *slot = estimate + rademacher_sum(psi, &mut stream) / n;
                }
            }
        });
    Ok(out)
}

/// Replicates drawn side by side in [`multiplier`].
const LANES: usize = 8;

/// Totals of per-cluster columns under the pairs cluster bootstrap: each
/// replicate draws `G` of the `G` clusters with replacement, and a cluster
/// drawn `k` times contributes `k` times its values. Replicate `r` draws from
/// `replicate_seed(seed, r)`.
///
/// Returns `replicates * columns.len()` totals, replicate by replicate.
///
/// # Errors
///
/// [`InputError::Empty`] for no columns, [`InputError::Length`] when they
/// differ in length, and [`InputError::NotFinite`] for a NaN or infinite
/// value, at its row and column.
pub fn cluster_totals(columns: &[&[f64]], bootstrap: Bootstrap) -> Result<Vec<f64>, Error> {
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
            let counts = resample_counts(clusters, replicate_seed(seed.value(), r as u64));
            for (slot, column) in row.iter_mut().zip(columns) {
                *slot = lanes::sum_map2(&counts, column, |k, v| f64::from(k) * v);
            }
        });
    Ok(totals)
}

/// How often each of `n` units is drawn, with replacement, in replicate
/// `replicate` of `bootstrap`: `n` counts summing to `n`, from
/// `resample_counts(n, replicate_seed(seed, replicate))`.
///
/// The draws depend on the seed and the replicate number only, so replicates
/// may be drawn in any order and on any thread. The function does not check
/// `replicate` against `bootstrap.replicates`; the caller loops over
/// `0..bootstrap.replicates`.
#[must_use]
pub fn unit_counts_of(n: usize, bootstrap: Bootstrap, replicate: usize) -> Vec<u32> {
    resample_counts(n, replicate_seed(bootstrap.seed.value(), replicate as u64))
}

#[cfg(test)]
mod tests {
    use super::*;
    use epistat_core::Seed;
    use epistat_testkit::assert_same_on_threads;

    #[test]
    fn replicates_do_not_depend_on_threads() {
        let psi: Vec<f64> = (0..5_000).map(|i| f64::from(i % 13) - 6.0).collect();
        let columns: Vec<f64> = (0..300).map(|i| f64::from(i % 5)).collect();
        assert_same_on_threads(|| {
            let mut out = multiplier(1.0, &psi, Bootstrap::new(500, Seed(42))).unwrap();
            out.extend(
                cluster_totals(&[&columns, &columns], Bootstrap::new(200, Seed(7))).unwrap(),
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
        for (r, &total) in totals.iter().enumerate() {
            let counts = resample_counts(3, replicate_seed(5, r as u64));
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
                        (i as f64).cos() * 1e-2
                    }
                })
                .collect();
            for replicates in [0usize, 1, 7, 8, 9, 16, 17, 100] {
                let want: Vec<f64> = (0..replicates as u64)
                    .map(|r| {
                        let mut stream = Stream::seeded(replicate_seed(3, r));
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
}
