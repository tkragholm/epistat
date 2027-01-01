//! Differences between two arms in weighted means, per window of rows and
//! averaged over windows with the shares of a reference mix, under the
//! fractional random weight cluster bootstrap, with every sum correctly
//! rounded.
//!
//! # Algorithm
//!
//! The rows are those of an [`ArmRows`]: a weight $w_i$, a cluster $g(i)$ and
//! an arm, exposed or comparator. A window is a list of rows, for example the
//! exposed people of one diagnosis group and the comparators in the strata
//! they occupy; windows may share rows. Replicate $r$ gives cluster $g$ the
//! weight $u_g$ of `epistat_rng::dirichlet_weights(G, seeds[r])` and row $i$
//! the weight $w_i u_{g(i)}$; the point gives every row its own weight.
//!
//! In window $s$ the mean of each arm $A$ is
//!
//! $$
//! m_A(s) = \frac{S\bigl(\sum_{i \in s \cap A} y_i (w_i u_{g(i)})\bigr)}{S\bigl(\sum_{i \in s \cap A} w_i u_{g(i)}\bigr)},
//! $$
//!
//! where $S$ is the correctly rounded sum of the terms
//! ([`epistat_stats::sum::exact`]), so a mean does not depend on the order of
//! the rows. The product is formed as written, the row's weight first, and
//! rounded once. The window's difference is $D(s) = m_E(s) - m_C(s)$,
//! undefined where an arm has no positive total weight.
//!
//! A [`Mix`] gives each window a share $p_s$ of a reference population, such
//! as the shares of the diagnosis groups among people exposed in childhood,
//! and pools of windows. A pool $P$ is the standardised difference
//!
//! $$
//! D(P) = \frac{\sum_{s \in P^{\ast}} p_s D(s)}{\sum_{s \in P^{\ast}} p_s},
//! $$
//!
//! over the windows $P^{\ast}$ of the pool whose difference is defined at the point
//! and in the replicate, each sum correctly rounded; it is undefined when
//! the shares of $P^{\ast}$ do not sum to a positive number. A window whose
//! difference is undefined at the point takes part in no pool, so a pool
//! averages over the same windows in every replicate in which they are
//! defined. A contrast of two pools is their difference, undefined where
//! either is.
//!
//! This is direct standardisation of a contrast of means to a reference
//! distribution over strata \[1\], with the interval of the fractional random
//! weight (Bayesian) bootstrap over clusters \[2\]\[3\]. The shares of the
//! windows a pool cannot represent are left out and the remaining shares
//! renormalised; the caller reports how much of the reference that is.
//!
//! # Rows that are not used
//!
//! A row whose value is NaN is left out of the window's sums, and so is a row
//! whose weight is NaN, zero or negative. A value or weight that is infinite,
//! or a product of the two that overflows, in a row that is used is refused.
//!
//! # Determinism
//!
//! The sums do not depend on the order of the rows within a window or of the
//! windows within a pool, and each replicate depends on its seed alone, so the result is the
//! same on any number of threads.
//!
//! # References
//!
//! 1. Rothman KJ, Greenland S, Lash TL. Modern epidemiology. 3rd ed.
//!    Philadelphia: Lippincott Williams & Wilkins; 2008. Chapter 4,
//!    standardisation.
//! 2. Rubin DB. The Bayesian bootstrap. Ann Stat. 1981;9(1):130-4.
//! 3. Xu L, Gotwalt C, Hong Y, King CB, Meeker WQ. Applications of the
//!    fractional-random-weight bootstrap. Am Stat. 2020;74(4):345-58.

use epistat_core::{InputError, Seed, check};
use epistat_rng::dirichlet_weights;
use epistat_stats::sum::{Exact, exact};
use rayon::prelude::*;

use super::Replicated;
use super::weighted::ArmRows;
use crate::{Error, check_length};

/// The shares of the windows in a reference mix, the pools of windows they are
/// averaged over, and the contrasts of pairs of pools.
#[derive(Clone, Copy, Debug)]
pub struct Mix<'a> {
    shares: &'a [f64],
    pools: &'a [&'a [usize]],
    contrasts: &'a [(usize, usize)],
}

impl<'a> Mix<'a> {
    /// A mix from the share of each window, the windows of each pool, in the
    /// order their terms are summed, and the pools of each contrast, the
    /// first minus the second.
    ///
    /// # Errors
    ///
    /// [`InputError::NotFinite`] for a share that is not finite and
    /// [`InputError::NotBelow`] for a pool that names a window past the
    /// shares or a contrast that names a pool past the pools.
    pub fn new(
        shares: &'a [f64],
        pools: &'a [&'a [usize]],
        contrasts: &'a [(usize, usize)],
    ) -> Result<Self, Error> {
        check::finite("share", shares)?;
        for pool in pools {
            if let Some(&window) = pool.iter().find(|&&window| window >= shares.len()) {
                return Err(InputError::NotBelow {
                    what: "a window of a pool",
                    value: window as f64,
                    limit: shares.len() as f64,
                }
                .into());
            }
        }
        if let Some(&(a, b)) = contrasts.iter().find(|&&(a, b)| a.max(b) >= pools.len()) {
            return Err(InputError::NotBelow {
                what: "a pool of a contrast",
                value: a.max(b) as f64,
                limit: pools.len() as f64,
            }
            .into());
        }
        Ok(Self {
            shares,
            pools,
            contrasts,
        })
    }
}

/// One window's arm means at the point and its difference with its draws.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct WindowDifference {
    /// The exposed and the comparator mean at the point, `None` for an arm
    /// without positive weight.
    pub means: [Option<f64>; 2],
    /// The exposed mean minus the comparator mean.
    pub difference: Replicated,
}

/// The result of [`mean_differences`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct StandardisedDifferences {
    /// One per window, in the order given.
    pub windows: Vec<WindowDifference>,
    /// The standardised difference of each pool, in the order given.
    pub pools: Vec<Replicated>,
    /// Each contrast of two pools, in the order given.
    pub contrasts: Vec<Replicated>,
}

/// Bootstrap the difference of weighted arm means in each window, its
/// standardised average over each pool of `mix`, and each contrast of two
/// pools. Replicate $r$ draws the cluster weights from `seeds[r]`, once, and
/// every statistic reads them. See the [module documentation](self).
///
/// # Errors
///
/// [`InputError::Length`] when `value` differs in length from the rows or
/// `mix` from the windows, [`InputError::NotBelow`] when a window holds a row
/// past the last, and [`InputError::NotFinite`] for an infinite value or
/// weight, or a product of the two that overflows, in a row that is used.
pub fn mean_differences(
    rows: &ArmRows<'_>,
    value: &[f64],
    windows: &[&[u32]],
    mix: &Mix<'_>,
    seeds: &[Seed],
) -> Result<StandardisedDifferences, Error> {
    check_length("value column", rows.len(), value.len())?;
    check_length("shares", windows.len(), mix.shares.len())?;
    rows.check_windows(windows)?;

    let point = arm_means(rows, value, windows, None, &mut Sums::default())?;
    let differences = |means: &[[Option<f64>; 2]]| -> Vec<Option<f64>> {
        means.iter().map(|&[e, c]| Some(e? - c?)).collect()
    };
    let point_differences = differences(&point);
    let supported: Vec<Vec<usize>> = mix
        .pools
        .iter()
        .map(|pool| {
            pool.iter()
                .copied()
                .filter(|&s| point_differences[s].is_some())
                .collect()
        })
        .collect();
    let pooled = |windows: &[Option<f64>]| -> (Vec<Option<f64>>, Vec<Option<f64>>) {
        let pools: Vec<Option<f64>> = supported
            .iter()
            .map(|members| standardise(members, windows, mix.shares))
            .collect();
        let contrasts = mix
            .contrasts
            .iter()
            .map(|&(a, b)| Some(pools[a]? - pools[b]?))
            .collect();
        (pools, contrasts)
    };

    // Per replicate: the window differences, the pools and the contrasts.
    let replicates: Vec<[Vec<Option<f64>>; 3]> = seeds
        .par_iter()
        .map_init(
            || (Vec::new(), Sums::default()),
            |(weights, sums), &seed| {
                dirichlet_weights(rows.clusters, seed, weights);
                let means = arm_means(rows, value, windows, Some(weights), sums)?;
                let windows = differences(&means);
                let (pools, contrasts) = pooled(&windows);
                Ok([windows, pools, contrasts])
            },
        )
        .collect::<Result<_, Error>>()?;

    let (point_pools, point_contrasts) = pooled(&point_differences);
    let column = |point: Option<f64>, pick: &dyn Fn(usize) -> Option<f64>| {
        Replicated::new(point, (0..replicates.len()).map(pick).collect())
    };
    Ok(StandardisedDifferences {
        windows: (0..windows.len())
            .map(|s| WindowDifference {
                means: point[s],
                difference: column(point_differences[s], &|r| replicates[r][0][s]),
            })
            .collect(),
        pools: (0..mix.pools.len())
            .map(|p| column(point_pools[p], &|r| replicates[r][1][p]))
            .collect(),
        contrasts: (0..mix.contrasts.len())
            .map(|c| column(point_contrasts[c], &|r| replicates[r][2][c]))
            .collect(),
    })
}

/// The running sums of one window, `[arm][numerator, denominator]` with the
/// exposed arm first, kept between windows for their allocations.
type Sums = [[Exact; 2]; 2];

/// The weighted mean of each arm in each window, the rows weighted by
/// `cluster_weights` of their clusters when given.
fn arm_means(
    rows: &ArmRows<'_>,
    value: &[f64],
    windows: &[&[u32]],
    cluster_weights: Option<&[f64]>,
    sums: &mut Sums,
) -> Result<Vec<[Option<f64>; 2]>, Error> {
    windows
        .iter()
        .map(|window| {
            sums.iter_mut().flatten().for_each(Exact::clear);
            for &row in *window {
                let i = row as usize;
                // Written as a positive test, so that a NaN weight is left out.
                let w = rows.weight[i];
                if value[i].is_nan() || w.is_nan() || w <= 0.0 {
                    continue;
                }
                let w = cluster_weights.map_or(w, |u| w * u[rows.cluster[i] as usize]);
                let term = value[i] * w;
                if !term.is_finite() || !w.is_finite() {
                    return Err(InputError::NotFinite {
                        what: "a value times its weight",
                        row: i,
                        column: None,
                    }
                    .into());
                }
                let arm = usize::from(!rows.exposed[i]);
                sums[arm][0].add(term);
                sums[arm][1].add(w);
            }
            let mean = |[numerator, denominator]: &[Exact; 2]| -> Option<f64> {
                let denominator = denominator.value();
                (denominator > 0.0).then(|| numerator.value() / denominator)
            };
            Ok([mean(&sums[0]), mean(&sums[1])])
        })
        .collect()
}

/// The share-weighted mean of the defined differences of `members`.
fn standardise(members: &[usize], differences: &[Option<f64>], shares: &[f64]) -> Option<f64> {
    let usable: Vec<(f64, f64)> = members
        .iter()
        .filter_map(|&s| Some((shares[s], differences[s]?)))
        .collect();
    let weight = exact(usable.iter().map(|&(share, _)| share));
    (weight > 0.0).then(|| exact(usable.iter().map(|&(share, d)| share * d)) / weight)
}

#[cfg(test)]
mod tests {
    use epistat_core::Seed;

    use super::{Mix, mean_differences, standardise};
    use crate::bootstrap::weighted::ArmRows;

    #[test]
    fn the_point_averages_window_differences_with_the_shares() {
        // Window 0: exposed rows 0, 1 (mean 2), comparator row 4 (mean 1).
        // Window 1: exposed row 2 (mean 5), comparators 3 and 4 (mean 2).
        let weight = [1.0, 1.0, 1.0, 1.0, 1.0];
        let cluster = [0, 1, 2, 3, 4];
        let exposed = [true, true, true, false, false];
        let value = [1.0, 3.0, 5.0, 3.0, 1.0];
        let rows = ArmRows::new(&weight, &cluster, &exposed).unwrap();
        let windows: [&[u32]; 2] = [&[0, 1, 4], &[2, 3, 4]];
        let pools: [&[usize]; 2] = [&[0, 1], &[1]];
        let mix = Mix::new(&[0.75, 0.25], &pools, &[(0, 1)]).unwrap();
        let result = mean_differences(&rows, &value, &windows, &mix, &[Seed(1), Seed(2)]).unwrap();
        assert_eq!(result.windows[0].means, [Some(2.0), Some(1.0)]);
        assert_eq!(result.windows[1].difference.point(), Some(3.0));
        assert_eq!(result.pools[0].point(), Some(0.75 * 1.0 + 0.25 * 3.0));
        assert_eq!(result.pools[1].point(), Some(3.0));
        assert_eq!(result.contrasts[0].point(), Some(1.5 - 3.0));
        assert_eq!(result.pools[0].draws().len(), 2);
    }

    #[test]
    fn a_window_without_a_comparator_is_in_no_pool() {
        let weight = [1.0, 1.0, 1.0];
        let cluster = [0, 1, 2];
        let exposed = [true, true, false];
        let value = [1.0, 0.0, 0.0];
        let rows = ArmRows::new(&weight, &cluster, &exposed).unwrap();
        let windows: [&[u32]; 2] = [&[0, 2], &[1]];
        let pools: [&[usize]; 1] = [&[0, 1]];
        let mix = Mix::new(&[0.5, 0.5], &pools, &[]).unwrap();
        let result = mean_differences(&rows, &value, &windows, &mix, &[Seed(7)]).unwrap();
        assert_eq!(result.windows[1].difference.point(), None);
        assert_eq!(result.pools[0].point(), Some(1.0));
    }

    /// A draw can leave a window without a difference, whose share then goes to
    /// the others.
    #[test]
    fn a_window_without_a_difference_gives_its_share_to_the_others() {
        let (differences, shares) = ([Some(2.0), None, Some(9.0)], [0.5, 0.3, 0.2]);
        let found = standardise(&[0, 1, 2], &differences, &shares).unwrap();
        // (0.5 * 2 + 0.2 * 9) / 0.7
        assert!((found - 4.0).abs() < 1e-14, "{found}");
        assert_eq!(standardise(&[1], &differences, &shares), None);
    }

    #[test]
    fn replicates_do_not_depend_on_threads() {
        let n: u32 = 200;
        let weight: Vec<f64> = (0..n).map(|i| 0.25 + f64::from(i % 7) / 3.0).collect();
        let cluster: Vec<u32> = (0..n).map(|i| i / 2).collect();
        let exposed: Vec<bool> = (0..n).map(|i| i % 3 == 0).collect();
        let value: Vec<f64> = (0..n).map(|i| f64::from((i * 13) % 11) / 2.0).collect();
        let rows = ArmRows::new(&weight, &cluster, &exposed).unwrap();
        let first: Vec<u32> = (0..n).filter(|i| i % 2 == 0).collect();
        let second: Vec<u32> = (0..n).filter(|i| i % 5 != 0).collect();
        let windows: [&[u32]; 2] = [&first, &second];
        let pools: [&[usize]; 1] = [&[0, 1]];
        let mix = Mix::new(&[0.3, 0.7], &pools, &[]).unwrap();
        let seeds: Vec<Seed> = (0..50).map(Seed).collect();
        let run = || mean_differences(&rows, &value, &windows, &mix, &seeds).unwrap();
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(run);
        assert_eq!(one, run());
        assert_eq!(one.pools[0].defined().count(), 50);
    }

    #[test]
    fn an_infinite_product_is_refused() {
        let weight = [1.0, f64::INFINITY];
        let rows = ArmRows::new(&weight, &[0, 1], &[true, false]).unwrap();
        let windows: [&[u32]; 1] = [&[0, 1]];
        let mix = Mix::new(&[1.0], &[], &[]).unwrap();
        let err = mean_differences(&rows, &[1.0, 1.0], &windows, &mix, &[]).unwrap_err();
        assert!(matches!(
            err,
            crate::Error::Input(epistat_core::InputError::NotFinite { row: 1, .. })
        ));
    }

    #[test]
    fn refused_input() {
        let pools: [&[usize]; 1] = [&[2]];
        assert!(Mix::new(&[0.5, 0.5], &pools, &[]).is_err());
        assert!(Mix::new(&[0.5, f64::NAN], &[], &[]).is_err());
        assert!(Mix::new(&[0.5], &[], &[(0, 1)]).is_err());
    }
}
