//! The folds of cross-validation and cross-fitting.
//!
//! [`assign_folds`] divides `n` rows into `count` folds from a seed. The
//! units that are dealt are the rows, or with clusters the distinct clusters,
//! so that the rows of a cluster share a fold. With strata, the units of each
//! stratum are dealt in turn, so that each fold holds its share of each
//! stratum.
//!
//! # Algorithm
//!
//! The clusters are numbered in increasing order of their labels, and a unit's
//! stratum is the largest stratum label among its rows. The units are put in
//! increasing order of stratum and, within a stratum, of unit number. One
//! stream seeded with `seed` then shuffles each stratum's units in place
//! ([`Stream::shuffle`]), the strata in increasing order of their labels, and
//! the units are dealt to the folds in turn in the resulting order:
//!
//! ```text
//! order    = shuffle(units of stratum s_1) ++ shuffle(units of stratum s_2) ++ ...
//! position = the index of a unit in order, from 0
//! fold     = position mod count
//! round    = floor(position / count)
//! ```
//!
//! The dealing carries on from one stratum into the next rather than starting
//! again at fold 0, so the fold sizes, counted in units, differ by at most one,
//! and within each stratum they differ by at most one too. Every fold holds at
//! least one unit, and a stratum of at least `count` units has a unit in every
//! fold. The round of a unit is the pass of the deal it was dealt in; a caller
//! that splits each fold's complement in two, alternating, can take the parity
//! of the round.
//!
//! The draw depends only on `n`, `count`, the seed, and the strata and
//! clusters, and uses one stream, so it does not depend on the number of
//! threads.

use epistat_core::{Extensible, InputError, Seed, check};

use crate::Stream;

/// What [`assign_folds`] deals besides the count and the seed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FoldOptions<'a> {
    /// The stratum of each row, any label. Each stratum is dealt to the
    /// folds in turn. A cluster's stratum is the largest label among its
    /// rows. `None` puts every unit in one stratum.
    pub strata: Option<&'a [u32]>,
    /// The cluster of each row, any label. The rows of a cluster share a
    /// fold. `None` deals the rows one by one.
    pub clusters: Option<&'a [u32]>,
    #[doc(hidden)]
    pub _extensible: Extensible,
}

/// The fold of each row, from [`assign_folds`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FoldAssignment {
    /// The fold of each row, from 0 to `count - 1`.
    pub fold: Vec<usize>,
    /// The pass of the deal in which each row's unit was dealt, from 0.
    pub round: Vec<usize>,
    /// The number of folds. Every fold holds at least one row.
    pub count: usize,
}

impl FoldAssignment {
    /// The rows of each fold, in increasing order.
    #[must_use]
    pub fn rows(&self) -> Vec<Vec<usize>> {
        let mut rows = vec![Vec::new(); self.count];
        for (row, &fold) in self.fold.iter().enumerate() {
            rows[fold].push(row);
        }
        rows
    }
}

/// The fold, from 0 to `count - 1`, of each of `n` rows, drawn from `seed`.
/// The [module documentation](crate::folds) gives the draw and what it guarantees.
///
/// ```
/// use epistat_rng::{FoldOptions, Seed, assign_folds};
///
/// let strata: Vec<u32> = (0..10).map(|i| u32::from(i < 4)).collect();
/// let options = FoldOptions { strata: Some(&strata), ..FoldOptions::default() };
/// let folds = assign_folds(10, 2, Seed(5), &options)?;
/// for rows in folds.rows() {
///     assert_eq!(rows.len(), 5);
///     assert_eq!(rows.iter().filter(|&&i| strata[i] == 1).count(), 2);
/// }
/// # Ok::<(), epistat_rng::InputError>(())
/// ```
///
/// # Errors
///
/// [`InputError::Length`] for strata or clusters without one entry per row,
/// and [`InputError::Domain`] for fewer than 2 folds or more folds than
/// units, the rows or the clusters.
pub fn assign_folds(
    n: usize,
    count: usize,
    seed: Seed,
    options: &FoldOptions<'_>,
) -> Result<FoldAssignment, InputError> {
    if let Some(strata) = options.strata {
        check::same_length("strata", n, strata.len())?;
    }
    let (unit, units) = match options.clusters {
        Some(clusters) => {
            check::same_length("clusters", n, clusters.len())?;
            let mut labels = clusters.to_vec();
            labels.sort_unstable();
            labels.dedup();
            let unit = clusters
                .iter()
                .map(|label| labels.binary_search(label).unwrap_or_default())
                .collect();
            (unit, labels.len())
        }
        None => ((0..n).collect::<Vec<usize>>(), n),
    };
    if count < 2 || count > units {
        #[expect(clippy::cast_precision_loss, reason = "a count of folds")]
        let value = count as f64;
        return Err(InputError::Domain {
            what: "folds",
            value,
            domain: "[2, the number of rows or clusters]",
            row: None,
        });
    }
    let mut stratum = vec![0_u32; units];
    if let Some(strata) = options.strata {
        for (&u, &label) in unit.iter().zip(strata) {
            stratum[u] = stratum[u].max(label);
        }
    }
    let mut order: Vec<usize> = (0..units).collect();
    order.sort_by_key(|&u| stratum[u]);
    let mut stream = Stream::seeded(seed.value());
    for members in order.chunk_by_mut(|&a, &b| stratum[a] == stratum[b]) {
        stream.shuffle(members);
    }
    let mut position = vec![0; units];
    for (at, &u) in order.iter().enumerate() {
        position[u] = at;
    }
    Ok(FoldAssignment {
        fold: unit.iter().map(|&u| position[u] % count).collect(),
        round: unit.iter().map(|&u| position[u] / count).collect(),
        count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sizes(folds: &FoldAssignment, keep: impl Fn(usize) -> bool) -> Vec<usize> {
        folds
            .rows()
            .iter()
            .map(|rows| rows.iter().filter(|&&i| keep(i)).count())
            .collect()
    }

    fn spread(sizes: &[usize]) -> usize {
        sizes.iter().max().unwrap() - sizes.iter().min().unwrap()
    }

    #[test]
    fn strata_are_dealt_evenly_across_and_within_folds() {
        let strata: Vec<u32> = (0..103).map(|i| i % 7 % 3).collect();
        let options = FoldOptions {
            strata: Some(&strata),
            ..FoldOptions::default()
        };
        let folds = assign_folds(103, 5, Seed(3), &options).unwrap();
        assert!(spread(&sizes(&folds, |_| true)) <= 1);
        for s in 0..3 {
            assert!(spread(&sizes(&folds, |i| strata[i] == s)) <= 1);
        }
        for (i, &f) in folds.fold.iter().enumerate() {
            assert!(f < 5 && folds.round[i] <= 103 / 5);
        }
    }

    #[test]
    fn clusters_share_a_fold_and_take_the_largest_stratum() {
        let clusters: Vec<u32> = (0..60).map(|i| 100 - i / 3).collect();
        let strata: Vec<u32> = (0..60_usize)
            .map(|i| u32::from(i.is_multiple_of(3) && i < 24))
            .collect();
        let options = FoldOptions {
            strata: Some(&strata),
            clusters: Some(&clusters),
            ..FoldOptions::default()
        };
        let folds = assign_folds(60, 4, Seed(9), &options).unwrap();
        for i in 0..60 {
            assert_eq!(folds.fold[i], folds.fold[3 * (i / 3)]);
            assert_eq!(folds.round[i], folds.round[3 * (i / 3)]);
        }
        // Eight clusters hold a row of stratum 1: two in each fold.
        let first = |i: usize| i.is_multiple_of(3);
        assert_eq!(sizes(&folds, |i| first(i) && i < 24), vec![2; 4]);
        assert_eq!(sizes(&folds, first), vec![5; 4]);
    }

    #[test]
    fn the_draw_shuffles_each_stratum_in_turn_with_one_stream() {
        let strata: Vec<u32> = (0..11).map(|i| [2, 0, 2, 1][i % 4]).collect();
        let options = FoldOptions {
            strata: Some(&strata),
            ..FoldOptions::default()
        };
        let folds = assign_folds(11, 3, Seed(21), &options).unwrap();
        let mut stream = Stream::seeded(21);
        let mut dealt = 0;
        for s in 0..3 {
            let mut members: Vec<usize> = (0..11).filter(|&i| strata[i] == s).collect();
            stream.shuffle(&mut members);
            for i in members {
                assert_eq!(folds.fold[i], dealt % 3);
                assert_eq!(folds.round[i], dealt / 3);
                dealt += 1;
            }
        }
    }

    #[test]
    fn counts_and_lengths_are_checked() {
        let none = FoldOptions::default();
        assert!(assign_folds(5, 1, Seed(1), &none).is_err());
        assert!(assign_folds(5, 6, Seed(1), &none).is_err());
        assert!(assign_folds(5, 5, Seed(1), &none).is_ok());
        let clusters = [1, 1, 2, 2, 2];
        let clustered = FoldOptions {
            clusters: Some(&clusters),
            ..FoldOptions::default()
        };
        assert!(assign_folds(5, 3, Seed(1), &clustered).is_err());
        assert!(assign_folds(4, 2, Seed(1), &clustered).is_err());
        let strata = [0, 1];
        let stratified = FoldOptions {
            strata: Some(&strata),
            ..FoldOptions::default()
        };
        assert!(assign_folds(5, 2, Seed(1), &stratified).is_err());
    }
}
