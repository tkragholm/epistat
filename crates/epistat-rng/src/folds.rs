//! The folds of cross-validation and cross-fitting.
//!
//! [`Folds::assign`] divides `n` rows into `count` folds from a seed. The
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
//! the units are dealt to the folds in turn in the resulting order. With
//! $U_s$ the units of stratum $s$, $s_1 < s_2 < \dots$ the stratum labels,
//! $K$ = `count` and $\pi(u)$ the position of unit $u$, from 0, in the
//! concatenation
//!
//! $$
//! \operatorname{shuffle}(U_{s_1}),\ \operatorname{shuffle}(U_{s_2}),\ \dots,
//! $$
//!
//! the fold of $u$ is $\pi(u) \bmod K$ and its round is
//! $\lfloor \pi(u) / K \rfloor$.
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

use epistat_core::{InputError, Seed, check};

use crate::{Error, Stream};

/// How rows are dealt to the folds of cross-validation or cross-fitting: the
/// number of folds, the seed, and the strata and clusters of the rows.
///
/// ```
/// use epistat_rng::{Folds, Seed};
///
/// let strata: Vec<u32> = (0..10).map(|i| u32::from(i < 4)).collect();
/// let folds = Folds::new(2, Seed(5)).strata(&strata).assign(10)?;
/// for rows in folds.rows() {
///     assert_eq!(rows.len(), 5);
///     assert_eq!(rows.iter().filter(|&&i| strata[i] == 1).count(), 2);
/// }
/// # Ok::<(), epistat_rng::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Folds<'a> {
    count: usize,
    seed: Seed,
    strata: Option<&'a [u32]>,
    cluster: Option<&'a [u32]>,
}

impl<'a> Folds<'a> {
    /// `count` folds drawn from `seed`, with every row its own unit and one
    /// stratum.
    #[must_use]
    pub const fn new(count: usize, seed: Seed) -> Self {
        Self {
            count,
            seed,
            strata: None,
            cluster: None,
        }
    }

    /// The number of folds.
    #[must_use]
    pub const fn count(mut self, count: usize) -> Self {
        self.count = count;
        self
    }

    /// The seed of the one stream the deal draws from.
    #[must_use]
    pub const fn seed(mut self, seed: Seed) -> Self {
        self.seed = seed;
        self
    }

    /// The stratum of each row, any label. Each stratum is dealt to the folds
    /// in turn. A cluster's stratum is the largest label among its rows.
    /// Unset, every unit is in one stratum.
    #[must_use]
    pub const fn strata(mut self, strata: &'a [u32]) -> Self {
        self.strata = Some(strata);
        self
    }

    /// The cluster of each row, any label. The rows of a cluster share a
    /// fold. Unset, the rows are dealt one by one.
    #[must_use]
    pub const fn cluster(mut self, cluster: &'a [u32]) -> Self {
        self.cluster = Some(cluster);
        self
    }

    /// The value of [`count`](Self::count).
    #[must_use]
    pub const fn get_count(&self) -> usize {
        self.count
    }

    /// The value of [`seed`](Self::seed).
    #[must_use]
    pub const fn get_seed(&self) -> Seed {
        self.seed
    }

    /// The value of [`strata`](Self::strata), `None` when unset.
    #[must_use]
    pub const fn get_strata(&self) -> Option<&'a [u32]> {
        self.strata
    }

    /// The value of [`cluster`](Self::cluster), `None` when unset.
    #[must_use]
    pub const fn get_cluster(&self) -> Option<&'a [u32]> {
        self.cluster
    }

    /// The fold, from 0 to `count - 1`, of each of `n` rows. The
    /// [module documentation](crate::folds) gives the draw and what it
    /// guarantees.
    ///
    /// # Errors
    ///
    /// [`InputError::Length`] for strata or clusters without one entry per
    /// row, and [`InputError::Domain`] for fewer than 2 folds or more folds
    /// than units, the rows or the clusters.
    pub fn assign(&self, n: usize) -> Result<FoldAssignment, Error> {
        let count = self.count;
        if let Some(strata) = self.strata {
            check::same_length("strata", n, strata.len())?;
        }
        let (unit, units) = match self.cluster {
            Some(clusters) => {
                check::same_length("cluster", n, clusters.len())?;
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
            }
            .into());
        }
        let mut stratum = vec![0_u32; units];
        if let Some(strata) = self.strata {
            for (&u, &label) in unit.iter().zip(strata) {
                stratum[u] = stratum[u].max(label);
            }
        }
        let mut order: Vec<usize> = (0..units).collect();
        order.sort_by_key(|&u| stratum[u]);
        let mut stream = Stream::seeded(self.seed);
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
}

/// The fold of each row, from [`Folds::assign`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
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
