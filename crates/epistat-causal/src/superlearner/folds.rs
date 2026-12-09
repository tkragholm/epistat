//! The folds of the cross-validation and of cross-fitting.

use epistat_core::Seed;

use crate::error::{Error, Result};
use crate::shared::check_len;

/// How the rows are divided into folds.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum FoldAssignment {
    /// `count` folds drawn from `seed` by [`draw_folds`], stratified as the
    /// method that draws them says.
    Seeded {
        /// The number of folds, at least 2.
        count: usize,
        /// The seed of the draw.
        seed: Seed,
    },
    /// The fold of each row, numbered from 0, as `SuperLearner`'s
    /// `validRows`. Every fold from 0 to the largest needs a row.
    Given(Vec<usize>),
}

impl FoldAssignment {
    /// `count` folds drawn from `seed`.
    #[must_use]
    pub const fn seeded(count: usize, seed: Seed) -> Self {
        Self::Seeded { count, seed }
    }

    /// The fold of each of `n` rows and the number of folds.
    pub(crate) fn assign(
        &self,
        n: usize,
        strata: Option<&[bool]>,
        cluster: Option<&[u32]>,
    ) -> Result<(Vec<usize>, usize)> {
        match self {
            Self::Seeded { count, seed } => {
                let fold = draw_folds(n, *count, *seed, strata, cluster)?;
                Ok((fold, *count))
            }
            Self::Given(fold) => {
                check_len("folds", fold.len(), n)?;
                let count = check_given(fold)?;
                Ok((fold.clone(), count))
            }
        }
    }
}

/// The number of folds of a given assignment, which needs at least two folds
/// and a row in each.
pub(crate) fn check_given(fold: &[usize]) -> Result<usize> {
    let count = fold.iter().max().map_or(0, |&m| m + 1);
    if count < 2 {
        return Err(Error::invalid("folds", "needs at least two folds"));
    }
    let mut seen = vec![false; count];
    for &f in fold {
        seen[f] = true;
    }
    match seen.iter().position(|&s| !s) {
        Some(f) => Err(Error::invalid_at(
            "fold",
            f,
            "has no rows; the folds are numbered from 0 without gaps",
        )),
        None => Ok(count),
    }
}

/// The fold, from 0 to `count - 1`, of each of `n` rows.
///
/// The units are the rows, or with `cluster` the clusters, so that the rows
/// of a cluster share a fold. Without strata the units are put in a random
/// order from `seed` and dealt to the folds in turn. With `strata`, one flag
/// per row, the units of each stratum are put in a random order and dealt in
/// turn, the rows with `false` first and the dealing carried on into the rows
/// with `true`, so that each fold holds its share of each stratum and the
/// fold sizes differ by at most one. A cluster belongs to the stratum `true`
/// when any of its rows does. This is [`epistat_rng::Folds`] with the flags as
/// strata 0 and 1.
///
/// # Errors
///
/// [`Error::Invalid`] for fewer than 2 folds or more folds than units;
/// [`Error::Input`] for `strata` or `cluster` without one entry per row.
pub fn draw_folds(
    n: usize,
    count: usize,
    seed: Seed,
    strata: Option<&[bool]>,
    cluster: Option<&[u32]>,
) -> Result<Vec<usize>> {
    if let Some(s) = strata {
        check_len("strata", s.len(), n)?;
    }
    if let Some(c) = cluster {
        check_len("cluster", c.len(), n)?;
    }
    let labels: Option<Vec<u32>> = strata.map(|s| s.iter().map(|&b| u32::from(b)).collect());
    let mut folds = epistat_rng::Folds::new(count, seed);
    if let Some(labels) = labels.as_deref() {
        folds = folds.strata(labels);
    }
    if let Some(cluster) = cluster {
        folds = folds.cluster(cluster);
    }
    if count < 2 {
        return Err(Error::invalid("folds", "needs at least two folds"));
    }
    // The lengths are checked, so the count of units is the one refusal left.
    folds.assign(n).map(|folds| folds.fold).map_err(|_| {
        Error::invalid(
            "folds",
            "outnumber the rows, or the clusters, to divide among them",
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strata_and_clusters_are_dealt_evenly() {
        let strata: Vec<bool> = (0..103).map(|i| i % 4 == 0).collect();
        let fold = draw_folds(103, 5, Seed(3), Some(&strata), None).unwrap();
        for f in 0..5 {
            let size = fold.iter().filter(|&&g| g == f).count();
            let events = (0..103).filter(|&i| fold[i] == f && strata[i]).count();
            assert!((20..=21).contains(&size), "{size}");
            assert!((5..=6).contains(&events), "{events}");
        }
        let cluster: Vec<u32> = (0..60).map(|i| i / 3).collect();
        let fold = draw_folds(60, 4, Seed(9), None, Some(&cluster)).unwrap();
        for i in 0..60 {
            assert_eq!(fold[i], fold[3 * (i / 3)]);
        }
        assert!(draw_folds(3, 4, Seed(1), None, None).is_err());
        assert!(check_given(&[0, 2, 2]).is_err());
        assert_eq!(check_given(&[1, 0, 1]).unwrap(), 2);
    }
}
