//! The folds of the cross-validation and of cross-fitting.

use epistat_core::Seed;
use epistat_rng::Stream;

use crate::error::{Error, Result};
use crate::shared::check_len;

/// How the rows are divided into folds.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Folds {
    /// `count` folds drawn from `seed` by [`draw_folds`], stratified as the
    /// method that draws them says.
    Drawn {
        /// The number of folds, at least 2.
        count: usize,
        /// The seed of the draw.
        seed: Seed,
    },
    /// The fold of each row, numbered from 0, as `SuperLearner`'s
    /// `validRows`. Every fold from 0 to the largest needs a row.
    Given(Vec<usize>),
}

impl Folds {
    /// `count` folds drawn from `seed`.
    #[must_use]
    pub const fn drawn(count: usize, seed: Seed) -> Self {
        Self::Drawn { count, seed }
    }

    /// The fold of each of `n` rows and the number of folds.
    pub(crate) fn assign(
        &self,
        n: usize,
        strata: Option<&[bool]>,
        cluster: Option<&[u32]>,
    ) -> Result<(Vec<usize>, usize)> {
        match self {
            Self::Drawn { count, seed } => {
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
/// when any of its rows does.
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
    // The unit of each row, and the stratum of each unit.
    let (unit, units) = match cluster {
        Some(c) => {
            check_len("cluster", c.len(), n)?;
            let mut ids: Vec<u32> = c.to_vec();
            ids.sort_unstable();
            ids.dedup();
            let unit: Vec<usize> = c
                .iter()
                .map(|id| ids.binary_search(id).unwrap_or_default())
                .collect();
            (unit, ids.len())
        }
        None => ((0..n).collect(), n),
    };
    if count < 2 {
        return Err(Error::invalid("folds", "needs at least two folds"));
    }
    if count > units {
        return Err(Error::invalid(
            "folds",
            "outnumber the rows, or the clusters, to divide among them",
        ));
    }
    let mut stratum = vec![false; units];
    if let Some(s) = strata {
        for (i, &flag) in s.iter().enumerate() {
            stratum[unit[i]] |= flag;
        }
    }
    let mut stream = Stream::seeded(seed.value());
    let mut fold_of_unit = vec![0; units];
    let mut dealt = 0;
    for side in [false, true] {
        let mut members: Vec<usize> = (0..units).filter(|&u| stratum[u] == side).collect();
        stream.shuffle(&mut members);
        for u in members {
            fold_of_unit[u] = dealt % count;
            dealt += 1;
        }
    }
    Ok(unit.iter().map(|&u| fold_of_unit[u]).collect())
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
