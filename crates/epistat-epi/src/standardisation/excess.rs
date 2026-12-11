//! The excess of an exposed group over its standardised comparators, split by
//! a level of the exposed, with each level's share of the excess and of the
//! cases, under a pairs cluster bootstrap.
//!
//! # Algorithm
//!
//! Persons $i$ are exposed ($E$) or comparators ($C$), belong to a stratum
//! $s_i$ and a cluster, and have an outcome $y_i$, such as 0 or 1 for an
//! event. A comparator carries a weight $w_i$, as
//! [`standardisation_weights`](super::standardisation_weights) gives it, so
//! that the weighted comparators have the exposed group's mix over the
//! strata. An exposed person may hold a level $l$, and
//!
//! $$
//! p(l \mid s) = n_{E,l}(s) / n_E(s)
//! $$
//!
//! is the share of the exposed of stratum $s$ at level $l$, every exposed
//! person counted in $n_E(s)$ whether or not it holds a level. The excess of
//! all the exposed, and of the exposed at level $l$, are
//!
//! $$
//! X = \sum_{i \in E} y_i - \sum_{i \in C} w_i y_i, \qquad
//! X_l = \sum_{i \in E_l} y_i - \sum_{i \in C} w_i y_i\thinspace p(l \mid s_i),
//! $$
//!
//! so a level's comparators are all the comparators, weighted to the level's
//! share of each stratum, and the excesses of the levels add up to $X$ when
//! every exposed person holds a level. The cases are $K = \sum_{i \in E} y_i$
//! and $K_l = \sum_{i \in E_l} y_i$, and a level's shares are $X_l / X$ and
//! $K_l / Y$, with $Y = \sum_i y_i$ the outcome over everyone, unweighted.
//!
//! A comparator's term is formed as $(-w_i\thinspace y_i)\thinspace p(l \mid s_i)$.
//! Each point is the correctly rounded sum of its terms
//! (`epistat_stats::sum::exact`). Replicate $r$ draws the clusters with
//! replacement as `epistat_inference::bootstrap::cluster_totals` does and
//! totals the clusters' correctly rounded sums of the same terms, so every
//! estimate of a call reads the same draw. A share is undefined in a
//! replicate where its denominator is exactly zero, and the share of the
//! excess of all the exposed is undefined.
//!
//! # Example
//!
//! ```
//! use epistat_core::{Bootstrap, CaseWeights, Seed};
//! use epistat_epi::standardisation::{ExcessRows, standardised_excess};
//!
//! // One stratum: two exposed, at levels 0 and 1, and two comparators of
//! // weight 1.
//! let rows = ExcessRows {
//!     outcome: &[1.0, 1.0, 1.0, 0.0],
//!     weight: CaseWeights::new(&[1.0, 1.0, 1.0, 1.0])?,
//!     exposed: &[true, true, false, false],
//!     level: &[Some(0), Some(1), None, None],
//!     stratum: &[0, 0, 0, 0],
//!     n_strata: 1,
//!     cluster: &[0, 1, 2, 3],
//! };
//! let (all, levels) = standardised_excess(&rows, &[0, 1], Bootstrap::new(0, Seed(1)))?;
//! assert_eq!(all.excess.point(), Some(1.0));
//! assert_eq!(levels[0].excess.point(), Some(0.5));
//! assert_eq!(levels[0].share_of_excess.point(), Some(0.5));
//! assert_eq!(levels[1].share_of_cases.point(), Some(1.0 / 3.0));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use epistat_core::{Bootstrap, CaseWeights, InputError, check};
use epistat_inference::bootstrap::{Replicated, cluster_totals};
use epistat_stats::sum::{Exact, exact, exact_by_group};

use crate::Error;

/// The persons of [`standardised_excess`], one value per person in each
/// column.
#[derive(Clone, Copy, Debug)]
pub struct ExcessRows<'a> {
    /// The outcome.
    pub outcome: &'a [f64],
    /// The weight of a comparator, such as its standardisation weight; the
    /// weight of an exposed person is not read.
    pub weight: CaseWeights<'a>,
    /// Whether the person is exposed.
    pub exposed: &'a [bool],
    /// The level of an exposed person, `None` for one in no level. The value
    /// of a comparator is not read.
    pub level: &'a [Option<u32>],
    /// The stratum code, below `n_strata`.
    pub stratum: &'a [u32],
    /// The number of strata.
    pub n_strata: usize,
    /// The cluster code, numbered in the order the clusters are drawn.
    pub cluster: &'a [u32],
}

/// The excess and the cases of all the exposed or of one level.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct Excess {
    /// The exposed counted: all of them, or those at the level.
    pub n_exposed: usize,
    /// The comparators of positive weight in the estimate.
    pub n_comparator: usize,
    /// The outcome summed, unweighted, over the exposed counted and over the
    /// comparators counted.
    pub events: [f64; 2],
    /// $X$ or $X_l$.
    pub excess: Replicated,
    /// $K$ or $K_l$.
    pub cases: Replicated,
    /// $X_l / X$, undefined for all the exposed.
    pub share_of_excess: Replicated,
    /// $K_l / Y$, or $K / Y$ for all the exposed.
    pub share_of_cases: Replicated,
}

/// The excess of all the exposed and of each of `levels`, with the cases and
/// both shares, under `bootstrap` (module documentation). Returns all the
/// exposed, then one result per level in the order given. A level no exposed
/// person holds has an excess and cases of 0.
///
/// # Errors
///
/// [`InputError::Empty`] for no persons, [`InputError::Length`] when a column
/// differs in length from `outcome`, [`InputError::NotFinite`] for an outcome
/// that is not finite, and [`InputError::Domain`] for a stratum code of
/// `n_strata` or more.
pub fn standardised_excess(
    rows: &ExcessRows<'_>,
    levels: &[u32],
    bootstrap: Bootstrap,
) -> Result<(Excess, Vec<Excess>), Error> {
    let n = rows.outcome.len();
    check::non_empty("outcome", n)?;
    rows.weight.check_rows(n)?;
    check::same_length("exposed", n, rows.exposed.len())?;
    check::same_length("level", n, rows.level.len())?;
    check::same_length("stratum", n, rows.stratum.len())?;
    check::same_length("cluster", n, rows.cluster.len())?;
    check::finite("outcome", rows.outcome)?;
    if let Some(row) = rows
        .stratum
        .iter()
        .position(|&s| s as usize >= rows.n_strata)
    {
        return Err(InputError::Domain {
            what: "stratum",
            value: f64::from(rows.stratum[row]),
            domain: "the codes below n_strata",
            row: Some(row),
        }
        .into());
    }

    let shares = level_shares(rows, levels);
    let scopes: Vec<Option<usize>> = std::iter::once(None)
        .chain((0..levels.len()).map(Some))
        .collect();
    let in_scope = |i: usize, scope: Option<usize>| {
        rows.exposed[i] && scope.is_none_or(|k| rows.level[i] == Some(levels[k]))
    };
    let factor = |i: usize, scope: Option<usize>| {
        scope.map_or(1.0, |k| shares[rows.stratum[i] as usize * levels.len() + k])
    };
    let excess_term = |i: usize, scope: Option<usize>| -> f64 {
        if rows.exposed[i] {
            if in_scope(i, scope) {
                rows.outcome[i]
            } else {
                0.0
            }
        } else {
            -rows.weight[i] * rows.outcome[i] * factor(i, scope)
        }
    };
    let cases_term = |i: usize, scope: Option<usize>| {
        if in_scope(i, scope) {
            rows.outcome[i]
        } else {
            0.0
        }
    };

    // Per cluster: everyone's outcome, then each scope's excess and cases.
    let width = 1 + 2 * scopes.len();
    let n_clusters = rows.cluster.iter().max().map_or(0, |&m| m as usize + 1);
    let sums = exact_by_group(rows.cluster, n_clusters, width, |i, out| {
        out[0] = rows.outcome[i];
        for (k, &scope) in scopes.iter().enumerate() {
            out[1 + 2 * k] = excess_term(i, scope);
            out[2 + 2 * k] = cases_term(i, scope);
        }
    })
    .map_err(|error| match error {
        epistat_stats::Error::Input(input) => Error::Input(input),
        _ => Error::Invalid {
            what: "cluster",
            rule: "the cluster sums of the terms must be finite",
        },
    })?;
    let views: Vec<&[f64]> = sums.iter().map(Vec::as_slice).collect();
    let totals = cluster_totals(&views, bootstrap).map_err(inference_error)?;
    let draws = |column: usize| -> Vec<Option<f64>> {
        totals
            .as_slice()
            .chunks(width)
            .map(|row| Some(row[column]))
            .collect()
    };

    let everyone = Replicated::new(Some(exact(rows.outcome.iter().copied())), draws(0));
    let mut results = Vec::with_capacity(scopes.len());
    for (k, &scope) in scopes.iter().enumerate() {
        let excess = Replicated::new(
            Some(exact((0..n).map(|i| excess_term(i, scope)))),
            draws(1 + 2 * k),
        );
        let cases = Replicated::new(
            Some(exact((0..n).map(|i| cases_term(i, scope)))),
            draws(2 + 2 * k),
        );
        let comparators: Vec<usize> = (0..n)
            .filter(|&i| !rows.exposed[i] && rows.weight[i] * factor(i, scope) > 0.0)
            .collect();
        let exposed: Vec<usize> = (0..n).filter(|&i| in_scope(i, scope)).collect();
        results.push(Excess {
            n_exposed: exposed.len(),
            n_comparator: comparators.len(),
            events: [
                exact(exposed.iter().map(|&i| rows.outcome[i])),
                exact(comparators.iter().map(|&i| rows.outcome[i])),
            ],
            share_of_cases: cases.share(&everyone).map_err(inference_error)?,
            share_of_excess: Replicated::undefined(),
            excess,
            cases,
        });
    }
    let all = results.remove(0);
    for result in &mut results {
        result.share_of_excess = result.excess.share(&all.excess).map_err(inference_error)?;
    }
    Ok((all, results))
}

/// $p(l \mid s)$ for each stratum and each of `levels`, at
/// `s * levels.len() + k`: the exposed of the stratum at the level over all
/// the exposed of the stratum, 0 for a stratum without exposed.
fn level_shares(rows: &ExcessRows<'_>, levels: &[u32]) -> Vec<f64> {
    let width = levels.len();
    let mut at_level = vec![Exact::new(); rows.n_strata * width];
    let mut in_stratum = vec![Exact::new(); rows.n_strata];
    for (i, &s) in rows.stratum.iter().enumerate() {
        if !rows.exposed[i] {
            continue;
        }
        in_stratum[s as usize].add(1.0);
        if let Some(k) = rows.level[i].and_then(|l| levels.iter().position(|&c| c == l)) {
            at_level[s as usize * width + k].add(1.0);
        }
    }
    at_level
        .iter()
        .enumerate()
        .map(|(cell, count)| {
            let total = in_stratum[cell / width].value();
            if total > 0.0 {
                count.value() / total
            } else {
                0.0
            }
        })
        .collect()
}

/// An error of the cluster bootstrap or of a share, as the crate's.
fn inference_error(error: epistat_inference::Error) -> Error {
    match error {
        epistat_inference::Error::Input(input) => Error::Input(input),
        _ => Error::Invalid {
            what: "the bootstrap of the excess",
            rule: "the draws of every estimate must match",
        },
    }
}

#[cfg(test)]
mod tests {
    use epistat_core::{Bootstrap, CaseWeights, Seed};

    use super::{ExcessRows, standardised_excess};

    fn rows<'a>(outcome: &'a [f64], weight: &'a [f64]) -> ExcessRows<'a> {
        // Stratum 0: exposed at levels 0, 0 and 1, two comparators.
        // Stratum 1: one exposed at level 1, one in no level, one comparator.
        ExcessRows {
            outcome,
            weight: CaseWeights::new(weight).unwrap(),
            exposed: &[true, true, true, false, false, true, true, false],
            level: &[Some(0), Some(0), Some(1), None, None, Some(1), None, None],
            stratum: &[0, 0, 0, 0, 0, 1, 1, 1],
            n_strata: 2,
            cluster: &[0, 1, 2, 3, 4, 5, 6, 7],
        }
    }

    #[test]
    fn a_level_takes_the_comparators_at_its_share_of_each_stratum() {
        let outcome = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0];
        let weight = [1.0, 1.0, 1.0, 1.5, 1.5, 1.0, 1.0, 2.0];
        let (all, levels) = standardised_excess(
            &rows(&outcome, &weight),
            &[0, 1],
            Bootstrap::new(0, Seed(1)),
        )
        .unwrap();
        // X = 3 - (1.5 + 2) = -0.5.
        assert_eq!(all.excess.point(), Some(-0.5));
        assert_eq!(all.cases.point(), Some(3.0));
        assert_eq!(all.n_exposed, 5);
        assert_eq!(all.n_comparator, 3);
        assert_eq!(all.events, [3.0, 2.0]);
        // Level 0 holds 2 of the 3 exposed of stratum 0 and none of stratum 1.
        assert_eq!(levels[0].excess.point(), Some(1.0 - 1.5 * (2.0 / 3.0)));
        assert_eq!(levels[0].n_comparator, 2);
        // Level 1 holds 1 of 3 in stratum 0 and 1 of 2 in stratum 1.
        let x1 = 2.0 - (1.5 / 3.0 + 2.0 / 2.0);
        assert_eq!(levels[1].excess.point(), Some(x1));
        assert_eq!(levels[1].share_of_excess.point(), Some(x1 / -0.5));
        assert_eq!(levels[1].share_of_cases.point(), Some(2.0 / 5.0));
        assert_eq!(all.share_of_excess.point(), None);
    }

    #[test]
    fn the_levels_add_up_to_the_whole_in_every_draw() {
        let outcome = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0];
        let weight = [1.0, 1.0, 1.0, 1.5, 1.5, 1.0, 1.0, 2.0];
        let mut every = rows(&outcome, &weight);
        // The exposed person in no level takes level 1.
        every.level = &[
            Some(0),
            Some(0),
            Some(1),
            None,
            None,
            Some(1),
            Some(1),
            None,
        ];
        let (all, levels) =
            standardised_excess(&every, &[0, 1], Bootstrap::new(50, Seed(7))).unwrap();
        assert_eq!(all.excess.draws().len(), 50);
        for r in 0..50 {
            let whole = all.excess.draws()[r].unwrap();
            let parts = levels[0].excess.draws()[r].unwrap() + levels[1].excess.draws()[r].unwrap();
            assert!(
                (parts - whole).abs() <= 1e-12 * whole.abs().max(1.0),
                "{r}: {parts} {whole}"
            );
        }
    }

    #[test]
    fn bad_input_is_refused() {
        let outcome = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0];
        let weight = [1.0; 8];
        let none = Bootstrap::new(0, Seed(1));
        let mut bad = rows(&outcome, &weight);
        bad.n_strata = 1;
        assert!(standardised_excess(&bad, &[0], none).is_err());
        let nan = [f64::NAN, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0];
        assert!(standardised_excess(&rows(&nan, &weight), &[0], none).is_err());
        let short = [1.0];
        assert!(standardised_excess(&rows(&short, &weight), &[0], none).is_err());
    }
}
