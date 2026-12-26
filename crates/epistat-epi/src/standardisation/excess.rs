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
//!
//! [`StandardisedExcess`] reads the same from the columns of a table by name.

use epistat_core::role::{Nulls, Role, Weights, joint_codes};
use epistat_core::{Bootstrap, CaseWeights, CodeOrder, Col, Column, InputError, Table, check};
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

epistat_core::spec! {
    /// [`standardised_excess`] of the columns of a table, one row per person.
    ///
    /// ```
    /// use epistat_core::{Bootstrap, Seed, Table, Weights};
    /// use epistat_epi::standardisation::StandardisedExcess;
    ///
    /// let people = Table::builder()
    ///     .col("ill", &[true, true, false, false])
    ///     .col("case", &[true, true, true, false])
    ///     .col("weight", &[1.0, 1.0, 1.0, 1.0])
    ///     .col("diagnosis", &[Some("a"), Some("b"), None, None][..])
    ///     .build()?;
    /// let (all, diagnoses) = StandardisedExcess::new("case", ["a", "b"])
    ///     .treated("ill")
    ///     .by("diagnosis")
    ///     .weights(Weights::sampling("weight"))
    ///     .bootstrap(Bootstrap::new(0, Seed(1)))
    ///     .fit(&people)?;
    /// assert_eq!(all.excess.point(), Some(1.0));
    /// assert_eq!(diagnoses[0].share_of_excess.point(), Some(0.5));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct StandardisedExcess {
        required {
            /// The numeric or binary column of the outcome.
            outcome / get_outcome: String as into, r _;
            /// The levels of [`by`](Self::by) that are estimated, in the
            /// order of the results. An exposed person at another level, or
            /// at none, counts among all the exposed alone.
            levels / get_levels: Vec<String> as list, r _;
        }
        maybe {
            /// The binary column of the exposed.
            treated / get_treated: String as into, r _;
            /// The column of the levels, read for the exposed.
            by / get_by: String as into, r _;
            /// The column of the strata the comparators are standardised
            /// within; without it everyone is in one.
            strata / get_strata: String as into, r _;
            /// The weights of the comparators.
            weights / get_weights: Weights as into, r "weights";
            /// The column of the clusters the bootstrap draws; without it
            /// every row is its own.
            cluster / get_cluster: String as into, r "cluster";
            /// The replicates and the seed.
            bootstrap / get_bootstrap: Bootstrap, r _;
        }
    }
}

impl StandardisedExcess {
    /// The excess of all the exposed of `data`, then one result per level;
    /// the clusters are numbered in the natural order of their labels.
    ///
    /// # Errors
    ///
    /// [`InputError::RoleNotSet`] without `treated`, `by`, `weights` or
    /// `bootstrap`, the errors of the role readers for a column that is
    /// missing, of another kind or null, `by` excepted, and those of
    /// [`standardised_excess`].
    pub fn fit(&self, data: &Table<'_>) -> Result<(Excess, Vec<Excess>), Error> {
        let unset = |role| InputError::RoleNotSet { role };
        let treated = self.treated.as_deref().ok_or(unset("treated"))?;
        let by = self.by.as_deref().ok_or(unset("by"))?;
        let weights = self.weights.as_ref().ok_or(unset("weights"))?.read(data)?;
        let bootstrap = self.bootstrap.ok_or(unset("bootstrap"))?;
        let outcome = outcome(&self.outcome, data)?;
        let exposed = Role::new("treated", treated).binary(data)?;
        let level = Role::new("by", by)
            .keep_nulls()
            .code(data, CodeOrder::FirstSeen)?;
        let asked: Vec<Option<u32>> = (0_u32..)
            .map_while(|code| level.label(code))
            .map(|label| {
                let label = label.to_string();
                let at = self.levels.iter().position(|asked| *asked == label)?;
                u32::try_from(at).ok()
            })
            .collect();
        let level: Vec<Option<u32>> = level
            .codes()
            .iter()
            .map(|code| asked[code? as usize])
            .collect();
        let strata = joint_codes("strata", self.strata.as_slice(), data, Nulls::Error)?;
        let strata: Vec<u32> = strata.into_iter().flatten().collect();
        let cluster = clusters(self.cluster.as_deref(), data)?;
        let rows = ExcessRows {
            outcome: outcome.values(),
            weight: weights.case_weights(),
            exposed: exposed.values(),
            level: &level,
            stratum: &strata,
            n_strata: strata.iter().max().map_or(0, |&last| last as usize + 1),
            cluster: &cluster,
        };
        let levels: Vec<u32> = (0_u32..).take(self.levels.len()).collect();
        standardised_excess(&rows, &levels, bootstrap)
    }
}

/// The numbers of the outcome in `column`, a binary one as 0 and 1.
pub(crate) fn outcome<'a>(column: &str, data: &Table<'a>) -> Result<Col<'a, f64>, Error> {
    let role = Role::new("outcome", column);
    Ok(match role.column(data)? {
        Column::Bool(_) => role.binary_f64(data)?,
        _ => role.numeric(data)?,
    })
}

/// The codes of the clusters in the column `cluster` in the natural order of
/// their labels; without a column every row is its own.
pub(crate) fn clusters(cluster: Option<&str>, data: &Table<'_>) -> Result<Vec<u32>, Error> {
    let Some(cluster) = cluster else {
        return Ok((0_u32..).take(data.n_rows()).collect());
    };
    let coded = Role::new("cluster", cluster).code(data, CodeOrder::Natural)?;
    Ok(coded.codes().values().to_vec())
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

    use super::{ExcessRows, StandardisedExcess, standardised_excess};
    use epistat_core::{Table, Weights};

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
    fn a_table_gives_the_excess_of_its_columns() {
        let outcome = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0];
        let weight = [1.0, 1.0, 1.0, 1.5, 1.5, 1.0, 1.0, 2.0];
        let from_rows = standardised_excess(
            &rows(&outcome, &weight),
            &[0, 1],
            Bootstrap::new(30, Seed(7)),
        )
        .unwrap();
        // The level of a comparator is not read, and "c" is not asked for.
        let level = ["a", "a", "b", "a", "a", "b", "c", "b"];
        let data = Table::builder()
            .col("y", outcome.to_vec())
            .col("w", weight.to_vec())
            .col("ill", rows(&outcome, &weight).exposed.to_vec())
            .col("group", level.map(str::to_owned).to_vec())
            .col(
                "place",
                ["x", "x", "x", "x", "x", "y", "y", "y"]
                    .map(str::to_owned)
                    .to_vec(),
            )
            .col("id", vec![10_i64, 11, 12, 13, 14, 15, 16, 17])
            .build()
            .unwrap();
        let spec = StandardisedExcess::new("y", ["a", "b"])
            .treated("ill")
            .by("group")
            .strata("place")
            .weights(Weights::sampling("w"))
            .cluster("id")
            .bootstrap(Bootstrap::new(30, Seed(7)));
        assert_eq!(spec.fit(&data).unwrap(), from_rows);
        assert!(spec.clone().cluster("absent").fit(&data).is_err());
        assert!(StandardisedExcess::new("y", ["a"]).fit(&data).is_err());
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
