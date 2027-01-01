//! Direct standardisation of a comparator group, or any other group, to the
//! stratum mix of an exposed group.
//!
//! # Algorithm
//!
//! Persons $i$ belong to a stratum $s$ and are exposed or comparators. Each
//! has a weight $g$, for example the draw of a cluster bootstrap, or 1. The
//! weighted counts of stratum $s$ are
//!
//! $$
//! n_E(s) = \sum_{i \in E,\thinspace s} g_i, \qquad n_C(s) = \sum_{i \in C,\thinspace s} g_i,
//! $$
//!
//! the sums over the exposed $E$ and the comparators $C$ in $s$.
//! [`stratum_counts`] forms them. [`standardisation_weights`] gives an
//! exposed person the weight $g$ and a comparator the weight
//!
//! $$
//! \begin{cases}
//! g\thinspace n_E(s) / n_C(s), & n_C(s) > 0, \cr
//! 0, & \text{otherwise,}
//! \end{cases}
//! $$
//!
//! so that the weighted comparators have the exposed group's distribution over
//! the strata \[1\], \[2\]. The product $g\thinspace n_E(s)$ is formed before the division. A
//! stratum without comparator weight gives its comparators weight 0 and the
//! exposed of that stratum have no counterpart. The result is
//! the weights of the exposed mix, and the comparison of weighted means is
//! the effect of exposure standardised to that mix.
//!
//! # Other groups and mixes
//!
//! [`mix_weights`] gives any group of persons the mix of any reference
//! group. Each person may count towards the reference, and may belong to a
//! group $b$ that is reweighted. With $n_R(s)$ the weighted count of the
//! reference in stratum $s$, $n_b(s)$ that of group $b$, and $N_R$ and $N_b$
//! their totals over the strata, a person of group $b$ in stratum $s$ weighs
//!
//! $$
//! g\thinspace n_R(s) / n_b(s) \quad \text{under } \texttt{Mix::Counts}, \qquad
//! g \frac{n_R(s) / N_R}{n_b(s) / N_b} \quad \text{under } \texttt{Mix::Shares},
//! $$
//!
//! and a person in no group keeps `g`. Under [`Mix::Counts`] each group
//! carries the reference's weighted count in every stratum; under
//! [`Mix::Shares`] it keeps its own total and takes the reference's
//! distribution over the strata. The weight is 0 where $n_b(s)$ is not
//! positive, and under [`Mix::Shares`] also where $N_R$ is not positive.
//! The terms are formed in the order written, $g\thinspace n_R(s)$ first. With the
//! exposed as the reference, these are special cases:
//!
//! - the comparators as one group under [`Mix::Counts`]:
//!   $n_E(s) / n_C(s)$, which is [`standardisation_weights`] to the bit;
//! - the exposed at each level $L$ of a variable as group $L$ under
//!   [`Mix::Counts`]: $n_E(s) / n_{E,L}(s)$, so that every level has the
//!   stratum mix of all the exposed and both arms of a level carry $n_E(s)$
//!   in each stratum it occupies;
//! - the comparators given the mix of the exposed at one level: those
//!   exposed as the reference and the comparators as the group,
//!   $n_{E,L}(s) / n_C(s)$;
//! - groups made alike in a fixed mix: the exposed of each group $B$ as
//!   group $B$ under [`Mix::Shares`], with the levels of the mix as the
//!   strata, so that every group has the distribution over the mix of all
//!   the exposed, $P(s) / P_B(s)$ with $P$ and $P_B$ the shares of the
//!   exposed and of group $B$ in $s$.
//!
//! # Shares of the reference's levels within a stratum
//!
//! [`level_shares`] splits each stratum of the reference by a level, such as
//! a diagnosis group or an age at onset. With $n_R(s, l)$ the weighted count
//! of the reference at level $l$ in stratum $s$ and $n_R(s)$ that over every
//! level, the share is
//!
//! $$
//! p(l \mid s) = n_R(s, l) / n_R(s),
//! $$
//!
//! and 0 where $n_R(s)$ is not positive.
//! A comparator weighted to the exposed of its stratum and multiplied by
//! $p(l \mid s)$ is weighted to the exposed at level $l$. Over the levels the
//! factors add to one, so the comparators of the levels add to those of the
//! whole: the excess of a level is its part of the total excess, and a
//! comparator repeated once per level carries its weight once.
//!
//! # Summation
//!
//! Each count is the correctly rounded sum of its weights
//! ([`epistat_stats::sum::exact`]), so it does not depend on the order of the
//! persons, and a count of integer weights is exact.
//!
//! # Edge cases
//!
//! Columns of different lengths are [`InputError::Length`] and a stratum code
//! of `n_strata` or more is [`InputError::Domain`] at its row. The weights
//! are [`CaseWeights`], checked where they were built, and `None` stands for
//! a weight of 1 for every person. A count beyond the range of `f64` is
//! infinite, and a comparator of that stratum then has weight 0 or NaN.
//!
//! ```
//! use epistat_core::CaseWeights;
//! use epistat_epi::standardisation::{Mix, mix_weights, standardisation_weights};
//!
//! // Stratum 0: one exposed, two comparators; stratum 1: two exposed, one comparator.
//! let stratum = [0, 0, 0, 1, 1, 1];
//! let exposed = [true, false, false, true, true, false];
//! let w = standardisation_weights(&stratum, &exposed, None, 2)?;
//! assert_eq!(w, [1.0, 0.5, 0.5, 1.0, 1.0, 2.0]);
//! let draws = [1.0, 2.0, 0.0, 1.0, 1.0, 1.0];
//! let w = standardisation_weights(&stratum, &exposed, Some(CaseWeights::frequency(&draws)?), 2)?;
//! assert_eq!(w, [1.0, 1.0, 0.0, 1.0, 1.0, 2.0]);
//! assert!(standardisation_weights(&[0, 2], &[true, false], None, 2).is_err());
//!
//! // The exposed at level 0 and at level 1 each given the mix of all the exposed.
//! let stratum = [0, 0, 0, 1, 1, 1];
//! let reference = [true, true, true, true, true, false];
//! let level = [Some(0), Some(1), Some(1), Some(0), Some(1), None];
//! let w = mix_weights(&stratum, &reference, &level, None, 2, Mix::Counts)?;
//! assert_eq!(w, [3.0, 1.5, 1.5, 2.0, 2.0, 1.0]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Agreement with other software
//!
//! With unit weights, the weights of the comparators are those of
//! `MatchIt::matchit(method = "exact", estimand = "ATT")` up to its rescaling
//! of the control weights to sum to the number of matched controls; the tests
//! check them against `MatchIt` and the weighted counts against `tapply` in
//! R.
//!
//! # References
//!
//! 1. Sato T, Matsuyama Y. Marginal structural models as a tool for
//!    standardization. Epidemiology 2003;14:680-686.
//! 2. Rothman KJ, Greenland S, Lash TL. Modern Epidemiology. 3rd ed.
//!    Philadelphia: Lippincott Williams and Wilkins; 2008. Chapter 3.

use std::borrow::Cow;

use epistat_core::{CaseWeights, InputError, check};
use epistat_stats::sum::{Exact, exact};

use crate::Error;

mod excess;

pub use excess::{
    Excess, ExcessRows, LevelExcess, StandardisedExcess, StandardisedExcessFit, standardised_excess,
};
pub(crate) use excess::{Kept, clusters, contrast_clusters, estimate_columns, outcome, shown};

/// The weights of each person, 1 for `None`, after the columns are checked.
fn checked<'a>(
    stratum: &[u32],
    (name, flags): (&'static str, &[bool]),
    weights: Option<CaseWeights<'a>>,
    n_strata: usize,
) -> Result<Cow<'a, [f64]>, Error> {
    check::non_empty("stratum", stratum.len())?;
    check::same_length(name, stratum.len(), flags.len())?;
    let weights = match weights {
        Some(weights) => {
            weights.check_rows(stratum.len())?;
            Cow::Borrowed(weights.as_slice())
        }
        None => Cow::Owned(vec![1.0; stratum.len()]),
    };
    if let Some(row) = stratum.iter().position(|&s| s as usize >= n_strata) {
        return Err(InputError::Domain {
            what: "stratum",
            value: f64::from(stratum[row]),
            domain: "the codes below n_strata",
            row: Some(row),
        }
        .into());
    }
    Ok(weights)
}

/// The weighted counts of the comparators and the exposed in each stratum, as
/// `[comparators, exposed]`, with every weight 1 for `weights = None`.
///
/// # Errors
///
/// [`InputError::Empty`] when there are no persons, [`InputError::Length`]
/// when `exposed` or the weights differ in length from `stratum`, and
/// [`InputError::Domain`] at the first stratum code of `n_strata` or more.
pub fn stratum_counts(
    stratum: &[u32],
    exposed: &[bool],
    weights: Option<CaseWeights<'_>>,
    n_strata: usize,
) -> Result<Vec<[f64; 2]>, Error> {
    let weights = checked(stratum, ("exposed", exposed), weights, n_strata)?;
    Ok(counts(stratum, exposed, &weights, n_strata))
}

fn counts(stratum: &[u32], exposed: &[bool], weights: &[f64], n_strata: usize) -> Vec<[f64; 2]> {
    let mut terms: Vec<[Vec<f64>; 2]> = vec![[Vec::new(), Vec::new()]; n_strata];
    for ((&s, &is_exposed), &g) in stratum.iter().zip(exposed).zip(weights) {
        terms[s as usize][usize::from(is_exposed)].push(g);
    }
    terms
        .into_iter()
        .map(|[c, e]| [exact(c), exact(e)])
        .collect()
}

/// The weight of each person after standardisation to the exposed mix:
/// $g$ for the exposed and $g\thinspace n_E(s) / n_C(s)$ for a comparator, 0 where
/// $n_C(s)$ is not positive, with $g$ 1 for every person for `weights = None`.
///
/// # Errors
///
/// As [`stratum_counts`].
pub fn standardisation_weights(
    stratum: &[u32],
    exposed: &[bool],
    weights: Option<CaseWeights<'_>>,
    n_strata: usize,
) -> Result<Vec<f64>, Error> {
    let weights = checked(stratum, ("exposed", exposed), weights, n_strata)?;
    let counts = counts(stratum, exposed, &weights, n_strata);
    Ok(stratum
        .iter()
        .zip(exposed)
        .zip(weights.iter())
        .map(|((&s, &is_exposed), &g)| {
            let [comparators, exposed_count] = counts[s as usize];
            if is_exposed {
                g
            } else if comparators > 0.0 {
                g * exposed_count / comparators
            } else {
                0.0
            }
        })
        .collect())
}

/// The mix [`mix_weights`] gives each group: the reference's weighted counts
/// or its shares.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mix {
    /// $g\thinspace n_R(s) / n_b(s)$: the group carries the reference's weighted count
    /// in every stratum.
    Counts,
    /// $g\thinspace (n_R(s) / N_R) / (n_b(s) / N_b)$: the group keeps its total and
    /// takes the reference's distribution over the strata.
    Shares,
}

/// The weight of each person after each group is given the stratum mix of
/// the reference (module documentation, "Other groups and mixes").
///
/// `reference` marks the persons counted in the mix and `group` the group a
/// person is reweighted with, `None` for a person who keeps `g`. A person may
/// be both. Group codes need not be contiguous.
///
/// # Errors
///
/// [`InputError::Empty`] when there are no persons, [`InputError::Length`]
/// when `reference`, `group` or the weights differ in length from `stratum`,
/// and [`InputError::Domain`] at the first stratum code of `n_strata` or
/// more.
pub fn mix_weights(
    stratum: &[u32],
    reference: &[bool],
    group: &[Option<u32>],
    weights: Option<CaseWeights<'_>>,
    n_strata: usize,
    mix: Mix,
) -> Result<Vec<f64>, Error> {
    check::same_length("group", stratum.len(), group.len())?;
    let weights = checked(stratum, ("reference", reference), weights, n_strata)?;

    // Dense indices of the group codes present, in code order.
    let mut codes: Vec<u32> = group.iter().flatten().copied().collect();
    codes.sort_unstable();
    codes.dedup();
    let dense = |code: u32| codes.partition_point(|&c| c < code);

    let mut in_reference = vec![Exact::new(); n_strata];
    let mut in_group = vec![Exact::new(); n_strata * codes.len()];
    for (((&s, &is_reference), b), &g) in stratum.iter().zip(reference).zip(group).zip(&*weights) {
        if is_reference {
            in_reference[s as usize].add(g);
        }
        if let Some(b) = b {
            in_group[dense(*b) * n_strata + s as usize].add(g);
        }
    }
    let n_reference: Vec<f64> = in_reference.iter().map(Exact::value).collect();
    let n_group: Vec<f64> = in_group.iter().map(Exact::value).collect();
    let (reference_total, group_totals) = match mix {
        Mix::Counts => (1.0, Vec::new()),
        Mix::Shares => (
            exact(n_reference.iter().copied()),
            n_group
                .chunks(n_strata)
                .map(|c| exact(c.iter().copied()))
                .collect(),
        ),
    };

    Ok(stratum
        .iter()
        .zip(group)
        .zip(weights.iter())
        .map(|((&s, b), &g)| {
            let Some(b) = b else { return g };
            let b = dense(*b);
            let s = s as usize;
            let cell = n_group[b * n_strata + s];
            if cell <= 0.0 {
                return 0.0;
            }
            match mix {
                Mix::Counts => g * n_reference[s] / cell,
                Mix::Shares if reference_total > 0.0 => {
                    g * ((n_reference[s] / reference_total) / (cell / group_totals[b]))
                }
                Mix::Shares => 0.0,
            }
        })
        .collect())
}

/// The shares of [`level_shares`]: the levels present in the reference and,
/// per stratum and level, the share of the stratum's reference weight at that
/// level.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct LevelShares {
    /// The level codes of the reference, sorted.
    pub levels: Vec<u32>,
    /// $p(l \mid s)$ at `s * levels.len() + l`, $l$ the position of the level in
    /// `levels`.
    pub shares: Vec<f64>,
}

impl LevelShares {
    /// The share of `level` in stratum `stratum`: 0 for a level the
    /// reference does not hold, and for a stratum past the last.
    #[must_use]
    pub fn share(&self, stratum: u32, level: u32) -> f64 {
        self.levels
            .binary_search(&level)
            .ok()
            .and_then(|l| self.shares.get(stratum as usize * self.levels.len() + l))
            .copied()
            .unwrap_or(0.0)
    }
}

/// The share of each stratum's reference weight at each level of the
/// reference (module documentation, "Shares of the reference's levels within
/// a stratum").
///
/// A person with `Some(level)` is in the reference; `None` leaves the person
/// out of every count. Level codes need not be contiguous.
///
/// # Errors
///
/// [`InputError::Empty`] when there are no persons, [`InputError::Length`]
/// when `level` or the weights differ in length from `stratum`, and
/// [`InputError::Domain`] at the first stratum code of `n_strata` or more.
pub fn level_shares(
    stratum: &[u32],
    level: &[Option<u32>],
    weights: Option<CaseWeights<'_>>,
    n_strata: usize,
) -> Result<LevelShares, Error> {
    let in_reference: Vec<bool> = level.iter().map(Option::is_some).collect();
    let weights = checked(stratum, ("level", &in_reference), weights, n_strata)?;
    let mut levels: Vec<u32> = level.iter().flatten().copied().collect();
    levels.sort_unstable();
    levels.dedup();
    let width = levels.len();
    let mut at_level = vec![Exact::new(); n_strata * width];
    let mut in_stratum = vec![Exact::new(); n_strata];
    for ((&s, l), &g) in stratum.iter().zip(level).zip(&*weights) {
        let Some(l) = l else { continue };
        let l = levels.partition_point(|&c| c < *l);
        at_level[s as usize * width + l].add(g);
        in_stratum[s as usize].add(g);
    }
    let shares = at_level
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
        .collect();
    Ok(LevelShares { levels, shares })
}

#[cfg(test)]
mod tests {
    use super::*;

    // Stratum 0: two exposed, four comparators. Stratum 1: three exposed,
    // one comparator. Stratum 2: one exposed, no comparator.
    const STRATUM: [u32; 11] = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2];
    const EXPOSED: [bool; 11] = [
        true, true, false, false, false, false, true, true, true, false, true,
    ];

    #[test]
    fn counts_and_weights_follow_the_formula() {
        let ones = [1.0; 11];
        let counts = stratum_counts(&STRATUM, &EXPOSED, None, 3).unwrap();
        assert_eq!(counts, [[4.0, 2.0], [1.0, 3.0], [0.0, 1.0]]);
        let weights = standardisation_weights(&STRATUM, &EXPOSED, None, 3).unwrap();
        assert_eq!(
            weights,
            standardisation_weights(
                &STRATUM,
                &EXPOSED,
                Some(CaseWeights::new(&ones).unwrap()),
                3
            )
            .unwrap()
        );
        let expected: [f64; 11] = [1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 3.0, 1.0];
        assert_eq!(
            weights.iter().map(|w| w.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|w| w.to_bits()).collect::<Vec<_>>()
        );
        // The weighted comparators have the exposed counts in each stratum
        // that has comparators.
        let mut comparators = [0.0; 3];
        for ((&s, &e), &w) in STRATUM.iter().zip(&EXPOSED).zip(&weights) {
            if !e {
                comparators[s as usize] += w;
            }
        }
        assert_eq!(
            comparators.map(f64::to_bits),
            [2.0_f64, 3.0, 0.0].map(f64::to_bits)
        );
    }

    #[test]
    fn weights_multiply_before_the_division() {
        let g = [0.5, 0.25, 3.0, 0.125, 1.5, 2.0, 1.0, 1.0, 1.0, 0.75, 1.0];
        let g = CaseWeights::new(&g).unwrap();
        let counts = stratum_counts(&STRATUM, &EXPOSED, Some(g), 3).unwrap();
        assert_eq!(
            counts[0].map(f64::to_bits),
            [6.625_f64, 0.75].map(f64::to_bits)
        );
        let weights = standardisation_weights(&STRATUM, &EXPOSED, Some(g), 3).unwrap();
        assert_eq!(weights[2].to_bits(), (3.0 * 0.75 / 6.625_f64).to_bits());
    }

    #[test]
    fn no_persons_is_an_error_with_weights_or_without() {
        let none = CaseWeights::new(&[]).unwrap();
        for weights in [None, Some(none)] {
            assert_eq!(
                stratum_counts(&[], &[], weights, 3),
                Err(Error::Input(InputError::Empty { what: "stratum" }))
            );
            assert_eq!(
                standardisation_weights(&[], &[], weights, 3),
                Err(Error::Input(InputError::Empty { what: "stratum" }))
            );
        }
    }

    #[test]
    fn bad_input_is_an_error_that_names_the_row() {
        let ones = [1.0; 11];
        let short = CaseWeights::new(&ones[..10]).unwrap();
        assert!(matches!(
            stratum_counts(&STRATUM, &EXPOSED, Some(short), 3),
            Err(Error::Input(InputError::Length {
                what: "weights",
                ..
            }))
        ));
        assert!(matches!(
            stratum_counts(&STRATUM, &EXPOSED[..10], None, 3),
            Err(Error::Input(InputError::Length {
                what: "exposed",
                ..
            }))
        ));
        assert_eq!(
            standardisation_weights(&STRATUM, &EXPOSED, None, 2),
            Err(Error::Input(InputError::Domain {
                what: "stratum",
                value: 2.0,
                domain: "the codes below n_strata",
                row: Some(10),
            }))
        );
        let mut bad = ones;
        bad[3] = f64::NAN;
        assert!(CaseWeights::new(&bad).is_err());
    }

    /// A generated cohort: strata, an exposed flag, a level for each exposed
    /// person and a weight for each person, some of them 0.
    struct Cohort {
        stratum: Vec<u32>,
        exposed: Vec<bool>,
        level: Vec<Option<u32>>,
        weight: Vec<f64>,
    }

    fn cohort(seed: u64, n: usize, n_strata: u64) -> Cohort {
        let mut r = epistat_testkit::SplitMix64::new(seed);
        let mut cohort = Cohort {
            stratum: Vec::new(),
            exposed: Vec::new(),
            level: Vec::new(),
            weight: Vec::new(),
        };
        for _ in 0..n {
            let exposed = r.below(3) == 0;
            cohort
                .stratum
                .push(u32::try_from(r.below(n_strata)).unwrap());
            cohort.exposed.push(exposed);
            // Sparse level codes, so the dense numbering is exercised.
            cohort
                .level
                .push(exposed.then(|| [7, 2, 1_000_000][usize::try_from(r.below(3)).unwrap()]));
            cohort.weight.push(if r.below(10) == 0 {
                0.0
            } else {
                r.uniform(0.1, 3.0)
            });
        }
        cohort
    }

    fn bits(values: &[f64]) -> Vec<u64> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn comparators_under_counts_are_the_standardisation_weights() {
        for seed in 1..20 {
            let c = cohort(seed, 400, 9);
            let comparators: Vec<Option<u32>> =
                c.exposed.iter().map(|&e| (!e).then_some(0)).collect();
            for weights in [None, Some(CaseWeights::new(&c.weight).unwrap())] {
                let old = standardisation_weights(&c.stratum, &c.exposed, weights, 9).unwrap();
                let new = mix_weights(
                    &c.stratum,
                    &c.exposed,
                    &comparators,
                    weights,
                    9,
                    Mix::Counts,
                )
                .unwrap();
                assert_eq!(bits(&old), bits(&new));
            }
        }
    }

    /// The weighted sums of each (group, stratum) cell and of each stratum's
    /// reference, by an exact sum.
    fn cell_sums(c: &Cohort, w: &[f64], reference: &[bool]) -> (Vec<(u32, u32, f64)>, Vec<f64>) {
        let mut cells = std::collections::BTreeMap::<(u32, u32), Vec<f64>>::new();
        let mut reference_counts = vec![Vec::new(); 9];
        for i in 0..c.stratum.len() {
            if let Some(b) = c.level[i] {
                cells.entry((b, c.stratum[i])).or_default().push(w[i]);
            }
            if reference[i] {
                reference_counts[c.stratum[i] as usize].push(c.weight[i]);
            }
        }
        (
            cells
                .into_iter()
                .map(|((b, s), v)| (b, s, exact(v)))
                .collect(),
            reference_counts.into_iter().map(exact).collect(),
        )
    }

    #[test]
    fn levels_under_counts_carry_the_reference_count_in_each_stratum() {
        for seed in 1..20 {
            let c = cohort(seed, 600, 9);
            let g = CaseWeights::new(&c.weight).unwrap();
            let w = mix_weights(&c.stratum, &c.exposed, &c.level, Some(g), 9, Mix::Counts).unwrap();
            let (cells, reference) = cell_sums(&c, &w, &c.exposed);
            for (_, s, total) in cells {
                let target = reference[s as usize];
                // Each weight g n_R / n_b is within two roundings of its
                // value, so a cell of k such terms totals n_R to within
                // about 2 k ulps; 600 rows bound k.
                let tolerance = 2.0 * 600.0 * f64::EPSILON * target;
                // A cell whose persons all weigh 0 totals 0.
                assert!(total == 0.0 || (total - target).abs() <= tolerance);
            }
            // Persons outside every group keep their weight.
            for i in 0..w.len() {
                if c.level[i].is_none() {
                    assert_eq!(w[i].to_bits(), c.weight[i].to_bits());
                }
            }
        }
    }

    #[test]
    fn groups_under_shares_keep_their_totals_and_take_the_reference_mix() {
        for seed in 1..20 {
            let c = cohort(seed, 600, 9);
            let g = CaseWeights::new(&c.weight).unwrap();
            let w = mix_weights(&c.stratum, &c.exposed, &c.level, Some(g), 9, Mix::Shares).unwrap();
            let (cells, reference) = cell_sums(&c, &w, &c.exposed);
            let reference_total = exact(reference.iter().copied());
            for b in [2, 7, 1_000_000] {
                let in_b = |i: usize| c.level[i] == Some(b);
                let before = exact((0..w.len()).filter(|&i| in_b(i)).map(|i| c.weight[i]));
                // Strata where the group has no weight drop out of its total.
                let covered: f64 = exact(
                    cells
                        .iter()
                        .filter(|&&(cb, _, t)| cb == b && t > 0.0)
                        .map(|&(_, s, _)| reference[s as usize]),
                ) / reference_total;
                let after = exact((0..w.len()).filter(|&i| in_b(i)).map(|i| w[i]));
                let tolerance = 4.0 * 600.0 * f64::EPSILON * before;
                assert!((after - before * covered).abs() <= tolerance);
                for &(_, s, total) in cells.iter().filter(|&&(cb, _, t)| cb == b && t > 0.0) {
                    let share = reference[s as usize] / reference_total;
                    assert!((total / before - share).abs() <= tolerance / before);
                }
            }
        }
    }

    #[test]
    fn weights_follow_the_formulas_in_the_order_written() {
        let stratum = [0, 0, 0, 1, 1, 1, 1];
        let reference = [true, true, false, true, true, true, false];
        let group = [Some(5), Some(9), Some(5), Some(5), Some(9), Some(9), None];
        let g = [0.5, 1.25, 3.0, 0.75, 2.0, 1.5, 4.0];
        let w = mix_weights(
            &stratum,
            &reference,
            &group,
            Some(CaseWeights::new(&g).unwrap()),
            2,
            Mix::Counts,
        )
        .unwrap();
        // n_R = [1.75, 4.25]; group 5: [3.5, 0.75]; group 9: [1.25, 3.5].
        let expected = [
            0.5 * 1.75 / 3.5,
            1.25 * 1.75 / 1.25,
            3.0 * 1.75 / 3.5,
            0.75 * 4.25 / 0.75,
            2.0 * 4.25 / 3.5,
            1.5 * 4.25 / 3.5,
            4.0,
        ];
        assert_eq!(bits(&w), bits(&expected));
        let w = mix_weights(
            &stratum,
            &reference,
            &group,
            Some(CaseWeights::new(&g).unwrap()),
            2,
            Mix::Shares,
        )
        .unwrap();
        // N_R = 6; N_5 = 4.25, N_9 = 4.75.
        let share = |s: f64, cell: f64, total: f64, g: f64| g * ((s / 6.0) / (cell / total));
        let expected = [
            share(1.75, 3.5, 4.25, 0.5),
            share(1.75, 1.25, 4.75, 1.25),
            share(1.75, 3.5, 4.25, 3.0),
            share(4.25, 0.75, 4.25, 0.75),
            share(4.25, 3.5, 4.75, 2.0),
            share(4.25, 3.5, 4.75, 1.5),
            4.0,
        ];
        assert_eq!(bits(&w), bits(&expected));
    }

    #[test]
    fn an_empty_cell_or_an_empty_reference_gives_weight_zero() {
        let stratum = [0, 0, 1, 1];
        let group = [Some(0), Some(0), Some(0), None];
        let g = [0.0, 1.0, 0.0, 2.0];
        let g = Some(CaseWeights::new(&g).unwrap());
        for mix in [Mix::Counts, Mix::Shares] {
            // Stratum 1's group cell has no weight.
            let w = mix_weights(&stratum, &[true; 4], &group, g, 2, mix).unwrap();
            assert_eq!(w[2].to_bits(), 0.0_f64.to_bits());
            // No reference at all.
            let w = mix_weights(&stratum, &[false; 4], &group, g, 2, mix).unwrap();
            assert_eq!(bits(&w), bits(&[0.0, 0.0, 0.0, 2.0]));
        }
    }

    #[test]
    fn bad_mix_input_is_an_error_that_names_the_column() {
        let group = [None; 11];
        assert!(matches!(
            mix_weights(&STRATUM, &EXPOSED, &group[..10], None, 3, Mix::Counts),
            Err(Error::Input(InputError::Length { what: "group", .. }))
        ));
        assert!(matches!(
            mix_weights(&STRATUM, &EXPOSED[..10], &group, None, 3, Mix::Counts),
            Err(Error::Input(InputError::Length {
                what: "reference",
                ..
            }))
        ));
        assert_eq!(
            mix_weights(&[], &[], &[], None, 3, Mix::Shares),
            Err(Error::Input(InputError::Empty { what: "stratum" }))
        );
        assert!(matches!(
            mix_weights(&STRATUM, &EXPOSED, &group, None, 2, Mix::Counts),
            Err(Error::Input(InputError::Domain { row: Some(10), .. }))
        ));
    }

    #[test]
    fn level_shares_split_each_stratum_and_add_to_one() {
        // Stratum 0: exposed at levels 4, 4, 7 and a comparator; stratum 1: one
        // exposed at level 7; stratum 2: comparators only.
        let stratum = [0, 0, 0, 0, 1, 2];
        let level = [Some(4), Some(4), Some(7), None, Some(7), None];
        let shares = level_shares(&stratum, &level, None, 3).unwrap();
        assert_eq!(shares.levels, [4, 7]);
        assert_eq!(shares.share(0, 4), 2.0 / 3.0);
        assert_eq!(shares.share(0, 7), 1.0 / 3.0);
        assert_eq!(shares.share(1, 4), 0.0);
        assert_eq!(shares.share(1, 7), 1.0);
        assert_eq!(shares.share(2, 7), 0.0);
        assert_eq!(shares.share(0, 5), 0.0);
        let weights = [1.0, 3.0, 4.0, 9.0, 1.0, 1.0];
        let weighted = level_shares(
            &stratum,
            &level,
            Some(CaseWeights::new(&weights).unwrap()),
            3,
        )
        .unwrap();
        assert_eq!(weighted.share(0, 4), 0.5);
        assert!(level_shares(&[0, 3], &[Some(1), None], None, 3).is_err());
        assert!(level_shares(&[0], &[Some(1), None], None, 3).is_err());
    }
}
