//! Sensitivity to hidden bias for matched samples: Rosenbaum bounds and
//! E-values.
//!
//! A matched analysis adjusts for the covariates that were matched on. An
//! unmeasured covariate could still change the odds of treatment within a
//! matched set. The functions here show how strong that change would have to
//! be to alter the conclusion. They work on the output of any matching
//! method that gives sets with one treated unit: [`matched_sets`] reads the
//! pairs and sets of [`crate::output::get_matches`], and [`MatchedSet`]s can
//! be built by hand. The numerical work is in
//! [`epistat_epi::rosenbaum`] and [`epistat_epi::evalue`], which are
//! re-exported here.
//!
//! # Bounds
//!
//! [`wilcoxon_bounds`] and [`hodges_lehmann_bounds`] take matched pairs: sets
//! with exactly one control. [`m_statistic_bounds`] takes sets with any number
//! of controls, and sets of different sizes. All of them assume the sets are
//! independent, which a match without replacement gives. A unit in more than
//! one set, as after matching with replacement, is an error.
//!
//! [`binary_bounds`] takes sets whose outcomes are 0 or 1 and gives the
//! bounds of the Mantel-Haenszel test, in pairs the binomial tail of the
//! discordant pairs. [`censored_bounds`] takes [`CensoredSet`]s of times to
//! an event or to censoring and scores them by Gehan's comparison.
//!
//! # Sensitivity values, intervals and amplification
//!
//! [`wilcoxon_sensitivity_value`], [`m_statistic_sensitivity_value`],
//! [`binary_sensitivity_value`] and [`censored_sensitivity_value`] give the
//! `gamma` at which the upper bound of the p-value reaches `alpha`, and
//! [`hodges_lehmann_gamma`] the `gamma` at which the lower bound of the
//! estimate reaches a value. [`m_statistic_interval`] gives the range of
//! point estimates and the confidence interval of the effect under a `gamma`.
//! [`amplify`] turns a `gamma` into the pairs of associations with treatment
//! and outcome it stands for.
//!
//! The `alpha` of a sensitivity value is the significance level of a
//! one-sided test, the p-value bound that counts as a rejection, not the
//! level of an interval, so it is a plain number in `(0, 1)` named as in
//! `rbounds` and `sensitivitymw`. The interval takes a [`Level`].
//!
//! # E-values
//!
//! [`evalues`] takes an effect as an [`Estimate`](epistat_core::Estimate),
//! a ratio on the log scale with its interval or a mean difference with its
//! standard error, and the [`EffectMeasure`] it is. [`evalues_rd`] takes the
//! table of a risk difference. [`bounding_factor`] gives the most a
//! confounder of two given strengths can move a risk ratio, for benchmarks.
//! The E-values for selection bias are in [`epistat_epi::evalue`].
//!
//! # Validation
//!
//! Checked against `rbounds::psens` and `hlsens`, `sensitivitymv::senmv`,
//! `sensitivitymw::senmw` and `EValue::evalues.RR`, `.OR`, `.HR` and `.MD` in
//! `tests/effects/r_sensitivity.rs`, and against `sensitivitymv::amplify` and
//! `separable1v`, `sensitivitymw::senmwCI`, `sensitivity2x2xk::mh` and
//! `mhLS`, the binomial tail and `uniroot` searches for the sensitivity
//! values in `tests/effects/r_rosenbaum_methods.rs`.

use crate::{Error, MatchKind, Matched, Role};
#[cfg(test)]
use std::collections::BTreeMap;

use epistat_core::Level;
pub use epistat_epi::evalue::{
    EValues, EffectMeasure, Outcome, RdEValues, SelectionBias, bounding_factor, evalues, evalues_rd,
};
use epistat_epi::rosenbaum::{self, BinaryStratum};
pub use epistat_epi::rosenbaum::{
    BinaryBounds, BinaryDistribution, Censored, EffectInterval, EventDirection,
    HodgesLehmannBounds, MScore, SetBounds, Sides, WilcoxonBounds, WilcoxonDistribution, amplify,
    sensitivity_value,
};

use crate::effects::UnitData;
#[expect(
    deprecated,
    reason = "the long table of the engine, read by the deprecated matched_sets"
)]
use crate::output::LongMatches;

/// A matched set: the outcome of the treated unit and of its controls.
#[derive(Debug, Clone, PartialEq)]
pub struct MatchedSet {
    /// The outcome of the treated unit.
    pub treated: f64,
    /// The outcomes of the controls, at least one.
    pub controls: Vec<f64>,
}

/// The matched sets of a [`Matched`], with `outcome` the outcome of each
/// row of the data matched, in row order.
///
/// A set of pairs is the focal unit with its controls; a subclass or a
/// stratum is its units of both groups. The treated unit of a set is the
/// one in the treated role, or the case after risk-set matching, so under
/// the ATC a set of one untreated unit has one treated unit only when it
/// was matched 1:1.
///
/// ```
/// use epistat_core::Estimand;
/// use epistat_matching::sensitivity::{self, WilcoxonDistribution};
/// use epistat_matching::treatment::{self, Distance, Mahalanobis, Options};
/// use epistat_matching::TreatmentData;
///
/// let ids = ["a", "b", "c", "d", "e", "f"];
/// let treated = [true, true, true, false, false, false];
/// let age = [30.0, 40.0, 50.0, 31.0, 52.0, 39.0];
/// let y = [5.0, 6.5, 7.0, 4.0, 6.0, 5.5];
/// let data = TreatmentData::builder(&ids, &treated).numeric("age", &age[..]).build()?;
/// let options = Options { distance: Distance::Mahalanobis(Mahalanobis::default()), ..Options::new(Estimand::Att) };
/// let matched = treatment::match_groups(&data, &options)?;
///
/// let sets = sensitivity::matched_sets_from(&matched, &y)?;
/// assert_eq!(sets.len(), 3);
/// let bounds = sensitivity::wilcoxon_bounds(&sets, &[1.0, 2.0], WilcoxonDistribution::Exact)?;
/// assert_eq!(bounds.len(), 2);
/// # Ok::<(), epistat_matching::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::Input`] when `outcome` has another length than the data
/// matched, [`Error::Value`] for an outcome of a matched row that is not
/// finite, [`Error::NotOneTreated`] and [`Error::NoControl`] for a set
/// that is not one treated unit with controls, [`Error::ReusedUnit`] for a
/// row in more than one set, as after matching with replacement, and
/// [`Error::NoSets`].
pub fn matched_sets_from(matched: &Matched, outcome: &[f64]) -> Result<Vec<MatchedSet>, Error> {
    if outcome.len() != matched.n_rows() {
        return Err(Error::length("outcome", matched.n_rows(), outcome.len()));
    }
    let focal_treated = matches!(matched.focal_role(), Role::Treated | Role::Case);
    let groups: Vec<(usize, Vec<u32>, Vec<u32>)> = match matched.kind() {
        MatchKind::Pairs => matched
            .sets()
            .map(|set| (set.set as usize, vec![set.focal], set.controls.to_vec()))
            .collect(),
        _ => matched
            .subclasses()
            .into_iter()
            .map(|subclass| (subclass.set as usize, subclass.focal, subclass.others))
            .collect(),
    };
    let mut used = vec![false; outcome.len()];
    let mut sets = Vec::with_capacity(groups.len());
    for (number, focal, others) in groups {
        if focal.is_empty() && others.is_empty() {
            continue;
        }
        for &row in focal.iter().chain(&others) {
            let row = row as usize;
            if std::mem::replace(&mut used[row], true) {
                return Err(Error::ReusedUnit {
                    id: format!("in row {row}"),
                });
            }
            if !outcome[row].is_finite() {
                return Err(Error::Value {
                    what: "outcome",
                    row,
                });
            }
        }
        let (treated, controls) = if focal_treated {
            (focal, others)
        } else {
            (others, focal)
        };
        if treated.len() != 1 {
            return Err(Error::NotOneTreated {
                set: number,
                treated: treated.len(),
            });
        }
        if controls.is_empty() {
            return Err(Error::NoControl { set: number });
        }
        sets.push(MatchedSet {
            treated: outcome[treated[0] as usize],
            controls: controls.iter().map(|&row| outcome[row as usize]).collect(),
        });
    }
    if sets.is_empty() {
        return Err(Error::NoSets);
    }
    Ok(sets)
}

/// The matched sets of a match in long form, with the outcomes from `units`.
///
/// Each pair number is a set. Rows with no pair number are left out. The
/// treated unit of a set is the one `units` marks as treated, whichever role
/// it has in the match.
///
/// # Errors
///
/// [`Error::UnknownUnit`] for a unit not in `units`, [`Error::NotOneTreated`]
/// and [`Error::NoControl`] for a set that is not one treated unit with
/// controls, [`Error::ReusedUnit`] for a unit that appears in more than one row
/// with a pair number, in one set or in several, and
/// [`Error::NoSets`].
#[doc(hidden)]
#[deprecated(
    since = "0.3.0",
    note = "use matched_sets_from on a Matched; removed in 0.4.0"
)]
#[expect(deprecated, reason = "reads the deprecated long table")]
pub fn matched_sets(long: &LongMatches, units: &UnitData) -> Result<Vec<MatchedSet>, Error> {
    // Each row is read once: its unit's row in `units`, which identifies the
    // unit because `units` has no id twice, marks the unit as used.
    let mut used = vec![false; units.treated_flags().len()];
    let mut rows: Vec<(usize, bool, f64)> = Vec::new();
    for row in 0..long.len() {
        let Some(pair) = long.pair_id[row] else {
            continue;
        };
        let unit = units.row_of(long.id[row])?;
        if std::mem::replace(&mut used[unit], true) {
            return Err(Error::ReusedUnit {
                id: long.id[row].to_string(),
            });
        }
        let (treated, outcome) = units.treatment_and_outcome_at(unit);
        rows.push((pair, treated, outcome));
    }
    if rows.is_empty() {
        return Err(Error::NoSets);
    }
    // Stable, so the rows of a set stay in the order of `long`.
    rows.sort_by_key(|&(pair, _, _)| pair);
    let mut sets = Vec::new();
    for group in rows.chunk_by(|left, right| left.0 == right.0) {
        let pair = group[0].0;
        let treated = group.iter().filter(|row| row.1).collect::<Vec<_>>();
        if treated.len() != 1 {
            return Err(Error::NotOneTreated {
                set: pair,
                treated: treated.len(),
            });
        }
        let controls = group
            .iter()
            .filter(|row| !row.1)
            .map(|row| row.2)
            .collect::<Vec<_>>();
        if controls.is_empty() {
            return Err(Error::NoControl { set: pair });
        }
        sets.push(MatchedSet {
            treated: treated[0].2,
            controls,
        });
    }
    Ok(sets)
}

/// The treated minus control differences of sets that are pairs.
///
/// # Errors
///
/// [`Error::NotAPair`] for a set with other than one control, and
/// [`Error::NoSets`].
pub fn pair_differences(sets: &[MatchedSet]) -> Result<Vec<f64>, Error> {
    if sets.is_empty() {
        return Err(Error::NoSets);
    }
    sets.iter()
        .enumerate()
        .map(|(i, s)| match s.controls.as_slice() {
            [c] => Ok(s.treated - c),
            other => Err(Error::NotAPair {
                set: i + 1,
                controls: other.len(),
            }),
        })
        .collect()
}

/// The bounds of the signed rank test of matched pairs at each `gamma`, as
/// `rbounds::psens`.
///
/// # Errors
///
/// [`Error`].
pub fn wilcoxon_bounds(
    sets: &[MatchedSet],
    gammas: &[f64],
    distribution: WilcoxonDistribution,
) -> Result<Vec<WilcoxonBounds>, Error> {
    let diffs = pair_differences(sets)?;
    gammas
        .iter()
        .map(|&g| {
            epistat_epi::rosenbaum::wilcoxon_bounds(&diffs, g, distribution).map_err(Error::from)
        })
        .collect()
}

/// The bounds of the Hodges-Lehmann estimate of the effect in matched pairs
/// at each `gamma`, as `rbounds::hlsens`.
///
/// # Errors
///
/// [`Error`].
pub fn hodges_lehmann_bounds(
    sets: &[MatchedSet],
    gammas: &[f64],
) -> Result<Vec<HodgesLehmannBounds>, Error> {
    let diffs = pair_differences(sets)?;
    Ok(epistat_epi::rosenbaum::hodges_lehmann_bounds(
        &diffs, gammas,
    )?)
}

/// The bounds of the m-statistic over matched sets with any number of
/// controls at each `gamma`, as `sensitivitymv::senmv`.
///
/// # Errors
///
/// [`Error`].
pub fn m_statistic_bounds(
    sets: &[MatchedSet],
    gammas: &[f64],
    spec: &MScore,
) -> Result<Vec<SetBounds>, Error> {
    let scores = epistat_epi::rosenbaum::m_scores(&raw_sets(sets)?, spec)?;
    gammas
        .iter()
        .map(|&g| epistat_epi::rosenbaum::set_bounds(&scores, g).map_err(Error::from))
        .collect()
}

/// The sensitivity value of the signed rank test of matched pairs: the
/// smallest `gamma` at which the upper bound of [`wilcoxon_bounds`] reaches
/// `alpha`; 1 when it does so without hidden bias. See
/// [`epistat_epi::rosenbaum::sensitivity_value`].
///
/// # Errors
///
/// [`Error`].
pub fn wilcoxon_sensitivity_value(
    sets: &[MatchedSet],
    alpha: f64,
    distribution: WilcoxonDistribution,
) -> Result<f64, Error> {
    let diffs = pair_differences(sets)?;
    Ok(rosenbaum::wilcoxon_sensitivity_value(
        &diffs,
        Level::alpha(alpha)?,
        distribution,
    )?)
}

/// The smallest `gamma` at which the lower bound of the Hodges-Lehmann
/// estimate of matched pairs reaches `tau0`, 0 for no effect; 1 when it is
/// there without hidden bias and infinite when no `gamma` brings it there.
/// See [`epistat_epi::rosenbaum::hodges_lehmann_gamma`].
///
/// # Errors
///
/// [`Error`].
pub fn hodges_lehmann_gamma(sets: &[MatchedSet], tau0: f64) -> Result<f64, Error> {
    let diffs = pair_differences(sets)?;
    Ok(rosenbaum::hodges_lehmann_gamma(&diffs, tau0)?)
}

fn raw_sets(sets: &[MatchedSet]) -> Result<Vec<Vec<f64>>, Error> {
    if sets.is_empty() {
        return Err(Error::NoSets);
    }
    Ok(sets
        .iter()
        .map(|s| {
            let mut v = Vec::with_capacity(1 + s.controls.len());
            v.push(s.treated);
            v.extend_from_slice(&s.controls);
            v
        })
        .collect())
}

/// The sensitivity value of the m-statistic over matched sets: the smallest
/// `gamma` at which the upper bound of [`m_statistic_bounds`] reaches
/// `alpha`. The scores are computed once.
///
/// # Errors
///
/// [`Error`].
pub fn m_statistic_sensitivity_value(
    sets: &[MatchedSet],
    alpha: f64,
    spec: &MScore,
) -> Result<f64, Error> {
    let scores = rosenbaum::m_scores(&raw_sets(sets)?, spec)?;
    Ok(rosenbaum::scores_sensitivity_value(
        &scores,
        Level::alpha(alpha)?,
    )?)
}

/// The range of point estimates and the confidence interval of an additive
/// effect under `gamma` at `level`, from the m-statistic over matched sets,
/// as `sensitivitymw::senmwCI`. See
/// [`epistat_epi::rosenbaum::m_statistic_interval`].
///
/// # Errors
///
/// [`Error`].
pub fn m_statistic_interval(
    sets: &[MatchedSet],
    gamma: f64,
    spec: &MScore,
    level: Level,
    sides: Sides,
) -> Result<EffectInterval, Error> {
    Ok(rosenbaum::m_statistic_interval(
        &raw_sets(sets)?,
        gamma,
        spec,
        level,
        sides,
    )?)
}

/// The strata of matched sets whose outcomes are 0 or 1.
fn binary_strata(sets: &[MatchedSet]) -> Result<Vec<BinaryStratum>, Error> {
    if sets.is_empty() {
        return Err(Error::NoSets);
    }
    #[expect(clippy::float_cmp, reason = "a binary outcome is exactly 0 or 1")]
    let case = |v: f64| -> Result<bool, Error> {
        if v == 0.0 {
            Ok(false)
        } else if v == 1.0 {
            Ok(true)
        } else {
            Err(Error::NotBinary(v))
        }
    };
    sets.iter()
        .map(|s| {
            if s.controls.is_empty() {
                return Err(Error::Epi(epistat_epi::Error::Invalid {
                    what: "matched set",
                    rule: "has fewer than two units",
                }));
            }
            let treated = case(s.treated)?;
            let mut control_cases = 0_u64;
            for &c in &s.controls {
                control_cases += u64::from(case(c)?);
            }
            let controls = s.controls.len() as u64;
            Ok(BinaryStratum {
                treated_cases: u64::from(treated),
                treated_noncases: u64::from(!treated),
                control_cases,
                control_noncases: controls - control_cases,
            })
        })
        .collect()
}

/// The bounds of the one-sided Mantel-Haenszel test over matched sets with a
/// binary outcome, 0 or 1, at each `gamma`, as `sensitivity2x2xk::mh`
/// ([`BinaryDistribution::Exact`]) or `mhLS` ([`BinaryDistribution::Normal`]).
/// In pairs this is the binomial tail of the discordant pairs. See
/// [`epistat_epi::rosenbaum::binary_bounds`].
///
/// # Errors
///
/// [`Error::NotBinary`] for an outcome other than 0 or 1, and
/// [`Error`].
pub fn binary_bounds(
    sets: &[MatchedSet],
    gammas: &[f64],
    distribution: BinaryDistribution,
) -> Result<Vec<BinaryBounds>, Error> {
    let strata = binary_strata(sets)?;
    gammas
        .iter()
        .map(|&g| rosenbaum::binary_bounds(&strata, g, distribution).map_err(Error::from))
        .collect()
}

/// The sensitivity value of the Mantel-Haenszel test over matched sets with
/// a binary outcome.
///
/// # Errors
///
/// As [`binary_bounds`].
pub fn binary_sensitivity_value(
    sets: &[MatchedSet],
    alpha: f64,
    distribution: BinaryDistribution,
) -> Result<f64, Error> {
    let strata = binary_strata(sets)?;
    Ok(rosenbaum::binary_sensitivity_value(
        &strata,
        Level::alpha(alpha)?,
        distribution,
    )?)
}

/// A matched set with a time to an event or to censoring for each unit.
#[derive(Debug, Clone, PartialEq)]
pub struct CensoredSet {
    /// The treated unit.
    pub treated: Censored,
    /// The controls, at least one.
    pub controls: Vec<Censored>,
}

fn gehan(sets: &[CensoredSet], direction: EventDirection) -> Result<Vec<Vec<f64>>, Error> {
    if sets.is_empty() {
        return Err(Error::NoSets);
    }
    let units: Vec<Vec<Censored>> = sets
        .iter()
        .map(|s| {
            let mut v = Vec::with_capacity(1 + s.controls.len());
            v.push(s.treated);
            v.extend_from_slice(&s.controls);
            v
        })
        .collect();
    Ok(rosenbaum::gehan_scores(&units, direction)?)
}

/// The bound of the one-sided test of censored times to an event over
/// matched sets, at each `gamma`: Gehan's scores of
/// [`epistat_epi::rosenbaum::gehan_scores`] summed for the treated units,
/// with the bound of [`epistat_epi::rosenbaum::set_bounds`]. `direction`
/// says whether the test is that the treated have the event earlier or
/// later. The null hypothesis is that the treatment changes neither the
/// times to the event nor the censoring.
///
/// # Errors
///
/// [`Error`].
pub fn censored_bounds(
    sets: &[CensoredSet],
    gammas: &[f64],
    direction: EventDirection,
) -> Result<Vec<SetBounds>, Error> {
    let scores = gehan(sets, direction)?;
    gammas
        .iter()
        .map(|&g| rosenbaum::set_bounds(&scores, g).map_err(Error::from))
        .collect()
}

/// The sensitivity value of the test of [`censored_bounds`].
///
/// # Errors
///
/// [`Error`].
pub fn censored_sensitivity_value(
    sets: &[CensoredSet],
    alpha: f64,
    direction: EventDirection,
) -> Result<f64, Error> {
    let scores = gehan(sets, direction)?;
    Ok(rosenbaum::scores_sensitivity_value(
        &scores,
        Level::alpha(alpha)?,
    )?)
}

#[cfg(test)]
#[expect(
    deprecated,
    reason = "the tests check the deprecated items until they are removed"
)]
mod tests {
    use super::*;
    use crate::UnitRole;
    use crate::test_utils::code;

    fn units() -> UnitData {
        UnitData::new(
            ["a", "b", "c", "d", "e"].map(code).to_vec(),
            vec![true, false, true, false, false],
            vec![5.0, 3.0, 7.0, 4.0, 1.0],
        )
        .unwrap()
    }

    #[test]
    fn sets_are_read_from_the_long_form() {
        let long = LongMatches {
            id: ["a", "b", "c", "d", "e"].map(code).to_vec(),
            role: vec![
                UnitRole::Case,
                UnitRole::Control,
                UnitRole::Case,
                UnitRole::Control,
                UnitRole::Control,
            ],
            pair_id: vec![Some(1), Some(1), Some(2), Some(2), Some(2)],
            weight: vec![1.0, 1.0, 1.0, 0.5, 0.5],
        };
        let sets = matched_sets(&long, &units()).unwrap();
        assert_eq!(sets.len(), 2);
        assert_eq!(sets[0].controls, vec![3.0]);
        assert_eq!(sets[1].controls, vec![4.0, 1.0]);
        assert_eq!(
            pair_differences(&sets),
            Err(Error::NotAPair {
                set: 2,
                controls: 2
            })
        );
    }

    #[test]
    fn a_set_without_one_treated_unit_is_an_error() {
        let long = LongMatches {
            id: ["b", "d"].map(code).to_vec(),
            role: vec![UnitRole::Case, UnitRole::Control],
            pair_id: vec![Some(1), Some(1)],
            weight: vec![1.0, 1.0],
        };
        assert_eq!(
            matched_sets(&long, &units()),
            Err(Error::NotOneTreated { set: 1, treated: 0 })
        );
    }

    #[test]
    fn a_unit_twice_in_one_set_is_an_error() {
        let long = LongMatches {
            id: ["a", "b", "b"].map(code).to_vec(),
            role: vec![UnitRole::Case, UnitRole::Control, UnitRole::Control],
            pair_id: vec![Some(1), Some(1), Some(1)],
            weight: vec![1.0, 0.5, 0.5],
        };
        assert_eq!(
            matched_sets(&long, &units()),
            Err(Error::ReusedUnit {
                id: code("b").to_string()
            })
        );
    }
    fn matched_sets_by_map(long: &LongMatches, units: &UnitData) -> Result<Vec<MatchedSet>, Error> {
        let mut by_pair: BTreeMap<usize, (Vec<f64>, Vec<f64>)> = BTreeMap::new();
        let mut set_of: BTreeMap<u32, usize> = BTreeMap::new();
        for row in 0..long.len() {
            let Some(pair) = long.pair_id[row] else {
                continue;
            };
            let id = long.id[row];
            if set_of.insert(id, pair).is_some() {
                return Err(Error::ReusedUnit { id: id.to_string() });
            }
            let (treated, outcome) = units.treatment_and_outcome(long.id[row])?;
            let entry = by_pair.entry(pair).or_default();
            if treated {
                entry.0.push(outcome);
            } else {
                entry.1.push(outcome);
            }
        }
        if by_pair.is_empty() {
            return Err(Error::NoSets);
        }
        by_pair
            .into_iter()
            .map(|(pair, (treated, controls))| {
                if treated.len() != 1 {
                    return Err(Error::NotOneTreated {
                        set: pair,
                        treated: treated.len(),
                    });
                }
                if controls.is_empty() {
                    return Err(Error::NoControl { set: pair });
                }
                Ok(MatchedSet {
                    treated: treated[0],
                    controls,
                })
            })
            .collect()
    }

    /// The sets equal those of the reference that keeps the units in a map and
    /// the pairs in a tree, and so do the errors, on rows with unused pair
    /// numbers, rows without a pair, a unit used twice, a set with two treated
    /// units and a set with no control.
    #[test]
    fn matched_sets_equal_the_reference() {
        let ids: Vec<u32> = (0..12).map(|i| code(&format!("u{i}"))).collect();
        let treated: Vec<bool> = (0..12).map(|i| i % 3 == 0).collect();
        let outcome: Vec<f64> = (0..12).map(|i| f64::from(i) * 1.5 - 4.0).collect();
        let data = UnitData::new(ids.clone(), treated, outcome).unwrap();
        let row = |id: &str, pair: Option<usize>| (code(id), pair);
        let cases: Vec<Vec<(u32, Option<usize>)>> = vec![
            // Pairs and a set of three, numbered with gaps and out of order.
            vec![
                row("u3", Some(7)),
                row("u4", Some(7)),
                row("u0", Some(2)),
                row("u1", Some(2)),
                row("u2", Some(2)),
                row("u6", Some(9)),
                row("u5", Some(9)),
                row("u7", None),
            ],
            // A unit twice.
            vec![row("u0", Some(1)), row("u1", Some(1)), row("u1", Some(2))],
            // Two treated units in one set.
            vec![row("u0", Some(1)), row("u3", Some(1)), row("u1", Some(1))],
            // No control.
            vec![row("u0", Some(1)), row("u3", Some(2)), row("u4", Some(2))],
            // An unknown unit.
            vec![row("u0", Some(1)), row("zz", Some(1))],
            // An unknown unit twice, then a known one.
            vec![row("zz", Some(1)), row("zz", Some(2))],
            // Nothing in a set.
            vec![row("u0", None)],
        ];
        for rows in cases {
            let long = LongMatches {
                id: rows.iter().map(|r| r.0).collect(),
                role: rows.iter().map(|_| UnitRole::Case).collect(),
                pair_id: rows.iter().map(|r| r.1).collect(),
                weight: rows.iter().map(|_| 1.0).collect(),
            };
            assert_eq!(
                format!("{:?}", matched_sets(&long, &data)),
                format!("{:?}", matched_sets_by_map(&long, &data)),
                "{rows:?}"
            );
        }
    }
}
