//! Bridges between [`Matched`] and the engine's [`MatchOutcome`] and weight
//! tables, so that code built on `MatchJob` can move to the door one call at
//! a time.

use std::collections::HashMap;
use std::fmt::Display;

use std::sync::OnceLock;

use epistat_core::Estimand;

use super::{EstimandReport, Matched, MatchedParts, PassSummary, Role, Unmatched, UnmatchedUnit};
use crate::Error;
use crate::matching::{PairWeightRow, PairWeightTable, UnitRole, UnitWeightRow, UnitWeightTable};
use crate::types::{MatchOutcome, MatchedPair};

/// The label of `row` as text, or the error when `labels` is too short.
fn text<L: Display>(labels: &[L], row: u32) -> Result<String, Error> {
    labels
        .get(row as usize)
        .map(ToString::to_string)
        .ok_or(Error::TooFewLabels {
            row,
            labels: labels.len(),
        })
}

impl Matched {
    /// The result of one engine run, such as `MatchJob::new_transition(..).run()`,
    /// with `labels` the ids of the records in the order of the caller's
    /// columns, as text the outcome's ids equal. The focal units are the
    /// cases of the pairs. See [`Self::from_outcomes`].
    ///
    /// ```
    /// use chrono::NaiveDate;
    /// use epistat_matching::{
    ///     BaseRecord, MatchJob, MatchRatio, Matched, Role, RoleTransitionRecord, Seed,
    /// };
    ///
    /// let day = |d| NaiveDate::from_ymd_opt(2010, 1, d).unwrap();
    /// let ids = ["a", "p1", "p2"];
    /// let records: Vec<_> = ids
    ///     .iter()
    ///     .enumerate()
    ///     .map(|(i, id)| {
    ///         let index = (i == 0).then(|| NaiveDate::from_ymd_opt(2012, 6, 1).unwrap());
    ///         RoleTransitionRecord::from_record(BaseRecord::new(*id, day(1 + i as u32)), index)
    ///     })
    ///     .collect();
    /// let outcome = MatchJob::new_transition(&records, Seed(1))
    ///     .with_ratio(MatchRatio::new(2).unwrap())
    ///     .run()?;
    /// let matched = Matched::from_outcome(&outcome, &ids)?;
    /// assert_eq!(matched.n_sets(), 1);
    /// assert_eq!(matched.unit_table().weight, [1.0, 0.5, 0.5]);
    /// assert_eq!(matched.effective_sample_size(Role::Control), Some(2.0));
    /// # Ok::<(), epistat_matching::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`Self::from_outcomes`].
    pub fn from_outcome<L: Ord + Display>(
        outcome: &MatchOutcome,
        labels: &[L],
    ) -> Result<Self, Error> {
        Self::from_outcomes(&[("all", outcome)], labels)
    }

    /// The result of one engine run on records made from the view `data`,
    /// tied to that view so that [`Self::balance`] reads it as it reads a
    /// result of the doors. The ids of the outcome are the view's ids.
    ///
    /// With a [`TreatmentData`](crate::TreatmentData) the focal units are
    /// the treated when the cases of the pairs are treated, and the
    /// untreated when they are not, as under the ATC. With a
    /// [`RiskSetCohort`](crate::RiskSetCohort) they are the cases. A code
    /// base on `MatchJob` builds its records and the view from the same
    /// columns and balances its match without moving to the door.
    ///
    /// ```
    /// use epistat_matching::treatment::{self, Distance, Mahalanobis, Options};
    /// use epistat_matching::{BalanceOptions, Matched, TreatmentData};
    ///
    /// let ids = ["a", "b", "c", "d", "e", "f"];
    /// let treated = [true, true, false, false, false, false];
    /// let age = [30.0, 40.0, 31.0, 52.0, 39.0, 60.0];
    /// let data = TreatmentData::builder(&ids, &treated).numeric("age", &age[..]).build()?;
    /// let options = Options { distance: Distance::Mahalanobis(Mahalanobis::default()), ..Options::default() };
    /// let door = treatment::match_groups(&data, &options)?;
    ///
    /// // The same pairs as an engine outcome, as MatchJob::run returns them.
    /// let outcome = door.to_outcome(0, &ids)?.expect("one pass");
    /// let engine = Matched::from_outcome_on(&outcome, &data)?;
    /// let balance = engine.balance(&data, &BalanceOptions { distance: false, ..BalanceOptions::default() })?;
    /// assert_eq!(balance.rows()[0].after.mean_case, Some(35.0));
    /// # Ok::<(), epistat_matching::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`Self::from_outcome`], and [`Error::DataMismatch`] when the
    /// focal units of the pairs are not all of one treatment and their
    /// controls of the other, or a case of a pair may not be a case of the
    /// risk-set cohort.
    pub fn from_outcome_on(
        outcome: &MatchOutcome,
        data: &impl crate::BalanceInput,
    ) -> Result<Self, Error> {
        let parts = crate::balance::view_parts(data);
        let mut matched = Self::from_outcomes(&[("all", outcome)], &parts.ids)?;
        matched.rank = parts.rank;
        let mismatch = |reason: String| Error::DataMismatch { reason };
        if parts.risk_set {
            if let Some(set) = matched.sets().find(|set| !parts.first[set.focal as usize]) {
                return Err(mismatch(format!(
                    "the case of a pair, row {}, is not a case of the cohort",
                    set.focal
                )));
            }
        } else {
            let focal_treated = matched
                .sets()
                .next()
                .is_none_or(|set| parts.first[set.focal as usize]);
            for set in matched.sets() {
                if parts.first[set.focal as usize] != focal_treated {
                    return Err(mismatch(format!(
                        "the cases of the pairs are of both treatments, row {} among them",
                        set.focal
                    )));
                }
                if let Some(&row) = set
                    .controls
                    .iter()
                    .find(|&&row| parts.first[row as usize] == focal_treated)
                {
                    return Err(mismatch(format!(
                        "row {row}, a control of row {}, has the same treatment",
                        set.focal
                    )));
                }
            }
            let (focal, other) = if focal_treated {
                (Role::Treated, Role::Control)
            } else {
                (Role::Control, Role::Treated)
            };
            matched.focal_role = focal;
            matched.other_role = other;
            matched.n_other = parts
                .first
                .iter()
                .filter(|&&first| first != focal_treated)
                .count();
            for unit in &mut matched.unmatched {
                unit.role = focal;
            }
            let unmatched = matched.unmatched.len() + matched.unlisted;
            let estimand = if focal_treated {
                Estimand::Att
            } else {
                Estimand::Atc
            };
            matched.estimand = EstimandReport::of(estimand, unmatched);
        }
        matched.data_key = Some(parts.key);
        matched.membership = OnceLock::new();
        Ok(matched)
    }

    /// The result of the passes of a cascade run on the engine, each named,
    /// in the order run. Each pass's pairs become sets, one per case, in the
    /// order the cases first appear, with the controls in pair order. The
    /// rows come from `labels`, and their order for the weights' sums is
    /// `L`'s, the order of `String` ids in the engine's weight tables.
    ///
    /// An outcome does not name the cases it left unmatched, apart from
    /// those outside common support, nor its seed: the unmatched cases of
    /// the last pass are counted, not listed ([`Self::unmatched`] lists the
    /// discarded ones), and [`PassSummary::seed`] is `None`. A control in
    /// more than one set is read as matching with replacement.
    ///
    /// # Errors
    ///
    /// [`Error::DuplicateIdRows`] for a label given twice, and
    /// [`Error::UnknownCase`] or [`Error::UnknownControl`] for an id of a
    /// pair, or of a trimmed case, that is not a label.
    pub fn from_outcomes<L: Ord + Display>(
        passes: &[(&str, &MatchOutcome)],
        labels: &[L],
    ) -> Result<Self, Error> {
        let n_rows = labels.len();
        let mut row_of: HashMap<String, u32> = HashMap::with_capacity(n_rows);
        for (row, label) in labels.iter().enumerate() {
            let number = u32::try_from(row).map_err(|_| Error::TooManyUnits)?;
            if let Some(first) = row_of.insert(label.to_string(), number) {
                return Err(Error::DuplicateIdRows {
                    id: label.to_string(),
                    first: first as usize,
                    row,
                });
            }
        }
        let rows = u32::try_from(n_rows).map_err(|_| Error::TooManyUnits)?;
        let mut by_label: Vec<u32> = (0..rows).collect();
        by_label.sort_by(|&left, &right| labels[left as usize].cmp(&labels[right as usize]));
        let mut rank = vec![0_u32; n_rows];
        for (position, &row) in by_label.iter().enumerate() {
            rank[row as usize] = u32::try_from(position).map_err(|_| Error::TooManyUnits)?;
        }

        let mut sets: Vec<(u32, u16, Vec<u32>)> = Vec::new();
        let mut matched = vec![false; n_rows];
        let mut in_sets = vec![0_u32; n_rows];
        let mut discarded: Vec<Option<u16>> = vec![None; n_rows];
        let mut summaries = Vec::with_capacity(passes.len());
        let mut engine = Vec::with_capacity(passes.len());
        for (k, (name, outcome)) in passes.iter().enumerate() {
            let pass = u16::try_from(k).map_err(|_| Error::TooManyUnits)?;
            let mut set_of_case: HashMap<u32, usize> = HashMap::new();
            for pair in &outcome.pairs {
                let case =
                    *row_of
                        .get(pair.case_id.as_str())
                        .ok_or_else(|| Error::UnknownCase {
                            id: pair.case_id.clone(),
                        })?;
                let control =
                    *row_of
                        .get(pair.control_id.as_str())
                        .ok_or_else(|| Error::UnknownControl {
                            id: pair.control_id.clone(),
                        })?;
                let set = *set_of_case.entry(case).or_insert_with(|| {
                    sets.push((case, pass, Vec::new()));
                    sets.len() - 1
                });
                sets[set].2.push(control);
                matched[case as usize] = true;
                in_sets[control as usize] += 1;
            }
            for id in &outcome.diagnostics.common_support_trimmed_ids.cases {
                let row = *row_of
                    .get(id.as_str())
                    .ok_or_else(|| Error::UnknownCase { id: id.clone() })?;
                discarded[row as usize] = Some(pass);
            }
            summaries.push(PassSummary {
                name: (*name).to_string(),
                ran: true,
                seed: None,
                cases: outcome.diagnostics.total_cases_evaluated,
                matched: outcome.matched_cases,
                unmatched: outcome.unmatched_cases,
                discarded: outcome.diagnostics.common_support_trimmed_cases,
                set_sizes: Vec::new(),
            });
            let mut kept = (*outcome).clone();
            kept.pairs = Vec::new();
            engine.push(Some(kept));
        }
        let unmatched: Vec<UnmatchedUnit> = (0..rows)
            .filter(|&row| !matched[row as usize])
            .filter_map(|row| {
                discarded[row as usize].map(|pass| UnmatchedUnit {
                    row,
                    role: Role::Case,
                    reason: Unmatched::Discarded,
                    pass: Some(pass),
                })
            })
            .collect();
        let unlisted = passes
            .last()
            .map_or(0, |(_, outcome)| outcome.unmatched_cases);
        let n_focal =
            matched.iter().filter(|&&matched| matched).count() + unmatched.len() + unlisted;
        let header = vec![format!(
            "Matched sets from {} engine outcome{}",
            passes.len(),
            if passes.len() == 1 { "" } else { "s" }
        )];
        Ok(Self::from_parts(MatchedParts {
            n_rows,
            kind: super::MatchKind::Pairs,
            focal_role: Role::Case,
            other_role: Role::Control,
            n_focal,
            n_other: n_rows,
            estimand: None,
            header,
            sets,
            set_index_day: None,
            case_day: None,
            replacement: in_sets.iter().any(|&sets| sets > 1),
            rank,
            unmatched,
            unlisted,
            passes: summaries,
            engine,
            distance: None,
            propensity: None,
            strata: None,
            other_discarded: Vec::new(),
            sampling_weights: None,
            report: None,
            data_key: None,
            score_subclasses: false,
        }))
    }

    /// The engine's outcome of pass `pass`, from 0, as `MatchJob::run`
    /// returns it: its pairs in the order drawn, with the ids from `labels`,
    /// its counts and its diagnostics. `None` for a pass that did not run.
    ///
    /// # Errors
    ///
    /// [`Error::TooFewLabels`] when `labels` has no label for a row.
    pub fn to_outcome<L: Display>(
        &self,
        pass: usize,
        labels: &[L],
    ) -> Result<Option<MatchOutcome>, Error> {
        let Some(Some(outcome)) = self.engine.get(pass) else {
            return Ok(None);
        };
        let mut outcome = outcome.clone();
        for set in self.sets().filter(|set| usize::from(set.pass) == pass) {
            let focal = text(labels, set.focal)?;
            for &control in set.controls {
                outcome
                    .pairs
                    .push(MatchedPair::new(focal.clone(), text(labels, control)?));
            }
        }
        Ok(Some(outcome))
    }

    /// The unit weights as the engine's table: one row per unit and role
    /// with the id from `labels`, sorted by id and then role, the raw
    /// weight as both the match and the analysis weight. These are the rows
    /// and bits `match_weights_from_pairs(pairs,
    /// MatchWeightMethod::CaseUnitControlFractional).to_table()` gives for
    /// the sets' pairs in the order drawn.
    ///
    /// # Errors
    ///
    /// [`Error::TooFewLabels`] when `labels` has no label for a row.
    pub fn to_unit_weight_table<L: Display>(&self, labels: &[L]) -> Result<UnitWeightTable, Error> {
        let mut rows = self
            .unit_rows()
            .into_iter()
            .map(|unit| {
                Ok(UnitWeightRow {
                    unit_id: text(labels, unit.row)?,
                    role: if unit.role == self.focal_role {
                        UnitRole::Case
                    } else {
                        UnitRole::Control
                    },
                    match_weight: unit.weight,
                    sampling_weight: None,
                    analysis_weight: unit.weight,
                })
            })
            .collect::<Result<Vec<_>, Error>>()?;
        rows.sort_unstable_by(|left, right| {
            left.unit_id
                .cmp(&right.unit_id)
                .then(left.role.cmp(&right.role))
        });
        Ok(UnitWeightTable { rows })
    }

    /// The pair weights as the engine's table: one row per pair in the
    /// order drawn, with the ids from `labels` and weight 1/m, as
    /// `pair_weights_from_pairs(pairs,
    /// MatchWeightMethod::CaseUnitControlFractional).to_table()`.
    ///
    /// # Errors
    ///
    /// [`Error::TooFewLabels`] when `labels` has no label for a row.
    pub fn to_pair_weight_table<L: Display>(&self, labels: &[L]) -> Result<PairWeightTable, Error> {
        let weights = self.pair_weights();
        let mut rows = Vec::with_capacity(weights.len());
        let mut slot = 0;
        for set in self.sets() {
            let case_id = text(labels, set.focal)?;
            for &control in set.controls {
                rows.push(PairWeightRow {
                    case_id: case_id.clone(),
                    control_id: text(labels, control)?,
                    pair_weight: weights[slot],
                });
                slot += 1;
            }
        }
        Ok(PairWeightTable { rows })
    }
}
