//! [`Matched`]: the result of the front door's matchers. It holds the
//! matched sets by rows of the caller's columns, the weights of their units
//! and every focal unit left unmatched, with a reason, and gives them as
//! columns: [`UnitTable`] as `match_data()`, [`LongTable`] as
//! `get_matches()` and [`PairTable`], one row per pair.

mod bridge;
mod display;
mod tables;

pub use tables::{LongTable, PairTable, UnitTable};
pub(crate) use tables::{field as csv_field, write_lines};

use std::fmt;
use std::sync::{Arc, OnceLock};

use epistat_core::{Acceptances, Diagnostics, Fitted, Glance, Seed, Table};
use serde::{Deserialize, Serialize};

use crate::matching::{GeneticOutcome, PropensityScoreEstimate, StratumReport, to_f64};
use crate::types::{
    ConstraintReason, Estimand, EstimandDriftReason, MatchDiagnostics, PassOutcome,
};

/// The role of a unit in a matched set.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MatchRole {
    /// A treated unit, in treatment-group matching.
    Treated,
    /// A control: an untreated unit, or a person at risk drawn for a case.
    Control,
    /// A case, in risk-set matching.
    Case,
}

impl MatchRole {
    /// Whether the role is the focal side of a set under the ATT: the case
    /// or the treated. Under the ATC the untreated are focal;
    /// [`Matched::focal_role`] says which role is focal in a result.
    #[must_use]
    pub const fn is_focal_side(self) -> bool {
        matches!(self, Self::Treated | Self::Case)
    }

    /// The role as a lower-case word.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Treated => "treated",
            Self::Control => "control",
            Self::Case => "case",
        }
    }
}

impl fmt::Display for MatchRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Why a focal unit is in no matched set.
///
/// For a risk set the reason is read off the counts the matcher keeps of
/// the case's stratum and birth window, other than the case itself, in the
/// last pass that tried it: the first stage that left no one (the stratum,
/// the window, the risk set), and past those the rule that refused most of
/// the people at risk.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Unmatched {
    /// Outside the common support of the scores.
    Discarded,
    /// No one else in its exact stratum.
    NoCandidateInStratum,
    /// Others in the stratum, none born within the birth window.
    NoCandidateInBirthWindow,
    /// Candidates in the window, none at risk on the index date: dead, not
    /// resident, already a case, entered later, past their
    /// `comparator_until`, or drawn in an earlier pass.
    NoneAtRisk,
    /// Candidates at risk, all refused; the constraint that refused most.
    Refused(ConstraintReason),
    /// Candidates at risk, beyond the distance caliper.
    BeyondCaliper,
    /// Candidates at risk, already drawn in this pass for an earlier case.
    UsedUp,
    /// Eligible controls, fewer than the lowest tier of the ratio.
    BelowRatio {
        /// The eligible controls.
        available: u32,
    },
    /// The index date is at or past the age limit, so the person is no case;
    /// the person stays a comparator before it.
    OverAgeLimit,
    /// In a subclass or stratum without a unit of the other group: exact,
    /// coarsened exact, subclass and quick matching.
    EmptyStratum,
    /// Eligible units of the other group, but the method's solution leaves
    /// the unit out, as full matching does under `omit_fraction` or
    /// `mean_controls`.
    NotSelected,
}

impl Unmatched {
    /// The reason as a `snake_case` key, the same for every value of a
    /// variant: `"below_ratio"`, `"refused"`.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Discarded => "discarded",
            Self::NoCandidateInStratum => "no_candidate_in_stratum",
            Self::NoCandidateInBirthWindow => "no_candidate_in_birth_window",
            Self::NoneAtRisk => "none_at_risk",
            Self::Refused(_) => "refused",
            Self::BeyondCaliper => "beyond_caliper",
            Self::UsedUp => "used_up",
            Self::BelowRatio { .. } => "below_ratio",
            Self::OverAgeLimit => "over_age_limit",
            Self::EmptyStratum => "empty_stratum",
            Self::NotSelected => "not_selected",
        }
    }
}

/// The reason in words, as the summaries print it: "none at risk",
/// "refused by a caliper", "below ratio". The words do not carry
/// [`Unmatched::BelowRatio`]'s count, so units of one reason print alike.
impl fmt::Display for Unmatched {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let words = match self {
            Self::Discarded => "outside common support",
            Self::NoCandidateInStratum => "no candidate in stratum",
            Self::NoCandidateInBirthWindow => "none in birth window",
            Self::NoneAtRisk => "none at risk",
            Self::Refused(reason) => {
                return match reason {
                    ConstraintReason::CaliperExceeded => f.write_str("refused by a caliper"),
                    ConstraintReason::AntiExact => f.write_str("refused by an anti-exact key"),
                    ConstraintReason::UniqueKeyReused => {
                        f.write_str("refused by a unique key already drawn")
                    }
                    other => write!(f, "refused by {other}"),
                };
            }
            Self::BeyondCaliper => "beyond the distance caliper",
            Self::UsedUp => "every candidate already drawn",
            Self::BelowRatio { .. } => "below ratio",
            Self::OverAgeLimit => "over the age limit",
            Self::EmptyStratum => "no unit of the other group in its subclass",
            Self::NotSelected => "left out by the method",
        };
        f.write_str(words)
    }
}

/// A focal unit in no matched set, by its row in the caller's columns.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnmatchedUnit {
    pub(crate) row: u32,
    pub(crate) role: MatchRole,
    pub(crate) reason: Unmatched,
    pub(crate) pass: Option<u16>,
}

impl UnmatchedUnit {
    /// The row.
    #[must_use]
    pub const fn row(&self) -> u32 {
        self.row
    }

    /// Its role.
    #[must_use]
    pub const fn role(&self) -> MatchRole {
        self.role
    }

    /// Why it is unmatched.
    #[must_use]
    pub const fn reason(&self) -> &Unmatched {
        &self.reason
    }

    /// The last pass that tried it, from 0; `None` when no pass did.
    #[must_use]
    pub const fn pass(&self) -> Option<u16> {
        self.pass
    }
}

/// What one pass of a match did.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PassSummary {
    pub(crate) name: String,
    pub(crate) ran: bool,
    pub(crate) seed: Option<Seed>,
    pub(crate) cases: usize,
    pub(crate) matched: usize,
    pub(crate) unmatched: usize,
    pub(crate) discarded: usize,
    pub(crate) set_sizes: Vec<(usize, usize)>,
}

impl PassSummary {
    /// The pass's name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Whether it ran: a pass runs only when an earlier one left a case
    /// unmatched.
    #[must_use]
    pub const fn ran(&self) -> bool {
        self.ran
    }

    /// The seed its draws came from; `None` for a result built from an
    /// engine outcome, which does not carry its seed.
    #[must_use]
    pub const fn seed(&self) -> Option<Seed> {
        self.seed
    }

    /// The cases it tried.
    #[must_use]
    pub const fn cases(&self) -> usize {
        self.cases
    }

    /// The cases it matched.
    #[must_use]
    pub const fn matched(&self) -> usize {
        self.matched
    }

    /// The cases it tried and left unmatched, apart from those it discarded.
    #[must_use]
    pub const fn unmatched(&self) -> usize {
        self.unmatched
    }

    /// The cases outside common support.
    #[must_use]
    pub const fn discarded(&self) -> usize {
        self.discarded
    }

    /// The sets it made by their number of controls, as (controls, sets),
    /// the largest sets first.
    #[must_use]
    pub fn set_sizes(&self) -> &[(usize, usize)] {
        &self.set_sizes
    }
}

/// What a match made of its units.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MatchKind {
    /// Sets of one focal unit and its controls, which give pairs:
    /// nearest-neighbour, optimal, genetic, random-eligible and risk-set
    /// matching.
    Pairs,
    /// Subclasses of any number of units of each group, with weights from
    /// the subclass: full, quick and subclass matching.
    Subclasses,
    /// Strata of units that share their values, with weights from the
    /// stratum: exact and coarsened exact matching.
    Strata,
    /// A subset of the units with weights and no sets: cardinality and
    /// profile matching without pairing.
    Selection,
}

/// What a method found besides its matched sets.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum MethodReport {
    /// Genetic matching: the weights of the matching variables the search
    /// chose, their loss, and the best loss of each generation.
    Genetic(Box<GeneticOutcome>),
    /// Cardinality and profile matching: for each exact stratum the units
    /// selected and whether the search proved its subset the largest.
    Cardinality(Vec<StratumReport>),
}

/// The estimand a match was asked for and the one its matched units
/// estimate, as `matchit()` reports a change of estimand.
///
/// The realised estimand is the requested one when every focal unit is
/// matched as asked, and the ATM, the effect in the matched sample, when the
/// match left focal units out ([`drift`](Self::drift) says why).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EstimandReport {
    requested: Estimand,
    realised: Estimand,
    drift: Vec<EstimandDriftReason>,
}

impl EstimandReport {
    /// The estimand of the options.
    #[must_use]
    pub const fn requested(&self) -> Estimand {
        self.requested
    }

    /// The estimand of the matched units.
    #[must_use]
    pub const fn realised(&self) -> Estimand {
        self.realised
    }

    /// Why the two differ; empty when they do not.
    #[must_use]
    pub fn drift(&self) -> &[EstimandDriftReason] {
        &self.drift
    }
}

impl EstimandReport {
    /// The report of a match that matched every focal unit, or left
    /// `unmatched` of them out.
    pub(crate) fn of(requested: Estimand, unmatched: usize) -> Self {
        if unmatched == 0 {
            Self {
                requested,
                realised: requested,
                drift: Vec::new(),
            }
        } else {
            Self {
                requested,
                realised: Estimand::Atm,
                drift: vec![EstimandDriftReason::UnmatchedCases],
            }
        }
    }

    /// The report of an engine run, from its diagnostics.
    pub(crate) fn from_diagnostics(diagnostics: &MatchDiagnostics) -> Self {
        Self {
            requested: diagnostics.requested_estimand,
            realised: diagnostics.realized_estimand,
            drift: diagnostics.estimand_drift_reasons.clone(),
        }
    }
}

/// `match.matrix` of `matchit()`: one row per focal unit, in row order, with
/// the units matched to it in the order they were assigned. A focal unit
/// left unmatched has an empty row.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatchMatrix {
    focal: Vec<u32>,
    matched: Vec<Vec<u32>>,
}

impl MatchMatrix {
    /// The focal units' rows.
    #[must_use]
    pub fn focal(&self) -> &[u32] {
        &self.focal
    }

    /// The rows matched to each focal unit, in order of assignment.
    #[must_use]
    pub fn matched(&self) -> &[Vec<u32>] {
        &self.matched
    }
}

/// One subclass or stratum of a [`MatchKind::Subclasses`] or
/// [`MatchKind::Strata`] result: its units of each group, in row order.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Subclass {
    set: u32,
    focal: Vec<u32>,
    others: Vec<u32>,
}

impl Subclass {
    /// The subclass's number, from 0.
    #[must_use]
    pub const fn set(&self) -> u32 {
        self.set
    }

    /// The rows of its focal units.
    #[must_use]
    pub fn focal(&self) -> &[u32] {
        &self.focal
    }

    /// The rows of its units of the other group.
    #[must_use]
    pub fn others(&self) -> &[u32] {
        &self.others
    }
}

/// Marks a row in no subclass.
const NO_SUBCLASS: u32 = u32::MAX;

/// The subclasses of a [`MatchKind::Subclasses`] or [`MatchKind::Strata`]
/// result, by row.
#[derive(Clone, Debug)]
pub(crate) struct Strata {
    /// The subclass of each row; `None` for a row in none.
    pub subclass: Vec<Option<u32>>,
    /// The raw weight of each row in a subclass.
    pub weight: Vec<f64>,
    /// Whether each row is of the focal group.
    pub focal: Vec<bool>,
}

/// [`Strata`] with the subclass numbers as one column, so a row's subclass
/// can be given as a slice.
#[derive(Clone, Debug)]
struct StrataColumns {
    number: Vec<u32>,
    weight: Vec<f64>,
    focal: Vec<bool>,
    n: u32,
}

/// One matched set: a focal unit and its controls, in the order drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatchedSet<'a> {
    set: u32,
    focal: u32,
    controls: &'a [u32],
    pass: u16,
}

impl<'a> MatchedSet<'a> {
    /// The set's number, from 0, in the order the sets were made.
    #[must_use]
    pub const fn set(&self) -> u32 {
        self.set
    }

    /// The focal unit's row.
    #[must_use]
    pub const fn focal(&self) -> u32 {
        self.focal
    }

    /// The controls' rows.
    #[must_use]
    pub const fn controls(&self) -> &'a [u32] {
        self.controls
    }

    /// The pass that made the set, from 0.
    #[must_use]
    pub const fn pass(&self) -> u16 {
        self.pass
    }
}

/// The units of one role in each state, as `summary.matchit()` counts them.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroupSizes {
    all: usize,
    matched_ess: Option<f64>,
    matched: usize,
    unmatched: usize,
    discarded: usize,
}

impl GroupSizes {
    /// Every unit of the role.
    #[must_use]
    pub const fn all(&self) -> usize {
        self.all
    }

    /// Kish's effective sample size of the matched units' weights; `None`
    /// when none is matched.
    #[must_use]
    pub const fn matched_ess(&self) -> Option<f64> {
        self.matched_ess
    }

    /// The units in a set.
    #[must_use]
    pub const fn matched(&self) -> usize {
        self.matched
    }

    /// The units in no set and not discarded.
    #[must_use]
    pub const fn unmatched(&self) -> usize {
        self.unmatched
    }

    /// The units outside common support.
    #[must_use]
    pub const fn discarded(&self) -> usize {
        self.discarded
    }
}

/// The sample sizes of a match, by role.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampleSizes {
    focal_role: MatchRole,
    focal: GroupSizes,
    other_role: MatchRole,
    other: GroupSizes,
}

impl SampleSizes {
    /// The focal role: [`MatchRole::Case`], [`MatchRole::Treated`], or
    /// [`MatchRole::Control`] under the ATC.
    #[must_use]
    pub const fn focal_role(&self) -> MatchRole {
        self.focal_role
    }

    /// The focal units.
    #[must_use]
    pub const fn focal(&self) -> GroupSizes {
        self.focal
    }

    /// The role of the other group: [`MatchRole::Control`], or [`MatchRole::Treated`]
    /// under the ATC.
    #[must_use]
    pub const fn other_role(&self) -> MatchRole {
        self.other_role
    }

    /// The units of the other group. In risk-set matching every row is a
    /// comparator until its own index date, so `all` counts every row and
    /// `unmatched` those never drawn.
    #[must_use]
    pub const fn other(&self) -> GroupSizes {
        self.other
    }
}

/// The sets each row is in, for one role, as compressed rows.
#[derive(Clone, Debug)]
struct Membership {
    start: Vec<usize>,
    sets: Vec<u32>,
}

impl Membership {
    fn new(n_rows: usize, entries: impl Iterator<Item = (u32, u32)> + Clone) -> Self {
        let mut start = vec![0_usize; n_rows + 1];
        for (row, _) in entries.clone() {
            start[row as usize + 1] += 1;
        }
        for row in 0..n_rows {
            start[row + 1] += start[row];
        }
        let mut fill = start.clone();
        let mut sets = vec![0_u32; start[n_rows]];
        for (row, set) in entries {
            sets[fill[row as usize]] = set;
            fill[row as usize] += 1;
        }
        Self { start, sets }
    }

    fn of(&self, row: usize) -> &[u32] {
        if row + 1 < self.start.len() {
            &self.sets[self.start[row]..self.start[row + 1]]
        } else {
            &[]
        }
    }
}

/// The result of a match: the matched sets, by rows of the caller's columns,
/// the weights of their units, and every focal unit in no set, with a
/// reason.
///
/// Every focal unit is accounted for: it is the focal unit of a set or in
/// [`unmatched`](Self::unmatched). The result holds no labels; the tables
/// take the caller's id column when written ([`UnitTable::write_csv`]).
///
/// The weights are those of the effect in the focal units, as `matchit()` gives
/// them for the ATT: a focal unit weighs 1 and a control the sum over its sets
/// of 1/m, with m the controls of the set. [`UnitTable`] has them raw, as a
/// weighted analysis of the matched sets reads them, and rescaled to a mean of
/// 1 in each role, as `match_data()`.
///
/// ```
/// use epistat_matching::risk_set::{self, Options, Ratio};
/// use epistat_matching::{MatchRole, Seed};
/// use epistat_matching::engine::{DateCol, RiskSetCohort};
///
/// let ids = ["a", "p1", "p2", "p3"];
/// let birth = [0_i64, 1, 2, 3];
/// let index = [Some(800_i64), None, None, None];
/// let cohort = RiskSetCohort::builder(&ids, DateCol::unix_days(&birth[..]))
///     .index_date(DateCol::unix_days(&index[..]))
///     .build()?;
/// let options = Options {
///     resident: false,
///     ..Options::new(Seed(7), Ratio::up_to(2)?)
/// };
/// let matched = risk_set::match_cases(&cohort, &options)?;
/// assert_eq!(matched.n_sets(), 1);
///
/// // match_data(): the case weighs 1 and each of its two controls 1/2.
/// let units = matched.unit_table();
/// assert_eq!(units.weight(), [1.0, 0.5, 0.5]);
/// assert_eq!(units.weight_normalized(), [1.0, 1.0, 1.0]);
/// assert_eq!(matched.effective_sample_size(MatchRole::Control), Some(2.0));
///
/// // One row per pair, with the case's index date.
/// let pairs = matched.pair_table().expect("risk sets are pairs");
/// assert_eq!(pairs.focal(), [0, 0]);
/// assert_eq!(pairs.index_day(), Some(&[800, 800][..]));
/// # Ok::<(), epistat_matching::Error>(())
/// ```
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct Matched {
    n_rows: usize,
    kind: MatchKind,
    focal_role: MatchRole,
    other_role: MatchRole,
    n_focal: usize,
    n_other: usize,
    estimand: EstimandReport,
    header: Vec<String>,
    set_focal: Vec<u32>,
    set_pass: Vec<u16>,
    set_start: Vec<usize>,
    controls: Vec<u32>,
    set_index_day: Option<Vec<i64>>,
    /// For each control of each set, its own index date when it is a case
    /// of the cohort indexed after the set's date.
    later_index_day: Option<Vec<Option<i64>>>,
    replacement: bool,
    /// The rank of each row in the order of the ids' codes.
    rank: Vec<u32>,
    unmatched: Vec<UnmatchedUnit>,
    /// Focal units left unmatched that the result cannot name by row.
    unlisted: usize,
    passes: Vec<PassSummary>,
    /// The engine's outcome of each pass without its pairs; `None` for a
    /// pass that did not run.
    engine: Vec<Option<PassOutcome>>,
    /// The score of each row, `matchit()`'s `distance`.
    distance: Option<Vec<f64>>,
    propensity: Option<Box<PropensityScoreEstimate>>,
    strata: Option<StrataColumns>,
    /// The rows of the other group outside common support.
    other_discarded: Vec<u32>,
    sampling_weights: Option<Vec<f64>>,
    report: Option<MethodReport>,
    /// The data's fingerprint, which [`Matched::balance`] checks; `None` for
    /// a result built from engine outcomes.
    data_key: Option<DataKey>,
    /// Whether the subclasses are those of subclassification, whose pair
    /// distances `summary.matchit()` leaves out unless asked.
    score_subclasses: bool,
    /// The specification of a match run on a table, which reads the table
    /// again for balance and effects; `None` for a match run on a view.
    door: Option<Arc<crate::door::Door>>,
    /// The concerns of the propensity model and the acceptances in force.
    fit_diagnostics: Diagnostics,
    membership: OnceLock<[Membership; 2]>,
}

/// The rows of the data a match was run on and a fingerprint of their ids
/// and groups, as [`DataKey::of_treatment`] and [`DataKey::of_risk_set`]
/// take it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DataKey {
    pub n_rows: usize,
    pub fingerprint: u64,
}

/// The parts of a [`Matched`], as a matcher builds them.
pub(crate) struct MatchedParts {
    pub n_rows: usize,
    pub kind: MatchKind,
    pub focal_role: MatchRole,
    pub other_role: MatchRole,
    pub n_focal: usize,
    /// The units of the other group; every row in risk-set matching.
    pub n_other: usize,
    /// `None` reads it off the unmatched units, for the ATT.
    pub estimand: Option<EstimandReport>,
    pub header: Vec<String>,
    /// Each set's focal row, pass and controls, in the order made.
    pub sets: Vec<(u32, u16, Vec<u32>)>,
    pub set_index_day: Option<Vec<i64>>,
    /// Risk-set matching: the index date of each row that is a case.
    pub case_day: Option<Vec<Option<i64>>>,
    pub replacement: bool,
    pub rank: Vec<u32>,
    pub unmatched: Vec<UnmatchedUnit>,
    pub unlisted: usize,
    pub passes: Vec<PassSummary>,
    pub engine: Vec<Option<PassOutcome>>,
    pub distance: Option<Vec<f64>>,
    pub propensity: Option<Box<PropensityScoreEstimate>>,
    /// The subclasses, for [`MatchKind::Subclasses`],
    /// [`MatchKind::Strata`] and [`MatchKind::Selection`]; `sets` is then
    /// empty.
    pub strata: Option<Strata>,
    /// The rows of the other group outside common support.
    pub other_discarded: Vec<u32>,
    /// The sampling weights of the rows, when the data had them.
    pub sampling_weights: Option<Vec<f64>>,
    /// What the method found besides the sets.
    pub report: Option<MethodReport>,
    /// The data the match was run on; `None` for engine outcomes.
    pub data_key: Option<DataKey>,
    /// Whether the subclasses are those of subclassification.
    pub score_subclasses: bool,
}

/// One unit of the unit table: its row, role, set, raw weight.
pub(crate) struct UnitRow {
    pub row: u32,
    pub role: MatchRole,
    pub set: Option<u32>,
    pub weight: f64,
}

impl Matched {
    pub(crate) fn from_parts(parts: MatchedParts) -> Self {
        let mut set_focal = Vec::with_capacity(parts.sets.len());
        let mut set_pass = Vec::with_capacity(parts.sets.len());
        let mut set_start = Vec::with_capacity(parts.sets.len() + 1);
        let mut controls = Vec::new();
        set_start.push(0);
        for (focal, pass, members) in parts.sets {
            set_focal.push(focal);
            set_pass.push(pass);
            controls.extend(members);
            set_start.push(controls.len());
        }
        let later_index_day = match (&parts.case_day, &parts.set_index_day) {
            (Some(case_day), Some(set_day)) => {
                let mut later = Vec::with_capacity(controls.len());
                for (set, &day) in set_day.iter().enumerate() {
                    for &control in &controls[set_start[set]..set_start[set + 1]] {
                        later.push(case_day[control as usize].filter(|&own| own > day));
                    }
                }
                Some(later)
            }
            _ => None,
        };
        let mut passes = parts.passes;
        for (index, pass) in passes.iter_mut().enumerate() {
            let mut sizes: Vec<(usize, usize)> = Vec::new();
            for set in (0..set_focal.len()).filter(|&set| usize::from(set_pass[set]) == index) {
                let size = set_start[set + 1] - set_start[set];
                match sizes.iter_mut().find(|(seen, _)| *seen == size) {
                    Some((_, count)) => *count += 1,
                    None => sizes.push((size, 1)),
                }
            }
            sizes.sort_unstable_by_key(|&(size, _)| std::cmp::Reverse(size));
            pass.set_sizes = sizes;
        }
        let estimand = parts.estimand.unwrap_or_else(|| {
            EstimandReport::of(Estimand::Att, parts.unmatched.len() + parts.unlisted)
        });
        let strata = parts.strata.map(|strata| {
            let number: Vec<u32> = strata
                .subclass
                .iter()
                .map(|subclass| subclass.unwrap_or(NO_SUBCLASS))
                .collect();
            let n = strata
                .subclass
                .iter()
                .flatten()
                .map(|&subclass| subclass + 1)
                .max()
                .unwrap_or(0);
            StrataColumns {
                number,
                weight: strata.weight,
                focal: strata.focal,
                n,
            }
        });
        Self {
            n_rows: parts.n_rows,
            kind: parts.kind,
            focal_role: parts.focal_role,
            other_role: parts.other_role,
            n_focal: parts.n_focal,
            n_other: parts.n_other,
            estimand,
            header: parts.header,
            set_focal,
            set_pass,
            set_start,
            controls,
            set_index_day: parts.set_index_day,
            later_index_day,
            replacement: parts.replacement,
            rank: parts.rank,
            unmatched: parts.unmatched,
            unlisted: parts.unlisted,
            passes,
            engine: parts.engine,
            distance: parts.distance,
            propensity: parts.propensity,
            strata,
            other_discarded: parts.other_discarded,
            sampling_weights: parts.sampling_weights,
            report: parts.report,
            data_key: parts.data_key,
            score_subclasses: parts.score_subclasses,
            door: None,
            fit_diagnostics: Diagnostics::new(Acceptances::none()),
            membership: OnceLock::new(),
        }
    }

    /// The result with `diagnostics` as its fit diagnostics.
    pub(crate) fn with_diagnostics(mut self, diagnostics: Diagnostics) -> Self {
        self.fit_diagnostics = diagnostics;
        self
    }

    /// What the match made: pairs, subclasses or strata.
    #[must_use]
    pub const fn kind(&self) -> MatchKind {
        self.kind
    }

    /// The number of rows of the data matched.
    #[must_use]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// Whether a unit of the other group is in more than one set, as after
    /// matching with replacement. [`Self::unit_table`] then gives no set.
    #[must_use]
    pub const fn replacement(&self) -> bool {
        self.replacement
    }

    /// The role of the focal units: [`MatchRole::Case`], [`MatchRole::Treated`], or
    /// [`MatchRole::Control`] when the untreated are focal, under the ATC.
    #[must_use]
    pub const fn focal_role(&self) -> MatchRole {
        self.focal_role
    }

    /// The role of the units matched to the focal ones: [`MatchRole::Control`],
    /// or [`MatchRole::Treated`] under the ATC.
    #[must_use]
    pub const fn other_role(&self) -> MatchRole {
        self.other_role
    }

    /// The number of focal units: the cases, the treated, or the untreated
    /// under the ATC.
    #[must_use]
    pub const fn n_focal(&self) -> usize {
        self.n_focal
    }

    /// The estimand asked for and the one the matched units estimate.
    #[must_use]
    pub const fn estimand(&self) -> &EstimandReport {
        &self.estimand
    }

    /// The score of each row, in row order, `matchit()`'s `distance`: the
    /// propensity score on the scale asked for, or the score column given.
    /// `None` for a distance without one score per unit and for risk sets.
    #[must_use]
    pub fn distance(&self) -> Option<&[f64]> {
        self.distance.as_deref()
    }

    /// The fitted propensity model, when the distance was a propensity
    /// score. Its `ids` give the order of its columns: the treated, then the
    /// untreated, each in row order, except after `reestimate`, where the
    /// matcher's first group comes first.
    #[must_use]
    pub fn propensity(&self) -> Option<&PropensityScoreEstimate> {
        self.propensity.as_deref()
    }

    /// The sampling weights of the rows, in row order, as the data gave
    /// them. They are not part of the weights of [`UnitTable`], as in
    /// `matchit()`; `match_data()`'s weights are the two multiplied.
    #[must_use]
    pub fn sampling_weights(&self) -> Option<&[f64]> {
        self.sampling_weights.as_deref()
    }

    /// The data the match was run on, `None` for engine outcomes.
    pub(crate) const fn data_key(&self) -> Option<DataKey> {
        self.data_key
    }

    /// Whether the subclasses are those of subclassification.
    pub(crate) const fn score_subclasses(&self) -> bool {
        self.score_subclasses
    }

    /// The same result with the specification that read its table.
    pub(crate) fn with_door(mut self, door: Arc<crate::door::Door>) -> Self {
        self.door = Some(door);
        self
    }

    /// The specification that read the table of the match, `None` for a
    /// match run on a view.
    pub(crate) fn door(&self) -> Option<&crate::door::Door> {
        self.door.as_deref()
    }

    /// The rows of the other group outside common support.
    pub(crate) fn other_discarded_rows(&self) -> &[u32] {
        &self.other_discarded
    }

    /// What the method found besides the sets: the search of genetic
    /// matching, the strata of cardinality matching. `None` for the other
    /// methods.
    #[must_use]
    pub const fn method_report(&self) -> Option<&MethodReport> {
        self.report.as_ref()
    }

    /// The number of matched sets: the pairs' sets, or the subclasses or
    /// strata; 0 for a selection.
    #[must_use]
    pub fn n_sets(&self) -> usize {
        if self.kind == MatchKind::Selection {
            return 0;
        }
        self.strata
            .as_ref()
            .map_or(self.set_focal.len(), |strata| strata.n as usize)
    }

    /// The number of units of the other group in set `set`: the controls of
    /// a pair's set, the other group's units of a subclass. 0 past the last
    /// set.
    #[must_use]
    pub fn set_size(&self, set: u32) -> usize {
        if let Some(strata) = &self.strata {
            return (0..self.n_rows)
                .filter(|&row| strata.number[row] == set && !strata.focal[row])
                .count();
        }
        let set = set as usize;
        if set < self.set_focal.len() {
            self.set_start[set + 1] - self.set_start[set]
        } else {
            0
        }
    }

    fn set_controls(&self, set: usize) -> &[u32] {
        &self.controls[self.set_start[set]..self.set_start[set + 1]]
    }

    /// The matched sets of a [`MatchKind::Pairs`] result in the order they
    /// were made: each focal unit with the units drawn for it. A result of
    /// subclasses or strata has none; see [`Self::subclasses`].
    pub fn sets(&self) -> impl ExactSizeIterator<Item = MatchedSet<'_>> + '_ {
        // Each set has its own focal row, and rows fit u32.
        let n = u32::try_from(self.set_focal.len()).unwrap_or(u32::MAX);
        (0..n).map(move |number| {
            let set = number as usize;
            MatchedSet {
                set: number,
                focal: self.set_focal[set],
                controls: self.set_controls(set),
                pass: self.set_pass[set],
            }
        })
    }

    /// The subclasses or strata of a [`MatchKind::Subclasses`] or
    /// [`MatchKind::Strata`] result, by number, each with its units of the
    /// two groups in row order. Empty for pairs; see [`Self::sets`].
    #[must_use]
    pub fn subclasses(&self) -> Vec<Subclass> {
        let Some(strata) = self
            .strata
            .as_ref()
            .filter(|_| self.kind != MatchKind::Selection)
        else {
            return Vec::new();
        };
        let mut subclasses: Vec<Subclass> = (0..strata.n)
            .map(|set| Subclass {
                set,
                focal: Vec::new(),
                others: Vec::new(),
            })
            .collect();
        for (row, (&number, &focal)) in (0_u32..).zip(strata.number.iter().zip(&strata.focal)) {
            if number == NO_SUBCLASS {
                continue;
            }
            let subclass = &mut subclasses[number as usize];
            if focal {
                subclass.focal.push(row);
            } else {
                subclass.others.push(row);
            }
        }
        subclasses
    }

    /// The subclass or stratum of the unit at `row`; `None` for a unit in
    /// none and for a result of pairs.
    #[must_use]
    pub fn subclass_of(&self, row: u32) -> Option<u32> {
        let strata = self
            .strata
            .as_ref()
            .filter(|_| self.kind != MatchKind::Selection)?;
        strata
            .number
            .get(row as usize)
            .copied()
            .filter(|&number| number != NO_SUBCLASS)
    }

    /// `match.matrix` of `matchit()` for a [`MatchKind::Pairs`] result:
    /// every focal unit in row order with the units matched to it in the
    /// order assigned, over all its sets. `None` for subclasses and strata,
    /// which `matchit()` gives no match matrix either.
    #[must_use]
    pub fn match_matrix(&self) -> Option<MatchMatrix> {
        if self.kind != MatchKind::Pairs {
            return None;
        }
        let mut matched: Vec<Option<Vec<u32>>> = vec![None; self.n_rows];
        for set in self.sets() {
            matched[set.focal as usize]
                .get_or_insert_with(Vec::new)
                .extend_from_slice(set.controls);
        }
        for unit in &self.unmatched {
            matched[unit.row as usize].get_or_insert_with(Vec::new);
        }
        let (focal, matched) = (0_u32..)
            .zip(matched)
            .filter_map(|(row, controls)| controls.map(|controls| (row, controls)))
            .unzip();
        Some(MatchMatrix { focal, matched })
    }

    /// The sets the unit at `row` is in as `role`, in the order made: one
    /// for a matched focal unit, several for a control drawn with
    /// replacement, none for a unit not matched in that role. A person of a
    /// risk set can be a control of earlier sets and the case of a later
    /// one. In a result of subclasses or strata, the unit's subclass when
    /// `role` is its role.
    #[must_use]
    pub fn sets_of(&self, row: u32, role: MatchRole) -> &[u32] {
        if self.kind == MatchKind::Selection {
            return &[];
        }
        if let Some(strata) = &self.strata {
            let at = row as usize;
            let Some(number) = strata.number.get(at) else {
                return &[];
            };
            let its_role = if strata.focal[at] {
                self.focal_role
            } else {
                self.other_role
            };
            return if *number != NO_SUBCLASS && role == its_role {
                std::slice::from_ref(number)
            } else {
                &[]
            };
        }
        let [focal, control] = self.membership.get_or_init(|| {
            let numbers = 0..u32::try_from(self.set_focal.len()).unwrap_or(u32::MAX);
            let focal = Membership::new(
                self.n_rows,
                numbers
                    .clone()
                    .map(|set| (self.set_focal[set as usize], set)),
            );
            let control = Membership::new(
                self.n_rows,
                numbers.flat_map(|set| {
                    self.set_controls(set as usize)
                        .iter()
                        .map(move |&control| (control, set))
                }),
            );
            [focal, control]
        });
        if role == self.focal_role {
            focal.of(row as usize)
        } else if role == self.other_role {
            control.of(row as usize)
        } else {
            &[]
        }
    }

    /// The focal units in no set, in row order.
    #[must_use]
    pub fn unmatched(&self) -> &[UnmatchedUnit] {
        &self.unmatched
    }

    /// The focal units outside common support, in row order.
    #[must_use]
    pub fn discarded(&self) -> Vec<u32> {
        self.unmatched
            .iter()
            .filter(|unit| unit.reason == Unmatched::Discarded)
            .map(|unit| unit.row)
            .collect()
    }

    /// One summary per pass; one pass for a match without passes.
    #[must_use]
    pub fn passes(&self) -> &[PassSummary] {
        &self.passes
    }

    /// The engine's diagnostics of pass `pass`, from 0: the exclusion counts
    /// by reason, the cases below the ratio or on a lower tier, the
    /// estimand realised. `None` for a pass that did not run and for a
    /// method whose result is not an engine outcome of pairs.
    #[must_use]
    pub fn pass_diagnostics(&self, pass: usize) -> Option<&MatchDiagnostics> {
        self.engine
            .get(pass)
            .and_then(Option::as_ref)
            .map(PassOutcome::diagnostics)
    }

    /// The focal units some pass tried.
    fn attempted(&self) -> usize {
        self.n_focal
            - self
                .unmatched
                .iter()
                .filter(|unit| unit.pass.is_none())
                .count()
    }

    /// The number of controls of each focal row over all its sets, the m of
    /// the weights.
    fn controls_per_focal(&self) -> Vec<u32> {
        let mut count = vec![0_u32; self.n_rows];
        for set in 0..self.set_focal.len() {
            let size = u32::try_from(self.set_controls(set).len()).unwrap_or(u32::MAX);
            count[self.set_focal[set] as usize] += size;
        }
        count
    }

    /// The weight of each pair, 1/m with m the controls of its focal unit,
    /// in the order of [`Self::pair_table`].
    pub(super) fn pair_weights(&self) -> Vec<f64> {
        let count = self.controls_per_focal();
        let mut weights = Vec::with_capacity(self.controls.len());
        for set in 0..self.set_focal.len() {
            let weight = 1.0 / f64::from(count[self.set_focal[set] as usize]);
            weights.extend(std::iter::repeat_n(weight, self.set_controls(set).len()));
        }
        weights
    }

    /// The matched units with their raw weights, ordered by the codes of
    /// their ids and, for a person in both roles, focal first.
    ///
    /// For pairs a focal unit weighs 1 and a unit of the other group the sum
    /// over its sets of 1/m, summed in the order the sets were made: the
    /// weights of the effect in the focal group, `matchit()`'s for the ATT
    /// with the treated focal and for the ATC with the untreated focal. For
    /// subclasses and strata the weights are the method's, by the estimand,
    /// and a unit of weight 0 is left out.
    pub(crate) fn unit_rows(&self) -> Vec<UnitRow> {
        let mut rows = Vec::new();
        if let Some(strata) = &self.strata {
            for row in 0..self.n_rows {
                let number = strata.number[row];
                if number == NO_SUBCLASS || strata.weight[row] <= 0.0 {
                    continue;
                }
                rows.push(UnitRow {
                    row: u32::try_from(row).expect("rows fit u32"),
                    role: if strata.focal[row] {
                        self.focal_role
                    } else {
                        self.other_role
                    },
                    set: (self.kind != MatchKind::Selection).then_some(number),
                    weight: strata.weight[row],
                });
            }
            rows.sort_by_key(|unit| self.rank[unit.row as usize]);
            return rows;
        }
        let count = self.controls_per_focal();
        let mut control_weight: Vec<Option<f64>> = vec![None; self.n_rows];
        let mut control_set: Vec<Option<u32>> = vec![None; self.n_rows];
        let mut focal_set: Vec<Option<u32>> = vec![None; self.n_rows];
        let mut focal_sets = vec![0_u32; self.n_rows];
        for set in self.sets() {
            let focal = set.focal as usize;
            focal_sets[focal] += 1;
            focal_set[focal] = Some(set.set);
            let weight = 1.0 / f64::from(count[focal]);
            for &control in set.controls {
                *control_weight[control as usize].get_or_insert(0.0) += weight;
                control_set[control as usize].get_or_insert(set.set);
            }
        }
        for row in 0..self.n_rows {
            let number = u32::try_from(row).expect("rows fit u32");
            if focal_sets[row] > 0 {
                rows.push(UnitRow {
                    row: number,
                    role: self.focal_role,
                    set: focal_set[row].filter(|_| !self.replacement && focal_sets[row] == 1),
                    weight: 1.0,
                });
            }
            if let Some(weight) = control_weight[row] {
                rows.push(UnitRow {
                    row: number,
                    role: self.other_role,
                    set: control_set[row].filter(|_| !self.replacement),
                    weight,
                });
            }
        }
        rows.sort_by_key(|unit| (self.rank[unit.row as usize], unit.role != self.focal_role));
        rows
    }

    /// Kish's effective sample size of the weights of `role`'s matched
    /// units, $(\sum_i w_i)^2 / \sum_i w_i^2$, summed in the order of the ids' codes,
    /// as [`UnitTable`] lists them. `None` when no unit of the role is
    /// matched.
    #[must_use]
    pub fn effective_sample_size(&self, role: MatchRole) -> Option<f64> {
        kish(
            self.unit_rows()
                .into_iter()
                .filter(|unit| unit.role == role)
                .map(|unit| unit.weight),
        )
    }

    /// Kish's effective sample size of every matched unit's weight, both
    /// roles, in the order of [`UnitTable`]. `None` when no unit is matched.
    #[must_use]
    pub fn total_effective_sample_size(&self) -> Option<f64> {
        kish(self.unit_rows().into_iter().map(|unit| unit.weight))
    }

    /// The sample sizes by role, as the top of `summary.matchit()`.
    #[must_use]
    pub fn sample_sizes(&self) -> SampleSizes {
        let units = self.unit_rows();
        let ess = |role: MatchRole| {
            kish(
                units
                    .iter()
                    .filter(|unit| unit.role == role)
                    .map(|unit| unit.weight),
            )
        };
        let matched = |role: MatchRole| units.iter().filter(|unit| unit.role == role).count();
        let discarded = self
            .unmatched
            .iter()
            .filter(|unit| unit.reason == Unmatched::Discarded)
            .count();
        let focal_matched = matched(self.focal_role);
        let other_matched = matched(self.other_role);
        SampleSizes {
            focal_role: self.focal_role,
            focal: GroupSizes {
                all: self.n_focal,
                matched_ess: ess(self.focal_role),
                matched: focal_matched,
                unmatched: self.n_focal - focal_matched - discarded,
                discarded,
            },
            other_role: self.other_role,
            other: GroupSizes {
                all: self.n_other,
                matched_ess: ess(self.other_role),
                matched: other_matched,
                unmatched: self.n_other - other_matched - self.other_discarded.len(),
                discarded: self.other_discarded.len(),
            },
        }
    }
}

impl DataKey {
    /// The key of treatment-group data: the ids in row order and whether
    /// each row is treated.
    pub(crate) fn of_treatment(data: &crate::TreatmentData) -> Self {
        let mut hash = Fnv::new();
        let cohort = data.cohort();
        for (record, &treated) in cohort.rows().zip(data.treated()) {
            let id = cohort.label(crate::MatchingRecord::id(&record));
            hash.write(id.unwrap_or_default().as_bytes());
            hash.write(&[0xff, u8::from(treated)]);
        }
        Self {
            n_rows: data.len(),
            fingerprint: hash.finish(),
        }
    }

    /// The key of a risk-set cohort: the ids in row order, and each row's
    /// index date and whether it may be a case.
    pub(crate) fn of_risk_set(cohort: &crate::RiskSetCohort) -> Self {
        let mut hash = Fnv::new();
        let rows = cohort.cohort();
        for (record, &can_be_case) in rows.rows().zip(cohort.can_be_case()) {
            let id = rows.label(crate::MatchingRecord::id(&record));
            hash.write(id.unwrap_or_default().as_bytes());
            hash.write(&[0xff, u8::from(can_be_case)]);
            match rows.event_of(record.index()) {
                Some(day) => {
                    hash.write(&[1]);
                    hash.write(&crate::days_from_ce_i32(day).to_le_bytes());
                }
                None => hash.write(&[0]),
            }
        }
        Self {
            n_rows: cohort.len(),
            fingerprint: hash.finish(),
        }
    }
}

/// The 64-bit FNV-1a hash, the same on every platform and run.
struct Fnv(u64);

impl Fnv {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    const fn finish(&self) -> u64 {
        self.0
    }
}

/// Kish's effective sample size of non-negative weights, `None` for none.
fn kish(weights: impl IntoIterator<Item = f64>) -> Option<f64> {
    crate::matching::kish(weights).ok().flatten()
}

/// The mean-one rescaling of `match_data(normalize = TRUE)` applied to the
/// weights of each role apart, with the mean over the positive weights
/// summed in the order given. A role with no positive weight, or whose sum
/// is not finite, is left as it is.
pub(super) fn normalized(units: &[UnitRow], focal_role: MatchRole) -> Vec<f64> {
    let mut weights: Vec<f64> = units.iter().map(|unit| unit.weight).collect();
    for focal in [true, false] {
        let positive: Vec<usize> = (0..units.len())
            .filter(|&at| (units[at].role == focal_role) == focal && weights[at] > 0.0)
            .collect();
        let sum = positive.iter().fold(0.0_f64, |acc, &at| acc + weights[at]);
        if positive.is_empty() || !sum.is_finite() {
            continue;
        }
        let mean = sum / to_f64(positive.len());
        for at in positive {
            weights[at] /= mean;
        }
    }
    weights
}

/// A match as a fit: the diagnostics of its propensity model, the units
/// and those in a set, and the unit table.
impl Fitted for Matched {
    type Error = crate::Error;

    /// The propensity model's convergence and separation with the
    /// acceptances in force; nothing for a match without a fitted score.
    fn diagnostics(&self) -> &Diagnostics {
        &self.fit_diagnostics
    }

    /// The rows matched and those of them in a set, as `n` and `n_used`.
    fn glance(&self) -> Glance {
        let used = self.unit_rows().len();
        Glance::new(self.n_rows, used)
    }

    /// The unit table, one row per unit in a set, as `match.data()`.
    fn to_table(&self) -> Table<'static> {
        self.unit_table().to_table()
    }
}
