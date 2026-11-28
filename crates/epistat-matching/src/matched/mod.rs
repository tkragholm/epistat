//! [`Matched`]: the result of the front door's matchers. It holds the
//! matched sets by rows of the caller's columns, the weights of their units
//! and every focal unit left unmatched, with a reason, and gives them as
//! columns: [`UnitTable`] as `match_data()`, [`LongTable`] as
//! `get_matches()` and [`PairTable`], one row per pair.

mod bridge;
mod display;
mod tables;

pub use tables::{LongTable, PairTable, UnitTable};

use std::fmt;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use crate::matching::to_f64;
use crate::types::{ConstraintReason, MatchDiagnostics, MatchOutcome};

/// The role of a unit in a matched set.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// A treated unit, in treatment-group matching.
    Treated,
    /// A control: an untreated unit, or a person at risk drawn for a case.
    Control,
    /// A case, in risk-set matching.
    Case,
}

impl Role {
    /// Whether the role is the focal side of a set: the case or the treated.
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

impl fmt::Display for Role {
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
        };
        f.write_str(words)
    }
}

/// A focal unit in no matched set, by its row in the caller's columns.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnmatchedUnit {
    /// The row.
    pub row: u32,
    /// Its role.
    pub role: Role,
    /// Why it is unmatched.
    pub reason: Unmatched,
    /// The last pass that tried it, from 0; `None` when no pass did.
    pub pass: Option<u16>,
}

/// What one pass of a match did.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PassSummary {
    /// The pass's name.
    pub name: String,
    /// Whether it ran: a pass runs only when an earlier one left a case
    /// unmatched.
    pub ran: bool,
    /// The seed its draws came from; `None` for a result built from an
    /// engine outcome, which does not carry its seed.
    pub seed: Option<u64>,
    /// The cases it tried.
    pub cases: usize,
    /// The cases it matched.
    pub matched: usize,
    /// The cases it tried and left unmatched, apart from those it discarded.
    pub unmatched: usize,
    /// The cases outside common support.
    pub discarded: usize,
    /// The sets it made by their number of controls, as (controls, sets),
    /// the largest sets first.
    pub set_sizes: Vec<(usize, usize)>,
}

/// What a match made of its units.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MatchKind {
    /// Sets of one focal unit and its controls, which give pairs:
    /// nearest-neighbour, optimal, genetic, random-eligible and risk-set
    /// matching.
    Pairs,
}

/// One matched set: a focal unit and its controls, in the order drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatchedSet<'a> {
    /// The set's number, from 0, in the order the sets were made.
    pub set: u32,
    /// The focal unit's row.
    pub focal: u32,
    /// The controls' rows.
    pub controls: &'a [u32],
    /// The pass that made the set, from 0.
    pub pass: u16,
}

/// The units of one role in each state, as `summary.matchit()` counts them.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroupSizes {
    /// Every unit of the role.
    pub all: usize,
    /// Kish's effective sample size of the matched units' weights; `None`
    /// when none is matched.
    pub matched_ess: Option<f64>,
    /// The units in a set.
    pub matched: usize,
    /// The units in no set and not discarded.
    pub unmatched: usize,
    /// The units outside common support.
    pub discarded: usize,
}

/// The sample sizes of a match, by role.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampleSizes {
    /// The focal role: [`Role::Case`] or [`Role::Treated`].
    pub focal_role: Role,
    /// The focal units.
    pub focal: GroupSizes,
    /// The controls. In risk-set matching every row is a comparator until
    /// its own index date, so `all` counts every row and `unmatched` those
    /// never drawn.
    pub control: GroupSizes,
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
/// The weights are those of the effect in the focal units, as `matchit()`
/// gives them for the ATT: a focal unit weighs 1 and a control the sum over
/// its sets of 1/m, with m the controls of the set. [`UnitTable`] has them
/// raw, as Studies I and II use them, and rescaled to a mean of 1 in each
/// role, as `match_data()`.
///
/// ```
/// use epistat_matching::risk_set::{self, Options, Ratio};
/// use epistat_matching::{Col, RiskSetCohort, Role};
///
/// let ids = ["a", "p1", "p2", "p3"];
/// let birth = [0_i64, 1, 2, 3];
/// let index = [Some(800_i64), None, None, None];
/// let cohort = RiskSetCohort::builder(&ids, Col::unix_days(&birth[..]))
///     .index_date(Col::unix_days_nullable(&index[..]))
///     .build()?;
/// let options = Options {
///     resident: false,
///     ..Options::new(7, Ratio::up_to(2)?)
/// };
/// let matched = risk_set::match_cases(&cohort, &options)?;
/// assert_eq!(matched.n_sets(), 1);
///
/// // match_data(): the case weighs 1 and each of its two controls 1/2.
/// let units = matched.unit_table();
/// assert_eq!(units.weight, [1.0, 0.5, 0.5]);
/// assert_eq!(units.weight_normalized, [1.0, 1.0, 1.0]);
/// assert_eq!(matched.effective_sample_size(Role::Control), Some(2.0));
///
/// // One row per pair, with the case's index date.
/// let pairs = matched.pair_table().expect("risk sets are pairs");
/// assert_eq!(pairs.focal, [0, 0]);
/// assert_eq!(pairs.index_day, Some(vec![800, 800]));
/// # Ok::<(), epistat_matching::Error>(())
/// ```
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct Matched {
    n_rows: usize,
    kind: MatchKind,
    focal_role: Role,
    n_focal: usize,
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
    engine: Vec<Option<MatchOutcome>>,
    membership: OnceLock<[Membership; 2]>,
}

/// The parts of a [`Matched`], as a matcher builds them.
pub(crate) struct MatchedParts {
    pub n_rows: usize,
    pub focal_role: Role,
    pub n_focal: usize,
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
    pub engine: Vec<Option<MatchOutcome>>,
}

/// One unit of the unit table: its row, role, set, raw weight.
pub(super) struct UnitRow {
    pub row: u32,
    pub role: Role,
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
        Self {
            n_rows: parts.n_rows,
            kind: MatchKind::Pairs,
            focal_role: parts.focal_role,
            n_focal: parts.n_focal,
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
            membership: OnceLock::new(),
        }
    }

    /// What the match made: pairs, for every matcher of the door so far.
    #[must_use]
    pub const fn kind(&self) -> MatchKind {
        self.kind
    }

    /// The number of rows of the data matched.
    #[must_use]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// The role of the focal units: [`Role::Case`] or [`Role::Treated`].
    #[must_use]
    pub const fn focal_role(&self) -> Role {
        self.focal_role
    }

    /// The number of focal units: the cases, or the treated.
    #[must_use]
    pub const fn n_focal(&self) -> usize {
        self.n_focal
    }

    /// The number of matched sets.
    #[must_use]
    pub const fn n_sets(&self) -> usize {
        self.set_focal.len()
    }

    /// The number of controls in set `set`, 0 past the last set.
    #[must_use]
    pub fn set_size(&self, set: u32) -> usize {
        let set = set as usize;
        if set < self.n_sets() {
            self.set_start[set + 1] - self.set_start[set]
        } else {
            0
        }
    }

    fn set_controls(&self, set: usize) -> &[u32] {
        &self.controls[self.set_start[set]..self.set_start[set + 1]]
    }

    /// The matched sets in the order they were made.
    pub fn sets(&self) -> impl ExactSizeIterator<Item = MatchedSet<'_>> + '_ {
        // Each set has its own focal row, and rows fit u32.
        let n = u32::try_from(self.n_sets()).unwrap_or(u32::MAX);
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

    /// The sets the unit at `row` is in as `role`, in the order made: one
    /// for a matched focal unit, several for a control drawn with
    /// replacement, none for a unit not matched in that role. A person of a
    /// risk set can be a control of earlier sets and the case of a later
    /// one.
    #[must_use]
    pub fn sets_of(&self, row: u32, role: Role) -> &[u32] {
        let [focal, control] = self.membership.get_or_init(|| {
            let numbers = 0..u32::try_from(self.n_sets()).unwrap_or(u32::MAX);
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
        } else if role == Role::Control {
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
    /// estimand realised. `None` for a pass that did not run.
    #[must_use]
    pub fn diagnostics(&self, pass: usize) -> Option<&MatchDiagnostics> {
        self.engine
            .get(pass)
            .and_then(Option::as_ref)
            .map(|outcome| &outcome.diagnostics)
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
        for set in 0..self.n_sets() {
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
        for set in 0..self.n_sets() {
            let weight = 1.0 / f64::from(count[self.set_focal[set] as usize]);
            weights.extend(std::iter::repeat_n(weight, self.set_controls(set).len()));
        }
        weights
    }

    /// The matched units with their raw weights, ordered by the codes of
    /// their ids and, for a person in both roles, focal first. A control's
    /// weight is summed over its sets in the order they were made.
    pub(super) fn unit_rows(&self) -> Vec<UnitRow> {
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
        let mut rows = Vec::new();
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
                    role: Role::Control,
                    set: control_set[row].filter(|_| !self.replacement),
                    weight,
                });
            }
        }
        rows.sort_by_key(|unit| (self.rank[unit.row as usize], !unit.role.is_focal_side()));
        rows
    }

    /// Kish's effective sample size of the weights of `role`'s matched
    /// units, `(sum w)^2 / sum w^2`, summed in the order of the ids' codes,
    /// as [`UnitTable`] lists them. `None` when no unit of the role is
    /// matched.
    #[must_use]
    pub fn effective_sample_size(&self, role: Role) -> Option<f64> {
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
        let ess = |focal: bool| {
            kish(
                units
                    .iter()
                    .filter(|unit| unit.role.is_focal_side() == focal)
                    .map(|unit| unit.weight),
            )
        };
        let matched = |focal: bool| {
            units
                .iter()
                .filter(|unit| unit.role.is_focal_side() == focal)
                .count()
        };
        let discarded = self
            .unmatched
            .iter()
            .filter(|unit| unit.reason == Unmatched::Discarded)
            .count();
        let focal_matched = matched(true);
        let control_matched = matched(false);
        SampleSizes {
            focal_role: self.focal_role,
            focal: GroupSizes {
                all: self.n_focal,
                matched_ess: ess(true),
                matched: focal_matched,
                unmatched: self.n_focal - focal_matched - discarded,
                discarded,
            },
            control: GroupSizes {
                all: self.n_rows,
                matched_ess: ess(false),
                matched: control_matched,
                unmatched: self.n_rows - control_matched,
                discarded: 0,
            },
        }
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
pub(super) fn normalized(units: &[UnitRow]) -> Vec<f64> {
    let mut weights: Vec<f64> = units.iter().map(|unit| unit.weight).collect();
    for focal in [true, false] {
        let positive: Vec<usize> = (0..units.len())
            .filter(|&at| units[at].role.is_focal_side() == focal && weights[at] > 0.0)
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
