//! [`Matched`]: the result of the front door's matchers, matched sets and the
//! focal units left unmatched, each with a reason.

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};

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
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Unmatched {
    /// Outside the common support of the scores.
    Discarded,
    /// Fewer eligible controls than the ratio needs, none included: none in
    /// the stratum, none at risk, every one refused by a constraint or
    /// already drawn.
    TooFewControls,
    /// The index date is at or past the age limit, so the person is no case;
    /// the person stays a comparator before it.
    OverAgeLimit,
}

impl Unmatched {
    /// The reason in words, as `Display` prints it.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Discarded => "outside common support",
            Self::TooFewControls => "too few controls",
            Self::OverAgeLimit => "over the age limit",
        }
    }
}

impl fmt::Display for Unmatched {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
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
    /// The seed its draws came from.
    pub seed: u64,
    /// The cases it tried.
    pub cases: usize,
    /// The cases it matched.
    pub matched: usize,
    /// The cases it tried and left unmatched, apart from those it discarded.
    pub unmatched: usize,
    /// The cases outside common support.
    pub discarded: usize,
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

/// One row per pair, in the order drawn: columns of equal length.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PairTable {
    /// The focal unit's row.
    pub focal: Vec<u32>,
    /// The control's row.
    pub control: Vec<u32>,
    /// The set's number.
    pub set: Vec<u32>,
    /// The pass that made the pair, from 0.
    pub pass: Vec<u16>,
    /// Risk-set matching: the date the control was drawn on, which is the
    /// case's index date, in days since 1970-01-01.
    pub index_day: Option<Vec<i64>>,
}

impl PairTable {
    /// The number of pairs.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.focal.len()
    }

    /// Whether there are no pairs.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.focal.is_empty()
    }
}

/// The result of a match: the matched sets, by rows of the caller's columns,
/// and every focal unit in no set, with a reason.
///
/// Every focal unit is accounted for: it is the focal unit of a set or in
/// [`unmatched`](Self::unmatched). `Display` prints a summary per pass and
/// the unmatched units by reason, and says so first when no focal unit was
/// tried at all.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct Matched {
    n_rows: usize,
    focal_role: Role,
    n_focal: usize,
    header: Vec<String>,
    set_focal: Vec<u32>,
    set_pass: Vec<u16>,
    set_start: Vec<usize>,
    controls: Vec<u32>,
    set_index_day: Option<Vec<i64>>,
    unmatched: Vec<UnmatchedUnit>,
    passes: Vec<PassSummary>,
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
    pub unmatched: Vec<UnmatchedUnit>,
    pub passes: Vec<PassSummary>,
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
        Self {
            n_rows: parts.n_rows,
            focal_role: parts.focal_role,
            n_focal: parts.n_focal,
            header: parts.header,
            set_focal,
            set_pass,
            set_start,
            controls,
            set_index_day: parts.set_index_day,
            unmatched: parts.unmatched,
            passes: parts.passes,
        }
    }

    /// The number of rows of the data matched.
    #[must_use]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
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

    /// The matched sets in the order they were made.
    pub fn sets(&self) -> impl ExactSizeIterator<Item = MatchedSet<'_>> + '_ {
        // Each set has its own focal row, and rows fit u32.
        let n = u32::try_from(self.n_sets()).unwrap_or(u32::MAX);
        (0..n).map(move |number| {
            let set = number as usize;
            MatchedSet {
                set: number,
                focal: self.set_focal[set],
                controls: &self.controls[self.set_start[set]..self.set_start[set + 1]],
                pass: self.set_pass[set],
            }
        })
    }

    /// One row per pair, in the order drawn.
    #[must_use]
    pub fn pair_table(&self) -> PairTable {
        let n = self.controls.len();
        let mut table = PairTable {
            focal: Vec::with_capacity(n),
            control: Vec::with_capacity(n),
            set: Vec::with_capacity(n),
            pass: Vec::with_capacity(n),
            index_day: self.set_index_day.as_ref().map(|_| Vec::with_capacity(n)),
        };
        for set in self.sets() {
            for &control in set.controls {
                table.focal.push(set.focal);
                table.control.push(control);
                table.set.push(set.set);
                table.pass.push(set.pass);
                if let (Some(days), Some(out)) = (&self.set_index_day, &mut table.index_day) {
                    out.push(days[set.set as usize]);
                }
            }
        }
        table
    }

    /// The focal units in no set, in row order.
    #[must_use]
    pub fn unmatched(&self) -> &[UnmatchedUnit] {
        &self.unmatched
    }

    /// One summary per pass; one pass for a match without passes.
    #[must_use]
    pub fn passes(&self) -> &[PassSummary] {
        &self.passes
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
}

impl Matched {
    /// The unmatched units that `keep` takes, counted by reason, as
    /// "41 too few controls, 12 over the age limit".
    fn tally(&self, keep: impl Fn(&UnmatchedUnit) -> bool) -> String {
        let mut by_reason: BTreeMap<&Unmatched, usize> = BTreeMap::new();
        for unit in self.unmatched.iter().filter(|unit| keep(unit)) {
            *by_reason.entry(&unit.reason).or_insert(0) += 1;
        }
        by_reason
            .iter()
            .map(|(reason, count)| format!("{count} {reason}"))
            .collect::<Vec<_>>()
            .join(", ")
    }
}

impl fmt::Display for Matched {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let role = self.focal_role.as_str();
        if self.attempted() == 0 {
            writeln!(
                f,
                "0 of {} {role}s attempted: {}",
                self.n_focal,
                self.tally(|unit| unit.pass.is_none())
            )?;
        }
        for line in &self.header {
            writeln!(f, "{line}")?;
        }
        writeln!(f)?;
        let width = self
            .passes
            .iter()
            .map(|pass| pass.name.len())
            .max()
            .unwrap_or(0)
            .max(4);
        let cases = format!("{role}s");
        writeln!(
            f,
            "{:<width$}  {cases:>8}  {:>8}  {:>9}",
            "pass", "matched", "unmatched"
        )?;
        for pass in &self.passes {
            if pass.ran {
                writeln!(
                    f,
                    "{:<width$}  {:>8}  {:>8}  {:>9}",
                    pass.name,
                    pass.cases,
                    pass.matched,
                    pass.unmatched + pass.discarded
                )?;
            } else {
                writeln!(f, "{:<width$}  not run, no {role} left", pass.name)?;
            }
        }
        writeln!(f, "\nMatched {} of {} {role}s", self.n_sets(), self.n_focal)?;
        if !self.unmatched.is_empty() {
            writeln!(f, "Unmatched {role}s by reason: {}", self.tally(|_| true))?;
        }
        Ok(())
    }
}
