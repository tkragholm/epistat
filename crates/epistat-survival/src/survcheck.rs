//! Structural checks of follow-up data that has several rows per subject:
//! overlaps, gaps, jumps and teleports, the transitions seen, and the state
//! each row starts in. The checks of R's `survival::survcheck`.
//!
//! [`check`](fn@check) reads a [`SurvData`] with an id column and reports. It does
//! not refuse anything, and [`SurvcheckReport::enforce`] turns a report into an
//! error under a [`Policy`], so each estimator can decide what it tolerates.
//!
//! # What the flags mean
//!
//! The rows of one subject are put in time order, by stop, then start. Each
//! row after the first is compared with the row before it. The state a row is
//! in is the status of the nearest earlier row of that subject that ended in
//! an event, so a censored row does not change the state, and the first row of
//! a subject is in its `istate` (0 when there is none). A row is flagged by
//! at most one of four labels.
//!
//! - **Overlap.** The row starts before the previous row stopped, so the
//!   subject is at risk twice over a stretch of time. Counted whatever the
//!   states.
//! - **Gap.** The row starts after the previous row stopped, and its `istate`
//!   agrees with the state the previous rows led to. The subject was not
//!   observed in between, which is legitimate for a subject who is out of the
//!   data for a while.
//! - **Jump.** As a gap, but the `istate` disagrees. The subject changed
//!   state while unobserved.
//! - **Teleport.** The row starts exactly when the previous one stopped, but
//!   its `istate` disagrees with the state reached. The subject changed
//!   state without any event being recorded.
//!
//! Without an `istate` column and with a start column, each row is taken to
//! be in the state the earlier rows led to, so there are no jumps and no
//! teleports. Without a start column the rows are right-censored follow-up and
//! every row starts at time 0, so a second row of a subject is an overlap
//! whenever the row before it stopped after time 0.
//!
//! Times are compared exactly. Times that differ by rounding error are made
//! equal beforehand by the tie rule of [`crate::timefix`], as `survcheck` in
//! R applies `aeqSurv` before it checks. A caller that skips the rule asks for
//! exact comparisons.
//!
//! # The transitions
//!
//! [`SurvcheckReport::transitions`] counts, for each pair of the state a row starts
//! in and the status it ends with, the rows with an event and the last row of
//! each subject. A subject's last row counts as a transition to 0 when it
//! ends censored, so the table includes censoring, as in R. The state a row
//! starts in is its given `istate` where there is one. With a start column and
//! no `istate` it is the state reached by the earlier rows, and with neither
//! it is 0. Pairs with a count of zero are absent. In `from`, 0 is "not
//! given", which R calls `(s0)`. In `to`, 0 is censoring.
//!
//! # Algorithm
//!
//! A permutation of the row numbers is sorted by the key (id, stop, start,
//! row), with start taken as 0 when there is no start column. The key is
//! unique, so the order does not depend on the sort algorithm or on the number
//! of threads, and the sort runs in parallel. One pass over the sorted rows
//! then carries the previous stop and the current state along each subject's
//! rows, labels the row, resolves its state and counts the transition. The
//! labels and states are written by row, so the lists come out in ascending
//! row order without another sort. The pass is sequential, which costs about
//! as much as reading the columns.
//!
//! R orders the rows of one subject by stop and then start, so a row that
//! lies inside a longer one is compared with the row before it in that order.
//! The same order is used here, since it decides which rows are flagged.
//!
//! # Memory
//!
//! The permutation, the state of each row and the label of each row take 9
//! bytes per row, 90 MB at $10^7$ rows. The row lists of the four flags are not
//! capped. Each row has at most one label, so together they are at most 4
//! bytes per row, the size of the data's own id column, and a cap would make
//! the counts and the report disagree.
//!
//! # Ids
//!
//! The ids in a report are the caller's own id codes, read back through
//! [`SurvData::id_levels`]. They are listed in ascending order of code.
//!
//! # Rows of weight 0
//!
//! The check reads all rows, including rows of weight 0, since the structure
//! of a subject's follow-up does not depend on case weights.
//!
//! # References
//!
//! Therneau TM. survival: Survival Analysis. R package, `survcheck()`, the
//! definitions of overlap, gap, jump and teleport and of the transitions
//! table (version 3.8-12). The code here is written from those definitions
//! and checked against the package on the cases in the test suite.

use core::fmt;
use std::cmp::Ordering;
use std::collections::HashMap;

use epistat_core::{CodeOrder, Missing, Table as DataTable};
use rayon::prelude::*;

use crate::bind::{self, Kept, Roles};
use crate::error::{Error, Result};
use crate::surv::{Surv, SurvData};

pub(crate) mod engine;
pub(crate) use engine::*;

epistat_core::spec! {
    /// The structural checks of follow-up with several rows per subject, R's
    /// `survcheck(Surv(tstart, tstop, state) ~ 1, data, id, istate)`: the
    /// outcome, the subject and the starting state by column name.
    ///
    /// [`apply`](Self::apply) gives a [`SurvcheckReport`] and refuses
    /// nothing; [`SurvcheckReport::enforce`] turns it into an error under a
    /// [`Policy`]. Its rows are rows of the table, and its ids the codes of
    /// the id column in the specification's code order.
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_survival::Surv;
    /// use epistat_survival::survcheck::Survcheck;
    ///
    /// let data = Table::builder()
    ///     .col("id", [1, 1, 2])
    ///     .col("start", [0.0, 1.0, 0.0])
    ///     .col("stop", [2.0, 3.0, 4.0])
    ///     .col("state", [0, 1, 1])
    ///     .build()?;
    /// let surv = Surv::right("stop", "state").entry("start");
    /// let report = Survcheck::new(surv, "id").apply(&data)?;
    /// assert_eq!(report.overlap().rows(), [1]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct Survcheck {
        required {
            /// The outcome: the exit time, the entry time and the state
            /// reached, 0 for censored.
            surv / get_surv: Surv, r "formula";
            /// The column of the subject.
            id / get_id: String as into, r "id";
        }
        optional {
            /// What a null in a column a role reads does. A row left out
            /// is not checked.
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// The order in which the subjects are numbered.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the state each subject starts in, 0 for none.
            istate / get_istate: String as into, r "istate";
        }
    }
}

impl Survcheck {
    /// The checks of the follow-up in `data`.
    ///
    /// # Errors
    ///
    /// An input error for a column that is missing, of the wrong kind or
    /// null, and the errors of building the follow-up: an entry not below
    /// its exit, a status above the codes.
    pub fn apply(&self, data: &DataTable<'_>) -> Result<SurvcheckReport> {
        let roles = Roles {
            surv: Some(self.get_surv()),
            id: Some(self.get_id()),
            istate: self.get_istate().map(String::as_str),
            order: *self.get_code_order(),
            ..Roles::default()
        };
        let kept = Kept::rows(data, &roles.columns(), *self.get_missing(), None)?;
        let bound = bind::bind(&roles, kept.table(data), None)?;
        let mut report = check(&bound.data()?)?;
        for flag in [
            &mut report.overlap,
            &mut report.gap,
            &mut report.jump,
            &mut report.teleport,
        ] {
            kept.to_source(&mut flag.rows);
        }
        Ok(report)
    }
}

/// The rows and subjects that one flag marks.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Flagged {
    pub(crate) rows: Vec<u32>,
    pub(crate) ids: Vec<u32>,
    /// The id code of the subject of the first row, as the caller gave it.
    first_id: u32,
}

impl Flagged {
    /// Row numbers from 0 in the order of the input, ascending. The row is
    /// the one that starts the interval compared with the one before it.
    #[must_use]
    pub fn rows(&self) -> &[u32] {
        &self.rows
    }

    /// The id codes of the subjects with a flagged row, as the caller gave
    /// them, ascending.
    #[must_use]
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }
}

impl Flagged {
    /// The number of flagged rows.
    #[must_use]
    pub fn count(&self) -> usize {
        self.rows.len()
    }
}

/// The number of rows that start in one state and end in one status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Transition {
    pub(crate) from: u32,
    pub(crate) to: u32,
    pub(crate) count: usize,
}

impl Transition {
    /// The state the row starts in, 0 when it is not given.
    #[must_use]
    pub const fn from(&self) -> u32 {
        self.from
    }

    /// The status the row ends with, 0 for censored.
    #[must_use]
    pub const fn to(&self) -> u32 {
        self.to
    }

    /// The number of rows.
    #[must_use]
    pub const fn count(&self) -> usize {
        self.count
    }
}

/// What [`check`](fn@check) found.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct SurvcheckReport {
    pub(crate) overlap: Flagged,
    pub(crate) gap: Flagged,
    pub(crate) jump: Flagged,
    pub(crate) teleport: Flagged,
    pub(crate) transitions: Vec<Transition>,
    pub(crate) istate: Vec<u32>,
    pub(crate) n_ids: usize,
}

impl SurvcheckReport {
    /// Rows that start before the row before them stopped.
    #[must_use]
    pub const fn overlap(&self) -> &Flagged {
        &self.overlap
    }

    /// Rows that start after the row before them stopped, in the expected
    /// state.
    #[must_use]
    pub const fn gap(&self) -> &Flagged {
        &self.gap
    }

    /// Rows that start after the row before them stopped, in another state.
    #[must_use]
    pub const fn jump(&self) -> &Flagged {
        &self.jump
    }

    /// Rows that start when the row before them stopped, in another state.
    #[must_use]
    pub const fn teleport(&self) -> &Flagged {
        &self.teleport
    }

    /// The transitions, by `from` and then `to`, with a count above zero.
    #[must_use]
    pub fn transitions(&self) -> &[Transition] {
        &self.transitions
    }

    /// The state each row is in at its start, by row: the state the earlier
    /// rows of the subject led to, or the given `istate` for a subject's
    /// first row. 0 for a first row without one.
    #[must_use]
    pub fn istate(&self) -> &[u32] {
        &self.istate
    }

    /// The number of distinct ids.
    #[must_use]
    pub const fn n_ids(&self) -> usize {
        self.n_ids
    }
}

impl SurvcheckReport {
    /// The number of transitions to an event, which leaves out censoring.
    #[must_use]
    pub fn n_transitions(&self) -> usize {
        self.transitions
            .iter()
            .filter(|t| t.to != 0)
            .map(|t| t.count)
            .sum()
    }

    /// Whether any flag marks a row.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        [&self.overlap, &self.gap, &self.jump, &self.teleport]
            .iter()
            .all(|flag| flag.rows.is_empty())
    }

    /// Apply a policy to the report.
    ///
    /// # Errors
    ///
    /// An input error under [`Policy::Strict`] when there is an overlap, a
    /// jump or a teleport. The message names the flag of the lowest row among
    /// them, that row, its subject's dense id code and the number of rows with
    /// that flag.
    pub fn enforce(&self, policy: Policy) -> Result<()> {
        if policy == Policy::Report {
            return Ok(());
        }
        let first = [
            ("overlap", &self.overlap),
            ("jump", &self.jump),
            ("teleport", &self.teleport),
        ]
        .into_iter()
        .filter_map(|(name, flag)| Some((flag.rows.first().copied()?, name, flag)))
        .min_by_key(|&(row, ..)| row);
        let Some((row, name, flag)) = first else {
            return Ok(());
        };
        let id = flag.first_id;
        Err(Error::inconsistent(format!(
            "follow-up of one subject is inconsistent: {count} rows with {name}, first at row {row} \
             (id code {id}); multi-state data allows gaps only",
            count = flag.count(),
        )))
    }
}

impl fmt::Display for SurvcheckReport {
    /// The number of subjects, the rows of each flag and the transitions.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} subjects; overlap {}, gap {}, jump {}, teleport {}",
            self.n_ids,
            self.overlap.count(),
            self.gap.count(),
            self.jump.count(),
            self.teleport.count()
        )?;
        for t in &self.transitions {
            write!(f, "\n{} -> {}: {}", t.from, t.to, t.count)?;
        }
        Ok(())
    }
}

impl SurvcheckReport {
    /// The transitions, one row each: `from`, `to` and `count`.
    ///
    /// # Panics
    ///
    /// Never: the columns have one length and distinct names.
    #[must_use]
    pub fn to_table(&self) -> DataTable<'static> {
        let count: Vec<u64> = self.transitions.iter().map(|t| t.count as u64).collect();
        DataTable::builder()
            .col(
                "from",
                self.transitions
                    .iter()
                    .map(|t| t.from)
                    .collect::<Vec<u32>>(),
            )
            .col(
                "to",
                self.transitions.iter().map(|t| t.to).collect::<Vec<u32>>(),
            )
            .col("count", count)
            .build()
            .expect("the columns have one length and distinct names")
    }
}

/// What a caller tolerates in a report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Policy {
    /// Everything is reported and nothing is an error. For binary status,
    /// which `survival` accepts as it is.
    Report,
    /// Overlaps, jumps and teleports are errors and gaps are allowed. For
    /// multi-state data.
    Strict,
}

impl Policy {
    /// The policy for these data: [`Policy::Strict`] when the status has more
    /// than one event code, and [`Policy::Report`] for a binary status.
    #[must_use]
    pub fn for_data(data: &SurvData<'_>) -> Self {
        if data.followup().n_codes() > 1 {
            Self::Strict
        } else {
            Self::Report
        }
    }
}

/// How a row relates to the row before it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Label {
    None,
    Overlap,
    Gap,
    Jump,
    Teleport,
}

impl Label {
    fn slot(self) -> Option<usize> {
        match self {
            Self::None => None,
            Self::Overlap => Some(0),
            Self::Gap => Some(1),
            Self::Jump => Some(2),
            Self::Teleport => Some(3),
        }
    }
}

/// Times are finite when the data was built, so they are totally ordered.
/// Zero and negative zero compare equal, as they do in R.
fn compare_times(a: f64, b: f64) -> Ordering {
    a.partial_cmp(&b)
        .expect("times are finite when a SurvData is built")
}

/// The state a row is taken to start in: the given one, else the state
/// reached when there is a start column, else 0.
fn from_state(given: Option<&[u32]>, start: Option<&[f64]>, resolved: &[u32], row: usize) -> u32 {
    match (given, start) {
        (Some(g), _) => g[row],
        (None, Some(_)) => resolved[row],
        (None, None) => 0,
    }
}

/// Counts of (from, to) pairs. A dense table while it stays small, a map when
/// the number of codes is large.
enum Table {
    Dense { width: usize, counts: Vec<usize> },
    Sparse(HashMap<(u32, u32), usize>),
}

impl Table {
    const DENSE_LIMIT: usize = 1 << 16;

    fn new(n_codes: u32) -> Self {
        let width = n_codes as usize + 1;
        match width.checked_mul(width) {
            Some(cells) if cells <= Self::DENSE_LIMIT => Self::Dense {
                width,
                counts: vec![0; cells],
            },
            _ => Self::Sparse(HashMap::new()),
        }
    }

    fn add(&mut self, from: u32, to: i32) {
        let to = u32::try_from(to).expect("status is at least 0");
        match self {
            Self::Dense { width, counts } => counts[from as usize * *width + to as usize] += 1,
            Self::Sparse(map) => *map.entry((from, to)).or_insert(0) += 1,
        }
    }

    /// The last row of a subject counts as a transition when it is censored.
    /// An event row was counted when it was visited.
    fn end_of_subject(&mut self, status: i32, from: u32) {
        if status == 0 {
            self.add(from, 0);
        }
    }

    fn into_sorted(self) -> Vec<Transition> {
        match self {
            Self::Dense { width, counts } => counts
                .iter()
                .enumerate()
                .filter(|&(_, &count)| count > 0)
                .map(|(cell, &count)| Transition {
                    from: u32::try_from(cell / width).expect("below n_codes + 1"),
                    to: u32::try_from(cell % width).expect("below n_codes + 1"),
                    count,
                })
                .collect(),
            Self::Sparse(map) => {
                let mut all: Vec<Transition> = map
                    .into_iter()
                    .map(|((from, to), count)| Transition { from, to, count })
                    .collect();
                all.sort_unstable_by_key(|t| (t.from, t.to));
                all
            }
        }
    }
}

#[cfg(test)]
mod tests;
