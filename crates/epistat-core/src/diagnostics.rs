//! What a result records about how it was reached: convergence, separation,
//! fitted values at the boundary, skipped cells, dropped rows, and the
//! acceptances in force.
//!
//! Every fit carries one [`Diagnostics`]. A method fills in the concerns it
//! has and the [`Acceptances`] its options set. A concern that is present
//! and not accepted makes the call an error that carries the result (see
//! [`FitError`](crate::FitError)); an accepted one stays in the result and
//! is printed under it, so an accepted unconverged fit still says so.
//!
//! ```
//! use epistat_core::{Acceptances, Concern, Diagnostics, FitPolicy};
//!
//! let policy = FitPolicy::strict().accept_separation();
//! let diagnostics = Diagnostics::new(Acceptances::from(policy))
//!     .with_convergence(true, 7)
//!     .with_separation(vec!["parity[4]".to_owned()]);
//! assert_eq!(diagnostics.unaccepted(), None);
//! assert!(diagnostics.flags(Concern::Separation));
//! assert_eq!(
//!     diagnostics.to_string(),
//!     "converged in 7 iterations\n\
//!      separation in parity[4] (accepted: Separation::Accept)",
//! );
//!
//! let strict = Diagnostics::new(Acceptances::none()).with_convergence(false, 25);
//! assert_eq!(strict.unaccepted(), Some(Concern::NonConvergence));
//! ```

use core::fmt;

use crate::error::Concept;
use crate::policy::{Acceptances, Concern, Solver};

/// Whether an iterative fit converged, and after how many iterations.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Convergence {
    /// Whether the fit met its convergence criterion.
    pub converged: bool,
    /// The iterations it took, or ran before it stopped.
    pub iterations: usize,
}

impl Convergence {
    /// A fit that did or did not converge after `iterations` iterations.
    #[must_use]
    pub const fn new(converged: bool, iterations: usize) -> Self {
        Self {
            converged,
            iterations,
        }
    }
}

/// A cell of an estimate that failed or was refused: its key, the concept
/// of the failure and the reason in words.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SkippedCell {
    /// The cell, as the method names its cells, such as `"g=2004, t=2006"`.
    pub key: String,
    /// What went wrong, such as [`Concept::Separation`].
    pub concept: Concept,
    /// The failure in words, usually the message of the cell's error.
    pub reason: String,
}

impl SkippedCell {
    /// The cell `key`, which failed with `concept` for `reason`.
    #[must_use]
    pub fn new(key: impl Into<String>, concept: Concept, reason: impl Into<String>) -> Self {
        Self {
            key: key.into(),
            concept,
            reason: reason.into(),
        }
    }
}

impl fmt::Display for SkippedCell {
    /// `g=2004, t=2006 (fit.separation: separation in x)`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({}: {})", self.key, self.concept, self.reason)
    }
}

/// What a result records about how it was reached.
///
/// Each concern is recorded only where the method has it: a closed-form
/// estimator has no convergence, a model without a binary outcome or a
/// partial likelihood has no separation. [`Display`](fmt::Display) prints
/// one line per concern present, and nothing for a result with none.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct Diagnostics {
    convergence: Option<Convergence>,
    separation: Option<Vec<String>>,
    at_boundary: usize,
    skipped: Vec<SkippedCell>,
    rows_dropped: usize,
    almost_solved: usize,
    limit_reached: usize,
    off_table: f64,
    accepted: Acceptances,
}

impl Diagnostics {
    /// No concern recorded, with the acceptances `accepted` in force.
    #[must_use]
    pub const fn new(accepted: Acceptances) -> Self {
        Self {
            convergence: None,
            separation: None,
            at_boundary: 0,
            skipped: Vec::new(),
            rows_dropped: 0,
            almost_solved: 0,
            limit_reached: 0,
            off_table: 0.0,
            accepted,
        }
    }

    /// The same diagnostics with the convergence of an iterative fit.
    #[must_use]
    pub const fn with_convergence(mut self, converged: bool, iterations: usize) -> Self {
        self.convergence = Some(Convergence::new(converged, iterations));
        self
    }

    /// The same diagnostics with separation found, in the columns named by
    /// `columns`; an empty list where the method cannot name them.
    #[must_use]
    pub fn with_separation(mut self, columns: Vec<String>) -> Self {
        self.separation = Some(columns);
        self
    }

    /// The same diagnostics with `rows` rows whose fitted value lies on the
    /// boundary of the family's range, such as a fitted probability that is
    /// 0 or 1 to machine precision, where R warns "fitted probabilities
    /// numerically 0 or 1 occurred". This is recorded, not refused: it often
    /// comes with separation, which is a concern of its own.
    #[must_use]
    pub const fn with_fitted_at_boundary(mut self, rows: usize) -> Self {
        self.at_boundary = rows;
        self
    }

    /// The same diagnostics with one more failed or refused cell.
    #[must_use]
    pub fn with_skipped(mut self, cell: SkippedCell) -> Self {
        self.skipped.push(cell);
        self
    }

    /// The same diagnostics with `rows` rows left out for a null in a column
    /// a role reads.
    #[must_use]
    pub const fn with_rows_dropped(mut self, rows: usize) -> Self {
        self.rows_dropped = rows;
        self
    }

    /// The same diagnostics with `programs` optimisation programs that ended
    /// almost solved.
    #[must_use]
    pub const fn with_almost_solved(mut self, programs: usize) -> Self {
        self.almost_solved = programs;
        self
    }

    /// The same diagnostics with `searches` searches that stopped at a node
    /// or time limit before their solution was proved optimal.
    #[must_use]
    pub const fn with_limit_reached(mut self, searches: usize) -> Self {
        self.limit_reached = searches;
        self
    }

    /// The same diagnostics with `time` units of follow-up time off a rate
    /// table, in the unit of the data's time.
    #[must_use]
    pub const fn with_off_table(mut self, time: f64) -> Self {
        self.off_table = time;
        self
    }

    /// The same diagnostics with other acceptances in force.
    #[must_use]
    pub const fn with_accepted(mut self, accepted: Acceptances) -> Self {
        self.accepted = accepted;
        self
    }

    /// Whether and after how many iterations the fit converged, for an
    /// iterative fit.
    #[must_use]
    pub const fn convergence(&self) -> Option<Convergence> {
        self.convergence
    }

    /// Whether the fit converged: `None` for a fit that does not iterate.
    #[must_use]
    pub const fn converged(&self) -> Option<bool> {
        match self.convergence {
            Some(convergence) => Some(convergence.converged),
            None => None,
        }
    }

    /// The columns found separated, `Some` with an empty list where the
    /// method found separation and cannot name the columns, and `None` where
    /// it found none.
    #[must_use]
    pub fn separated(&self) -> Option<&[String]> {
        self.separation.as_deref()
    }

    /// The rows whose fitted value lies on the boundary of the family's
    /// range, 0 where the method does not count them.
    #[must_use]
    pub const fn fitted_at_boundary(&self) -> usize {
        self.at_boundary
    }

    /// The cells that failed or were refused, in the order the method
    /// visits its cells.
    #[must_use]
    pub fn skipped(&self) -> &[SkippedCell] {
        &self.skipped
    }

    /// The rows left out for a null.
    #[must_use]
    pub const fn rows_dropped(&self) -> usize {
        self.rows_dropped
    }

    /// The programs that ended almost solved.
    #[must_use]
    pub const fn almost_solved(&self) -> usize {
        self.almost_solved
    }

    /// The searches that stopped at a limit before their solution was
    /// proved optimal.
    #[must_use]
    pub const fn limit_reached(&self) -> usize {
        self.limit_reached
    }

    /// The follow-up time off a rate table, in the unit of the data's time.
    #[must_use]
    pub const fn off_table(&self) -> f64 {
        self.off_table
    }

    /// The acceptances in force.
    #[must_use]
    pub const fn accepted(&self) -> Acceptances {
        self.accepted
    }

    /// Whether `concern` is present in the result, accepted or not.
    #[must_use]
    pub fn flags(&self, concern: Concern) -> bool {
        match concern {
            Concern::NonConvergence => self.converged() == Some(false),
            Concern::Separation => self.separation.is_some(),
            Concern::CellFailure => !self.skipped.is_empty(),
            Concern::Solver => self.almost_solved > 0 || self.limit_reached > 0,
            Concern::Missing => self.rows_dropped > 0,
            Concern::OffTable => self.off_table > 0.0,
        }
    }

    /// The concerns present, in the order of [`Concern::ALL`].
    pub fn flagged(&self) -> impl Iterator<Item = Concern> + '_ {
        Concern::ALL
            .into_iter()
            .filter(|&concern| self.flags(concern))
    }

    /// The first concern present and not accepted: the reason the result is
    /// refused, if it is. Separation comes before non-convergence, since a
    /// separated fit usually stops without converging because of it; the
    /// other concerns follow in the order of [`Concern::ALL`].
    #[must_use]
    pub fn unaccepted(&self) -> Option<Concern> {
        self.unaccepted_all().into_iter().next()
    }

    /// Every concern present and not accepted, in the order of
    /// [`unaccepted`](Self::unaccepted): what a caller must accept, all at
    /// once, for the result to stand.
    #[must_use]
    pub fn unaccepted_all(&self) -> Vec<Concern> {
        REFUSAL_ORDER
            .into_iter()
            .filter(|&concern| self.flags(concern) && !self.is_accepted(concern))
            .collect()
    }

    /// Whether every case of `concern` present in the result is accepted.
    /// For [`Concern::Solver`] the almost solved programs and the searches
    /// stopped at a limit are accepted by separate values.
    fn is_accepted(&self, concern: Concern) -> bool {
        match concern {
            Concern::Solver => {
                let solver = self.accepted.solver();
                (self.almost_solved == 0 || solver.accepts_almost_solved())
                    && (self.limit_reached == 0 || solver.accepts_limit_reached())
            }
            _ => self.accepted.accepts(concern),
        }
    }

    /// The error concept of a refusal for `concern`: for
    /// [`Concern::Solver`], [`Concept::LimitReached`] when a search stopped
    /// at a limit is not accepted, [`Concept::AlmostSolved`] otherwise.
    pub(crate) fn concept(&self, concern: Concern) -> Concept {
        if concern == Concern::Solver
            && self.limit_reached > 0
            && !self.accepted.solver().accepts_limit_reached()
        {
            Concept::LimitReached
        } else {
            concern.concept()
        }
    }

    /// The option value that accepts what is present of `concern`: for
    /// [`Concern::Solver`], the value for the case not yet accepted, or the
    /// value in force once every case is.
    fn acceptance_one(&self, concern: Concern) -> String {
        if concern != Concern::Solver {
            return concern.acceptance().to_owned();
        }
        let solver = self.accepted.solver();
        if self.limit_reached > 0 && !solver.accepts_limit_reached() {
            Solver::AcceptLimitReached.to_string()
        } else if self.almost_solved > 0 && !solver.accepts_almost_solved() {
            Solver::AcceptAlmostSolved.to_string()
        } else {
            solver.to_string()
        }
    }

    /// Whether no concern is present.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.flagged().next().is_none()
    }

    /// The option values that accept `concern`, and with them, when
    /// `concern` is not accepted, those of every other concern not accepted,
    /// so that a refusal names all a caller must accept: such as
    /// `FitPolicy::accept_separation() with FitPolicy::accept_non_convergence()`.
    /// The two concerns a [`FitPolicy`](crate::FitPolicy) carries are named
    /// by its setter, the others by the option value.
    pub(crate) fn acceptance(&self, concern: Concern) -> String {
        let mut values = vec![self.refusal_acceptance(concern)];
        if !self.is_accepted(concern) {
            values.extend(
                self.unaccepted_all()
                    .into_iter()
                    .filter(|&other| other != concern)
                    .map(|other| self.refusal_acceptance(other)),
            );
        }
        values.join(" with ")
    }

    fn refusal_acceptance(&self, concern: Concern) -> String {
        match concern {
            Concern::NonConvergence => "FitPolicy::accept_non_convergence()".to_owned(),
            Concern::Separation => "FitPolicy::accept_separation()".to_owned(),
            _ => self.acceptance_one(concern),
        }
    }

    /// The line for `concern` without its acceptance, and, when `concern`
    /// is present and not accepted, the lines of every other concern not
    /// accepted after it; `None` where the concern is not present.
    pub(crate) fn describe(&self, concern: Concern) -> Option<String> {
        let mut lines = vec![self.describe_one(concern)?];
        if !self.is_accepted(concern) {
            lines.extend(
                self.unaccepted_all()
                    .into_iter()
                    .filter(|&other| other != concern)
                    .filter_map(|other| self.describe_one(other)),
            );
        }
        Some(lines.join(", and "))
    }

    /// The line for `concern` without its acceptance, or `None` where the
    /// concern is not present.
    fn describe_one(&self, concern: Concern) -> Option<String> {
        if !self.flags(concern) {
            return None;
        }
        Some(match concern {
            Concern::NonConvergence => {
                let iterations = self.convergence.map_or(0, |c| c.iterations);
                format!("did not converge after {}", count(iterations, "iteration"))
            }
            Concern::Separation => match self.separation.as_deref() {
                Some([]) | None => "separation".to_owned(),
                Some(columns) => format!("separation in {}", columns.join(", ")),
            },
            Concern::CellFailure => {
                let cells: Vec<String> = self.skipped.iter().map(ToString::to_string).collect();
                format!(
                    "{} failed: {}",
                    count(self.skipped.len(), "cell"),
                    cells.join("; ")
                )
            }
            Concern::Solver => {
                let mut cases = Vec::new();
                if self.almost_solved > 0 {
                    cases.push(format!(
                        "{} ended almost solved",
                        count(self.almost_solved, "program")
                    ));
                }
                match self.limit_reached {
                    0 => {}
                    1 => cases
                        .push("1 search stopped at a limit before proving optimality".to_owned()),
                    n => cases.push(format!(
                        "{n} searches stopped at a limit before proving optimality"
                    )),
                }
                cases.join(", ")
            }
            Concern::Missing => format!("{} left out for a null", count(self.rows_dropped, "row")),
            Concern::OffTable => format!(
                "{} of follow-up time, in the unit of the data's time, off the rate table",
                self.off_table
            ),
        })
    }
}

/// The order in which unaccepted concerns are named: separation before
/// non-convergence, the rest as in [`Concern::ALL`].
const REFUSAL_ORDER: [Concern; 6] = [
    Concern::Separation,
    Concern::NonConvergence,
    Concern::CellFailure,
    Concern::Solver,
    Concern::Missing,
    Concern::OffTable,
];

/// `1 cell`, `3 cells`.
fn count(n: usize, noun: &str) -> String {
    if n == 1 {
        format!("1 {noun}")
    } else {
        format!("{n} {noun}s")
    }
}

impl fmt::Display for Diagnostics {
    /// One line per concern present, each saying whether it was accepted,
    /// after a line on convergence where the fit iterated and a line on
    /// fitted values at the boundary where there are any.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut first = true;
        let mut line = |f: &mut fmt::Formatter<'_>, text: &str| {
            if !first {
                f.write_str("\n")?;
            }
            first = false;
            f.write_str(text)
        };
        if let Some(Convergence {
            converged: true,
            iterations,
        }) = self.convergence
        {
            line(
                f,
                &format!("converged in {}", count(iterations, "iteration")),
            )?;
        }
        if self.at_boundary > 0 {
            line(
                f,
                &format!("{} fitted at the boundary", count(self.at_boundary, "row")),
            )?;
        }
        for concern in self.flagged() {
            let text = self.describe_one(concern).unwrap_or_default();
            let status = if self.is_accepted(concern) {
                format!(" (accepted: {})", self.acceptance_one(concern))
            } else {
                " (not accepted)".to_owned()
            };
            line(f, &format!("{text}{status}"))?;
        }
        Ok(())
    }
}
