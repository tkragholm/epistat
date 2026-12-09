//! What a result records about how it was reached: convergence, separation,
//! skipped cells, dropped rows, and the acceptances in force.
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
use crate::policy::{Acceptances, Concern};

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
    skipped: Vec<SkippedCell>,
    rows_dropped: usize,
    almost_solved: usize,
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
            skipped: Vec::new(),
            rows_dropped: 0,
            almost_solved: 0,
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
            Concern::Solver => self.almost_solved > 0,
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

    /// The first concern present and not accepted, in the order of
    /// [`Concern::ALL`]: the reason the result is refused, if it is.
    #[must_use]
    pub fn unaccepted(&self) -> Option<Concern> {
        self.flagged()
            .find(|&concern| !self.accepted.accepts(concern))
    }

    /// Whether no concern is present.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.flagged().next().is_none()
    }

    /// The line for `concern` without its acceptance, or `None` where the
    /// concern is not present.
    pub(crate) fn describe(&self, concern: Concern) -> Option<String> {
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
            Concern::Solver => format!(
                "{} ended almost solved",
                count(self.almost_solved, "program")
            ),
            Concern::Missing => format!(
                "{} left out for a null",
                count(self.rows_dropped, "row")
            ),
            Concern::OffTable => format!("{} of follow-up time off the rate table", self.off_table),
        })
    }
}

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
    /// after a line on convergence where the fit iterated.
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
            line(f, &format!("converged in {}", count(iterations, "iteration")))?;
        }
        for concern in self.flagged() {
            let text = self.describe(concern).unwrap_or_default();
            let status = if self.accepted.accepts(concern) {
                format!(" (accepted: {})", concern.acceptance())
            } else {
                " (not accepted)".to_owned()
            };
            line(f, &format!("{text}{status}"))?;
        }
        Ok(())
    }
}
