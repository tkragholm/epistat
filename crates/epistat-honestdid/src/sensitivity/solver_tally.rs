//! Counts of the conic programs that needed a second attempt or that Clarabel
//! reports as `AlmostSolved`.
//!
//! Each public computation creates a [`SolverCounter`] and passes it down to the
//! functions that solve programs, which cannot be called without one. The
//! counter is a pair of atomic integers behind an `Arc`, so rayon closures and
//! workspaces share it by reference or by clone, and the totals do not depend on
//! the order threads finish in. Two computations use two counters and do not
//! see each other's programs.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use clarabel::solver::SolverStatus;

#[derive(Debug, Default)]
struct Tally {
    retried: AtomicU64,
    almost_solved: AtomicU64,
}

/// How many Clarabel programs a computation solved in a degraded way.
///
/// A program is retried when the first attempt ends in `NumericalError` or
/// `InsufficientProgress`. The retry uses a larger static regularisation, more
/// iterations and tolerances of `1e-6` (smoothness cones) or `1e-7`
/// (relative-magnitude programs), so a retried program is solved to that
/// accuracy rather than Clarabel's default `1e-8`. A program is
/// `AlmostSolved` when Clarabel stops at its reduced tolerances without
/// reaching the full ones, and its solution is used as it is. A retried program
/// that then ends `AlmostSolved` is counted in both fields.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SolverCounts {
    /// Programs that needed the retry.
    pub retried: usize,
    /// Programs whose final status was `AlmostSolved`.
    pub almost_solved: usize,
}

/// The tally of one computation. Clones share the same counts.
///
/// A [`child`](Self::child) counts the programs of one part of the
/// computation, such as one row of a summary, and adds each of them to its
/// ancestors' counts as well.
#[derive(Debug, Clone)]
pub(crate) struct SolverCounter(Vec<Arc<Tally>>);

impl Default for SolverCounter {
    fn default() -> Self {
        Self::new()
    }
}

impl SolverCounter {
    pub(crate) fn new() -> Self {
        Self(vec![Arc::new(Tally::default())])
    }

    /// A counter of its own whose programs this counter also counts.
    pub(crate) fn child(&self) -> Self {
        let mut tallies = Vec::with_capacity(self.0.len() + 1);
        tallies.push(Arc::new(Tally::default()));
        tallies.extend(self.0.iter().cloned());
        Self(tallies)
    }

    pub(crate) fn note_retry(&self) {
        for tally in &self.0 {
            tally.retried.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn note_status(&self, status: SolverStatus) {
        if matches!(status, SolverStatus::AlmostSolved) {
            for tally in &self.0 {
                tally.almost_solved.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    pub(crate) fn counts(&self) -> SolverCounts {
        let Some(own) = self.0.first() else {
            return SolverCounts::default();
        };
        SolverCounts {
            retried: usize::try_from(own.retried.load(Ordering::Relaxed)).unwrap_or(usize::MAX),
            almost_solved: usize::try_from(own.almost_solved.load(Ordering::Relaxed))
                .unwrap_or(usize::MAX),
        }
    }
}

impl SolverCounts {
    /// The counts of `self` and `other` together.
    #[must_use]
    pub const fn plus(self, other: Self) -> Self {
        Self {
            retried: self.retried.saturating_add(other.retried),
            almost_solved: self.almost_solved.saturating_add(other.almost_solved),
        }
    }
}
