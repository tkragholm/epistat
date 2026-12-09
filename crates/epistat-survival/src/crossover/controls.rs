//! Control persons for the case-time-control and case-case-time-control
//! designs, sampled at the date of each case, and the windows of cases and
//! controls together.
//!
//! # Algorithm
//!
//! For each case event on day $t$, [`sample_controls`] draws `per_case`
//! distinct people from the candidates with the same matching key who are
//! under observation on day `t` ($\text{start} \le t \le \text{end}$) and are not the case's
//! own person, and who meet the [`ControlRule`]:
//!
//! - [`ControlRule::EventFree`], the case-time-control design \[1\]: no event
//!   on or before $t$, as in risk-set sampling. A person may be a control for
//!   several cases and may become a case later.
//! - [`ControlRule::FutureCases`], the case-case-time-control design \[2\]: a
//!   first event after $t + \text{gap}$, so the controls are people who become cases
//!   later, whose exposure at $t$ is not yet changed by their own event.
//!
//! The draw is uniform over the eligible candidates and without replacement
//! within a case. The candidates of a key are sorted by their first event, so
//! those without an event by $t$ (or by $t + \text{gap}$) are a suffix found by
//! binary search; within it a candidate is drawn at random and kept when it is
//! under observation on $t$ and not drawn already. After $64 + 16 m$
//! draws without enough controls, with $m$ the value of `per_case`, the eligible candidates are listed and the
//! rest are drawn from the list, which is uniform as well. Each case has its
//! own stream, `replicate_seed(seed, case)`, so the controls do not depend on
//! the number of threads. A case with fewer eligible candidates than
//! `per_case` gets all of them and is listed in [`Controls::cases_short`].
//!
//! [`case_time_control_windows`] builds the windows of the case events and of
//! their controls in one [`Windows`], the cases' sets first, and the group of
//! each window for [`super::case_time_control_design`].
//!
//! # References
//!
//! 1. Suissa S. The case-time-control design. Epidemiology 1995;6(3):248-53.
//! 2. Wang S, Linkletter C, Maclure M, Dore D, Mor V, Buka S, et al. Future
//!    cases as present controls to adjust for exposure trend bias in
//!    case-only studies. Epidemiology 2011;22(4):568-74.

use epistat_core::{Col, Day, InputError};
use epistat_rng::{Stream, replicate_seed};
use rayon::prelude::*;

use super::{Observation, Referent, Windows, build_windows};
use crate::check::check_lengths;
use crate::error::{Error, Result};
use epistat_core::Seed;

pub(crate) mod engine;
pub(crate) use engine::*;

/// Who may serve as the control of a case event on day $t$.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ControlRule {
    /// People without an event on or before $t$: the case-time-control
    /// design.
    EventFree,
    /// People whose first event is after `t + gap`: the case-case-time-control
    /// design, with future cases as controls.
    FutureCases {
        /// The days after $t$ within which a first event rules a person out,
        /// at least 0.
        gap: i64,
    },
}

/// The sampled controls, one entry per control, in the order of the cases.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Controls {
    pub(crate) case: Vec<u32>,
    pub(crate) id: Vec<u32>,
    pub(crate) day: Vec<Day>,
    pub(crate) start: Vec<Day>,
    pub(crate) end: Vec<Day>,
    pub(crate) cases_short: Vec<u32>,
}

impl Controls {
    /// The position of the control's case event in the input.
    #[must_use]
    pub fn case(&self) -> &[u32] {
        &self.case
    }

    /// The id of the control's person.
    #[must_use]
    pub fn id(&self) -> &[u32] {
        &self.id
    }

    /// The index day, the day of the case event.
    #[must_use]
    pub fn day(&self) -> &[Day] {
        &self.day
    }

    /// The control's first observed day.
    #[must_use]
    pub fn start(&self) -> &[Day] {
        &self.start
    }

    /// The control's last observed day.
    #[must_use]
    pub fn end(&self) -> &[Day] {
        &self.end
    }

    /// The case events with fewer than `per_case` controls.
    #[must_use]
    pub fn cases_short(&self) -> &[u32] {
        &self.cases_short
    }
}

impl Controls {
    /// The number of controls.
    #[must_use]
    pub fn len(&self) -> usize {
        self.case.len()
    }

    /// Whether there is no control.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.case.is_empty()
    }
}

/// The candidates of one key, sorted by first event with `None` last.
struct Group {
    key: u64,
    /// Candidate positions.
    members: Vec<usize>,
    /// The first event of each member as a day count, `i64::MAX` for none.
    first: Vec<i64>,
}

/// $k$ distinct members of `pool` that pass `ok`, uniformly, or all that pass
/// when fewer do.
fn draw(pool: &[usize], k: usize, ok: &impl Fn(usize) -> bool, seed: Seed) -> Vec<usize> {
    let mut rng = Stream::seeded(seed);
    let mut chosen: Vec<usize> = Vec::with_capacity(k);
    if pool.is_empty() {
        return chosen;
    }
    let mut tries = 64 + 16 * k;
    while chosen.len() < k && tries > 0 {
        tries -= 1;
        let i = pool[rng.below(pool.len())];
        if ok(i) && !chosen.contains(&i) {
            chosen.push(i);
        }
    }
    if chosen.len() < k {
        let mut rest: Vec<usize> = pool
            .iter()
            .copied()
            .filter(|&i| ok(i) && !chosen.contains(&i))
            .collect();
        while chosen.len() < k && !rest.is_empty() {
            let j = rng.below(rest.len());
            chosen.push(rest.swap_remove(j));
        }
    }
    chosen
}

/// The windows of a case-time-control or case-case-time-control analysis:
/// those of the case events, with their observation, and those of the
/// controls at their index days, built alike.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct CaseTimeControlWindows {
    pub(crate) windows: Windows,
    pub(crate) case_group: Vec<bool>,
}

impl CaseTimeControlWindows {
    /// The windows. Sets `0..n_cases` are the case events, in their order,
    /// and set `n_cases + k` is control `k`.
    #[must_use]
    pub const fn windows(&self) -> &Windows {
        &self.windows
    }

    /// For each window, whether it belongs to a case's set.
    #[must_use]
    pub fn case_group(&self) -> &[bool] {
        &self.case_group
    }
}
