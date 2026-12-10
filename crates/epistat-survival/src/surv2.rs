//! Timeline data turned into counting-process intervals: R's `Surv2` and the
//! conversion that `coxph`, `survfit` and `survcheck` run on it
//! (`survival:::surv2counting`, exported as `fromtimeline`).
//!
//! # Timeline data
//!
//! A timeline data set has one row for each observation of a subject: the
//! subject, the time, what was observed at that time (the status) and any
//! covariates. A subject seen $k$ times has $k$ rows. [`counting`] turns the
//! $k$ observations of a subject into $k - 1$ intervals, each from one
//! observation to the next, with the status found at the end of the interval
//! and the covariates and state of its beginning.
//!
//! # The rules
//!
//! These are `surv2counting`'s, in the order they are applied. Each is
//! checked against R, and the reasons for the ones that go beyond the help page
//! are in the code of `survival` and its `timeline` vignette.
//!
//! 1. The subject and time are never missing, and a subject has no two
//!    observations at the same time. Both are errors. The rows need not be
//!    sorted. They are put in order of subject and time, and the intervals
//!    come out in the order of the observation each begins at.
//! 2. An interval begins at observation $j$ and ends at $j + 1$, so a subject
//!    with one observation gives no interval, and the last observation of a
//!    subject gives only the end of an interval. Its covariates are never used.
//! 3. A missing covariate value in observation `j` is replaced by the most
//!    recent non-missing value of an earlier observation of the same subject,
//!    when `lvcf` is set (last value carried forward). A missing value of the
//!    first observation stays missing, and the last observation does not
//!    supply or receive a value.
//! 4. When the status is a set of states (`R`: a factor, whose first level
//!    means "no event at this time"), a missing status is taken to be that
//!    first level, 0. A subject whose data come from merging two tables often
//!    has missing status. With a binary status a missing value is kept, and
//!    the interval that ends at it is not complete: `survfit` and `coxph`
//!    remove it with their `na.action`. [`Counting::complete_rows`] lists
//!    the rows that remain.
//! 5. With [`Repeated::First`], only the first appearance in a subject of each
//!    state is kept, and every later one, adjacent or not, is turned into 0.
//!    This includes the first observation. With `Events` and `Collapse`
//!    nothing is changed here.
//! 6. The current state of a subject is the last non-zero status up to and
//!    including the observation an interval begins at. If every subject has
//!    a non-zero status at its first observation, the intervals carry that
//!    current state as [`Counting::istate`], the initial state of the
//!    interval, as `istate` of a multi-state fit. If every subject has 0 or a
//!    missing value there, there is no initial state, as in survival with
//!    competing risks. If some have one and some do not it is an error. A
//!    binary status cannot have an initial state, so a non-zero status
//!    at every first observation is an error.
//! 7. The status of an interval is the status of the observation it ends at.
//!    With [`Repeated::Collapse`] and an initial state, an interval whose
//!    status equals its own initial state is given status 0, since the
//!    subject stayed where it was. Without an initial state, `Collapse`
//!    changes nothing, although the help page of `Surv2` says that a repeated
//!    code is not a new event. That is what `surv2counting` does, and what is
//!    done here. [`Repeated::Events`] counts every repeat as an event.
//! 8. If no subject has more than one interval, the response has no start
//!    time, as `Surv(stop, status)`, and [`Counting::start`] is `None`. Every
//!    interval then starts at time 0 in the fit that follows. Otherwise it is
//!    `Surv(start, stop, status)`.
//!
//! The values of `Surv2` that are not accepted: `Surv2` reads a numeric status
//! of 1 and 2 as 0 and 1 (an old convention), and turns any other value into
//! missing with a warning. Both are errors here, so a status is 0 or 1 for
//! [`StatusKind::Binary`] and 0 to the number of states for
//! [`StatusKind::States`].
//!
//! # Missing values
//!
//! A missing status is `None`. A missing covariate is NaN on input, since
//! that is how a column arrives from R or a data frame, and `None` on output.
//! Times and subjects are never missing, and an infinite time is refused.
//!
//! # Algorithm
//!
//! A sort of the row numbers by (subject, time, row), a check of adjacent
//! pairs for repeated times, then one pass over the subjects for the status
//! rules and one pass per covariate. The intervals are put back in the order
//! of the rows they begin at by a second sort. Both sorts have a total order,
//! so the result does not depend on the number of threads.
//!
//! # References
//!
//! The `Surv2` and `fromtimeline` help pages and the `timeline` vignette of
//! the `survival` package, Therneau T. M., Grambsch P. M. (2000) Modeling
//! Survival Data, Springer.

use core::fmt;

use epistat_core::role::Role;
use epistat_core::{CodeOrder, Col, InputError, Table};
use rayon::slice::ParallelSliceMut;

use crate::check::{check_lengths, check_row_count};
use crate::error::{Error, Result};

pub(crate) mod engine;
pub(crate) use engine::*;

epistat_core::spec! {
    /// Timeline data, one row per observation of a subject, turned into
    /// counting-process intervals, R's `Surv2(time, event)` with `id`, as
    /// `coxph` and `survfit` read it: the subject, the time and the status
    /// by column name, what the status holds, and the covariates carried.
    ///
    /// [`apply`](Self::apply) gives the intervals as [`Counting`], each
    /// with the rows of the table it begins and ends at. A null status is
    /// a missing observation and a null covariate a missing value, as the
    /// [module documentation](self) says; a null subject or time is
    /// refused.
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_survival::surv2::{StatusKind, Surv2};
    ///
    /// let data = Table::builder()
    ///     .col("id", [1, 1, 1, 2, 2])
    ///     .col("day", [0.0, 3.0, 5.0, 0.0, 4.0])
    ///     .col("status", [0, 0, 1, 0, 0])
    ///     .build()?;
    /// let counting = Surv2::new("id", "day", "status", StatusKind::Binary).apply(&data)?;
    /// assert_eq!(counting.stop(), [3.0, 5.0, 4.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct Surv2 {
        required {
            /// The column of the subject.
            id / get_id: String as into, r "id";
            /// The column of the time of each observation.
            time / get_time: String as into, r "time";
            /// The column of the status observed, 0 for no event.
            event / get_event: String as into, r "event";
            /// What the status holds: an event or one of several states.
            kind / get_kind: StatusKind, r _;
        }
        optional {
            /// What a repeated status means.
            repeated / get_repeated: Repeated = Repeated::Collapse, r "repeated";
            /// Whether a covariate's last value is carried forward over a
            /// missing one, the last value carried forward of
            /// `fromtimeline`.
            keep_last_value / get_keep_last_value: bool = true, r _;
        }
        maybe {
            /// The covariate columns carried to the intervals, numeric.
            columns / get_columns: Vec<String> as list, r _;
        }
    }
}

impl Surv2 {
    /// The intervals of the timeline in `data`, whose rows are rows of
    /// `data`.
    ///
    /// # Errors
    ///
    /// An input error for a column that is missing or of the wrong kind, a
    /// null subject or time, and the errors of [`fit_data`](Self::fit_data).
    pub fn apply(&self, data: &Table<'_>) -> Result<Counting> {
        let id = Role::new("id", self.get_id()).code(data, CodeOrder::FirstSeen)?;
        let time = Role::new("time", self.get_time()).numeric(data)?;
        let status = Role::new("event", self.get_event())
            .keep_nulls()
            .event(data)?
            .into_status();
        let covariates = self
            .get_columns()
            .map(|names| {
                names
                    .iter()
                    .map(|name| {
                        let col = Role::new("columns", name).keep_nulls().numeric(data)?;
                        Ok((0..col.len())
                            .map(|i| {
                                if col.is_valid(i) {
                                    col.values()[i]
                                } else {
                                    f64::NAN
                                }
                            })
                            .collect::<Vec<f64>>())
                    })
                    .collect::<Result<Vec<Vec<f64>>>>()
            })
            .transpose()?
            .unwrap_or_default();
        let slices: Vec<&[f64]> = covariates.iter().map(Vec::as_slice).collect();
        self.fit_data(&Timeline {
            id: id.codes().values(),
            time: time.values(),
            status,
            covariates: &slices,
        })
    }

    /// The intervals of a timeline given as codes and slices, the engine
    /// of [`apply`](Self::apply). The specification's columns are not read.
    ///
    /// # Errors
    ///
    /// An input error when the columns differ in length, there are more
    /// rows than `u32::MAX`, a time is not finite, a status is outside its
    /// range, a subject has two observations at one time, the subjects
    /// disagree on having an initial state, or a binary status has one.
    pub fn fit_data(&self, timeline: &Timeline<'_>) -> Result<Counting> {
        counting(
            timeline,
            &TimelineOptions {
                status: *self.get_kind(),
                repeated: *self.get_repeated(),
                lvcf: *self.get_keep_last_value(),
            },
        )
    }
}

/// What the status column of a timeline holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum StatusKind {
    /// 0 for no event at that time and 1 for an event, `Surv2(time, 0/1)`.
    Binary,
    /// 0 for no event at that time and `1..=n` for the `n` states, a factor
    /// whose first level means no event. Missing values are taken as 0.
    States(u32),
}

/// What a repeated status means, `repeated` of `Surv2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum Repeated {
    /// Every repeat of a status is a new event, `repeated = TRUE`.
    Events,
    /// A status that equals the current state is not a new event,
    /// `repeated = FALSE`. It has an effect only with an initial state.
    Collapse,
    /// Only the first appearance of each state of a subject counts,
    /// `repeated = "first"`.
    First,
}

impl TimelineOptions {
    /// The options for a status of kind `status`, which has no default since
    /// it says what the column holds, with the defaults of `Surv2` and
    /// `fromtimeline`: [`Repeated::Collapse`] and the last value carried
    /// forward.
    #[must_use]
    pub const fn new(status: StatusKind) -> Self {
        Self {
            status,
            repeated: Repeated::Collapse,
            lvcf: true,
        }
    }
}

/// The intervals of a timeline, as columns of equal length.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Counting {
    pub(crate) id: Vec<u32>,
    pub(crate) start: Option<Vec<f64>>,
    pub(crate) stop: Vec<f64>,
    pub(crate) status: Vec<Option<u32>>,
    pub(crate) istate: Option<Vec<u32>>,
    pub(crate) covariates: Vec<Vec<Option<f64>>>,
    pub(crate) row: Vec<u32>,
    pub(crate) stop_row: Vec<u32>,
}

impl Counting {
    /// The subject of each interval.
    #[must_use]
    pub fn id(&self) -> &[u32] {
        &self.id
    }

    /// The start of each interval, `None` when no subject has more than one
    /// interval (rule 8).
    #[must_use]
    pub fn start(&self) -> Option<&[f64]> {
        self.start.as_deref()
    }

    /// The end of each interval.
    #[must_use]
    pub fn stop(&self) -> &[f64] {
        &self.stop
    }

    /// The status at the end of each interval, 0 for none, and `None` where it
    /// is missing.
    #[must_use]
    pub fn status(&self) -> &[Option<u32>] {
        &self.status
    }

    /// The state at the start of each interval, when the subjects have an
    /// initial state (rule 6).
    #[must_use]
    pub fn istate(&self) -> Option<&[u32]> {
        self.istate.as_deref()
    }

    /// The covariates of the observation each interval begins at, after the
    /// last value is carried forward if asked. One column per input column.
    #[must_use]
    pub fn covariates(&self) -> &[Vec<Option<f64>>] {
        &self.covariates
    }

    /// The input row each interval begins at. Ascending.
    #[must_use]
    pub fn row(&self) -> &[u32] {
        &self.row
    }

    /// The input row each interval ends at.
    #[must_use]
    pub fn stop_row(&self) -> &[u32] {
        &self.stop_row
    }
}

impl Counting {
    /// The value of `column`, one value per row of the input, at the input row
    /// of each row here.
    ///
    /// # Errors
    ///
    /// An input error when `column` has no value at some input row.
    pub fn gather<T: Copy>(&self, column: &[T]) -> Result<Vec<T>> {
        crate::expanded::gather(&self.row, column, "column")
    }
}

impl fmt::Display for Counting {
    /// The number of intervals and whether they start at a time of their
    /// own and in a state.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} intervals", self.len())?;
        if self.start.is_none() {
            f.write_str(", each from time 0")?;
        }
        if self.istate.is_some() {
            f.write_str(", with an initial state")?;
        }
        Ok(())
    }
}

impl Counting {
    /// One row per interval: `row` and `stop_row`, the rows it begins and
    /// ends at, `start` when the intervals have one, `stop`, `status`,
    /// `istate` when the subjects have one, and the covariates as
    /// `covariate_1`, `covariate_2` and so on, null where missing.
    ///
    /// # Panics
    ///
    /// Never: the columns have one length and distinct names.
    #[must_use]
    pub fn to_table(&self) -> Table<'static> {
        let mut builder = Table::builder()
            .col("row", self.row.clone())
            .col("stop_row", self.stop_row.clone());
        if let Some(start) = &self.start {
            builder = builder.col("start", start.clone());
        }
        builder = builder
            .col("stop", self.stop.clone())
            .col("status", Col::from_options(&self.status));
        if let Some(istate) = &self.istate {
            builder = builder.col("istate", istate.clone());
        }
        for (k, column) in self.covariates.iter().enumerate() {
            builder = builder.col(format!("covariate_{}", k + 1), Col::from_options(column));
        }
        builder
            .build()
            .expect("the columns have one length and distinct names")
    }

    /// The number of intervals.
    #[must_use]
    pub fn len(&self) -> usize {
        self.stop.len()
    }

    /// Whether there are no intervals.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.stop.is_empty()
    }

    /// The intervals with a status and every covariate present, which are the
    /// ones `coxph` and `survfit` keep under their default `na.action`, as
    /// indices into the columns, ascending.
    ///
    /// # Errors
    ///
    /// An input error when `status` or a column of `covariates` has another
    /// length than `stop`, or there are more intervals than `u32::MAX`.
    pub fn complete_rows(&self) -> Result<Vec<u32>> {
        let n = self.len();
        check_lengths(&[("stop", n), ("status", self.status.len())])?;
        for (k, c) in self.covariates.iter().enumerate() {
            if c.len() != n {
                return Err(Error::mismatch(format!(
                    "columns differ in length: covariate {k} has {} values against {n} in stop",
                    c.len()
                )));
            }
        }
        check_row_count(n)?;
        Ok((0..n)
            .filter(|&i| self.status[i].is_some() && self.covariates.iter().all(|c| c[i].is_some()))
            .map(index_u32)
            .collect())
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "the row count was checked to fit u32"
)]
fn index_u32(i: usize) -> u32 {
    i as u32
}

fn take<T: Copy>(v: &[T], perm: &[u32]) -> Vec<T> {
    perm.iter().map(|&i| v[i as usize]).collect()
}

/// The half-open ranges of the sorted observations that belong to one subject.
fn subject_bounds(order: &[u32], id: &[u32]) -> Vec<(usize, usize)> {
    let mut bounds = Vec::new();
    let mut a = 0;
    for p in 1..=order.len() {
        if p == order.len() || id[order[p] as usize] != id[order[a] as usize] {
            bounds.push((a, p));
            a = p;
        }
    }
    bounds
}
