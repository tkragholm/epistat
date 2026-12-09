//! Merging adjacent intervals of one subject: R's `survival::survcondense`.
//!
//! [`condense`] undoes the rows that [`crate::split::split`] and
//! [`crate::tmerge`] add. Two rows of one subject are merged when the second
//! starts exactly where the first stops and the caller's covariate key is the
//! same on both. The merged row runs from the start of the first to the stop
//! of the second and has the status of the second. A run of rows that each
//! meet the next is merged into one.
//!
//! # The covariate key
//!
//! The caller gives one `u64` per row. Rows are merged only if their keys are
//! equal, so the key is whatever the caller wants to stay constant: a code of
//! the covariate values, a hash, or the index of the row in a table of
//! distinct covariate rows. Values that `survcondense` takes from the formula
//! and from `weights` belong in the key.
//!
//! # Events
//!
//! `survcondense` compares covariates and times only. It does not look at the
//! status of the first row of a pair, so a row that ended in an event is
//! merged into the next one when the covariates match and its event is lost.
//! [`CondenseOptions::merge_over_events`] chooses. With `true` the rule is
//! R's. With `false` a row that ended in an event is never merged into the next
//! row, so every event survives, and a row without an event is merged into a
//! next row that has one. There is no default, since both are defensible and
//! one of them silently drops events.
//!
//! # Order and ties
//!
//! The rows of one subject are put in order of stop, and rows with the same
//! stop in the order of the input, as R's `order(id, stop)`. The pair
//! compared are neighbours in that order. The rows kept come out in the order
//! of the input, each with its row number, as R keeps the rows of the data
//! frame that survive. Times are compared exactly.
//!
//! # Algorithm
//!
//! A sort of the row numbers by (id, stop, row), then one pass over the sorted
//! rows that marks each row merged into its successor and carries the start of
//! a run forward to its last row.
//!
//! # References
//!
//! The `survcondense` help page of the `survival` package.

use core::fmt;

use epistat_core::{CodeOrder, Missing, Table};
use epistat_linalg::design::Terms;
use rayon::slice::ParallelSliceMut;

use crate::bind::{self, Kept, Roles};
use crate::check::{check_lengths, check_row_count};
use crate::error::{Error, Result};
use crate::surv::{Surv, SurvData};

pub(crate) mod engine;
pub(crate) use engine::*;

/// Whether a row that ended in an event is merged into the next row of its
/// subject. See the [module documentation](self).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum EventMerge {
    /// Merged when the covariates match, its event lost, as `survcondense`
    /// does.
    Over,
    /// Never merged into the next row, so every event survives.
    Keep,
}

epistat_core::spec! {
    /// Adjacent rows of one subject merged when their covariates agree, R's
    /// `survcondense(Surv(tstart, tstop, status) ~ x, data, id)`: the
    /// outcome with its entry column, the subject and the covariates by
    /// column name, and whether a row with an event is merged.
    ///
    /// [`apply`](Self::apply) gives the rows kept as [`Condensed`], each
    /// with its row of the table. There is no default for
    /// [`rule`](Self::rule), since one choice drops events silently.
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_survival::Surv;
    /// use epistat_survival::condense::{Condense, EventMerge};
    ///
    /// let data = Table::builder()
    ///     .col("id", [1, 1, 2])
    ///     .col("start", [0.0, 2.0, 0.0])
    ///     .col("stop", [2.0, 5.0, 4.0])
    ///     .col("status", [0, 1, 1])
    ///     .col("x", [1.0, 1.0, 0.0])
    ///     .build()?;
    /// let surv = Surv::right("stop", "status").entry("start");
    /// let rows = Condense::new(surv, "id", EventMerge::Keep).terms("x").apply(&data)?;
    /// assert_eq!(rows.row, [1, 2]);
    /// assert_eq!(rows.start, [0.0, 0.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct Condense {
        required {
            /// The outcome: the exit time, the entry time and the status.
            surv / get_surv: Surv, r "formula";
            /// The column of the subject.
            id / get_id: String as into, r "id";
            /// Whether a row that ended in an event is merged into the next.
            rule / get_rule: EventMerge, r _;
        }
        optional {
            /// What a null in a column a role reads does. A row left out
            /// is not merged and does not come back.
            missing / get_missing: Missing = Missing::Error, r "na.action";
        }
        maybe {
            /// The covariates that must agree for two rows to merge; their
            /// columns are compared as they are, not as a design. Without
            /// them every pair of adjacent rows merges.
            terms / get_terms: Terms as into, r "formula";
        }
    }
}

impl Condense {
    /// The rows of `data` left after merging, whose [`row`](Condensed::row)
    /// is a row of `data`.
    ///
    /// # Errors
    ///
    /// An input error for a column that is missing, of the wrong kind or
    /// null, an outcome without an entry column, and the errors of
    /// [`fit_data`](Self::fit_data).
    pub fn apply(&self, data: &Table<'_>) -> Result<Condensed> {
        let roles = Roles {
            surv: Some(self.get_surv()),
            id: Some(self.get_id()),
            order: CodeOrder::FirstSeen,
            ..Roles::default()
        };
        let mut columns = roles.columns();
        let key_columns: Vec<&str> = self.get_terms().map(Terms::columns).unwrap_or_default();
        columns.extend(&key_columns);
        let kept = Kept::rows(data, &columns, *self.get_missing(), None)?;
        let table = kept.table(data);
        let bound = bind::bind(&roles, table, None)?;
        let key = bind::row_keys(table, &key_columns)?;
        let mut condensed = self.fit_data(&bound.data()?, &key)?;
        kept.to_source(&mut condensed.row);
        Ok(condensed)
    }

    /// The merged rows on bound data, the engine of
    /// [`apply`](Self::apply): `key` holds one value per row, equal where
    /// the covariates agree. The specification's columns are not read.
    ///
    /// # Errors
    ///
    /// An input error when `data` has no start column or no id, or `key`
    /// has the wrong length.
    pub fn fit_data(&self, data: &SurvData<'_>, key: &[u64]) -> Result<Condensed> {
        apply(
            data,
            key,
            &CondenseOptions {
                merge_over_events: *self.get_rule() == EventMerge::Over,
            },
        )
    }
}

impl fmt::Display for Condensed {
    /// The number of rows kept.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} rows after merging", self.row.len())
    }
}


impl Default for CondenseOptions {
    /// Merging over events, as `survcondense` does.
    fn default() -> Self {
        Self {
            merge_over_events: true,
        }
    }
}

/// The rows left after merging, as columns of equal length.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Condensed {
    pub(crate) start: Vec<f64>,
    pub(crate) stop: Vec<f64>,
    pub(crate) status: Vec<i32>,
    pub(crate) row: Vec<u32>,
}

impl Condensed {
    /// The start of each row, the earliest start of the rows merged into it.
    #[must_use]
    pub fn start(&self) -> &[f64] {
        &self.start
    }

    /// The stop of each row.
    #[must_use]
    pub fn stop(&self) -> &[f64] {
        &self.stop
    }

    /// The status of each row.
    #[must_use]
    pub fn status(&self) -> &[i32] {
        &self.status
    }

    /// The row of the input that each row stands for, the last of the rows
    /// merged. The other columns of that row, such as its covariates, are the
    /// covariates of all the rows merged into it. Ascending.
    #[must_use]
    pub fn row(&self) -> &[u32] {
        &self.row
    }
}

impl Condensed {
    /// One row per row kept: `row`, the row of the input, `start`, `stop`
    /// and `status`.
    ///
    /// # Panics
    ///
    /// Never: the columns have one length and distinct names.
    #[must_use]
    pub fn to_table(&self) -> Table<'static> {
        Table::builder()
            .col("row", self.row.clone())
            .col("start", self.start.clone())
            .col("stop", self.stop.clone())
            .col("status", self.status.clone())
            .build()
            .expect("the columns have one length and distinct names")
    }

    /// The value of `column`, one value per row of the input, at the input row
    /// of each row here.
    ///
    /// # Errors
    ///
    /// An input error when `column` has no value at some input row.
    pub fn gather<T: Copy>(&self, column: &[T]) -> Result<Vec<T>> {
        crate::expanded::gather(&self.row, column, "column")
    }

    /// The rows as follow-up data, with the largest status as the number of
    /// codes, at least 1, for a fit on them.
    ///
    /// # Errors
    ///
    /// The errors of building a [`SurvBuf`](crate::engine::SurvBuf) from the columns.
    pub fn to_surv_buf(&self) -> Result<crate::engine::SurvBuf> {
        crate::expanded::surv_buf(Some(&self.start), &self.stop, &self.status, None)
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "the row count was checked to fit u32"
)]
fn order_index(i: usize) -> u32 {
    i as u32
}


