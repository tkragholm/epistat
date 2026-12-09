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

use rayon::slice::ParallelSliceMut;

use crate::check::{check_lengths, check_row_count};
use crate::error::{Error, Result};
use crate::surv::SurvData;

pub(crate) mod engine;
pub(crate) use engine::*;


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
    /// The start of each row, the earliest start of the rows merged into it.
    pub start: Vec<f64>,
    /// The stop of each row.
    pub stop: Vec<f64>,
    /// The status of each row.
    pub status: Vec<i32>,
    /// The row of the input that each row stands for, the last of the rows
    /// merged. The other columns of that row, such as its covariates, are the
    /// covariates of all the rows merged into it. Ascending.
    pub row: Vec<u32>,
}

impl Condensed {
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


