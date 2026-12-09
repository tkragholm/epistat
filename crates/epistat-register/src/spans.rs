//! Merging overlapping intervals in one sweep.
//!
//! The intervals arrive sorted by key, then start, then end. Within a key an
//! interval begins a new span when its start is later than the latest end of
//! every earlier interval of the key plus the grace, and extends the current
//! span otherwise. [`merge_sorted_spans`] returns, for each span, the row that
//! holds its start and the row that holds its latest end, so the caller reads
//! both bounds, with their own type, from its columns.
//!
//! # Algorithm
//!
//! Let $\text{reach}$ be the latest end seen in the current span and $g$ the
//! grace. Row $i$ begins a span when
//!
//! $$
//! \text{new key}_ i \lor \text{start}_ i > \text{reach} + g.
//! $$
//!
//! A row that begins a span closes the previous span, sets
//! $\text{reach} = \text{end}_ i$ and records $i$ as the row of the latest end.
//! Otherwise $\text{reach}$ and the row of the latest end move to $i$ only
//! when $\text{end}_ i > \text{reach}$, so the row of the latest end is the
//! first row that holds that end. With $g = 0$, intervals that share a day
//! merge, and intervals that touch with no day between them, such as days 1
//! to 5 and 6 to 7, do not. A grace of $g$ merges an interval that starts at
//! most $g$ days after the latest end, so up to $g - 1$ days may lie between
//! them.
//!
//! The sweep is one pass and takes no sorting. It checks the order it relies
//! on, the starts of a key not decreasing, and refuses rows out of it. It is
//! the sweep
//! of [`crate::stays::stays`], which also returns the rows of each span and
//! takes ends that are not known; here it records only the two rows of each
//! span, with nothing allocated but the output.
//!
//! # Edge cases
//!
//! - The days are those of [`DateCol`]s, whose epoch was named where they were
//!   made, and the grace is a number of days. The sum of $\text{reach}$ and $g$
//!   saturates, so a very late end plus a grace cannot wrap round and merge
//!   unrelated intervals.
//! - An interval inside an earlier one does not shorten the reach.
//! - Empty input gives no spans.
//! - Columns of different lengths, a null day, a first row that does not begin
//!   a key, a start before the start of the row above it within a key, a row
//!   that ends before it starts, and more rows than a `u32` holds are refused.

#![expect(
    clippy::cast_possible_truncation,
    reason = "row numbers are checked against the u32 limit before they are narrowed"
)]

use epistat_core::{DateCol, Day};

use crate::Error;
use crate::dates;
use crate::error::{length, row_count};
use crate::stays::{Recorder, sweep_rows};
pub use crate::door::{MergeSpans, Spans};

/// The merged spans of a sorted set of intervals.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct MergedSpans {
    /// For each span, its first row, which holds its start.
    pub first_row: Vec<u32>,
    /// For each span, the first row whose end is the latest end of the span.
    pub last_row: Vec<u32>,
}

impl MergedSpans {
    /// The start and the end of each span: the start of its first row and the
    /// end of its last row, the row that holds the latest end.
    ///
    /// `start` and `end` are the columns the spans were merged from.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when the columns differ in length or hold a null,
    /// and [`Error::OutOfRange`] when a span names a row beyond them.
    pub fn bounds(
        &self,
        start: &DateCol<'_>,
        end: &DateCol<'_>,
    ) -> Result<(Vec<Day>, Vec<Day>), Error> {
        let start = dates::required("start", start)?;
        let end = dates::required("end", end)?;
        let (start, end) = (start.values(), end.values());
        length("end", start.len(), end.len())?;
        length("last_row", self.first_row.len(), self.last_row.len())?;
        let row = |what: &'static str, span: usize, row: u32| {
            let at = row as usize;
            (at < start.len()).then_some(at).ok_or(Error::OutOfRange {
                what,
                row: Some(span),
                value: u64::from(row),
                limit: start.len() as u64,
            })
        };
        let mut starts = Vec::with_capacity(self.first_row.len());
        let mut ends = Vec::with_capacity(self.first_row.len());
        for (span, (&first, &last)) in self.first_row.iter().zip(&self.last_row).enumerate() {
            let (first, last) = (row("first_row", span, first)?, row("last_row", span, last)?);
            starts.push(dates::day("start", first, start[first])?);
            ends.push(dates::day("end", last, end[last])?);
        }
        Ok((starts, ends))
    }
}

/// Merge intervals of days sorted by key, start and end.
///
/// `new_key[i]` says row `i` is the first row of a key, and must be true for
/// row 0. `start` and `end` are the first and last days of each interval,
/// with `end[i] >= start[i]`. A row extends the current span when its start
/// is at most `grace_days` days after the latest end of the earlier rows of
/// the key.
///
/// # Errors
///
/// [`Error::Input`] when the columns differ in length or hold a null, there
/// are more rows than a `u32` row number holds, or a start is before the
/// start of the row above it within a key ([`InputError::Unsorted`] at the
/// row), [`Error::FirstRowBeginsNoKey`] when the first row does not begin a
/// key, and [`Error::EndBeforeStart`] for a row with an end before its
/// start.
///
/// [`InputError::Unsorted`]: epistat_core::InputError::Unsorted
pub fn merge_sorted_spans(
    new_key: &[bool],
    start: &DateCol<'_>,
    end: &DateCol<'_>,
    grace_days: u32,
) -> Result<MergedSpans, Error> {
    let start = dates::required("start", start)?;
    let end = dates::required("end", end)?;
    let (start, end) = (start.values(), end.values());
    let n = start.len();
    length("end", n, end.len())?;
    length("new_key", n, new_key.len())?;
    row_count("start", n)?;
    if n == 0 {
        return Ok(MergedSpans::default());
    }
    if !new_key[0] {
        return Err(Error::FirstRowBeginsNoKey { what: "new_key" });
    }
    let mut spans = MergedSpans::default();
    sweep_rows(
        0..n,
        |row| new_key[row],
        start,
        |row| Some(end[row]),
        i64::from(grace_days),
        true,
        &mut spans,
    )?;
    Ok(spans)
}

/// The spans keep only the row that begins each and the row of its latest
/// end.
impl Recorder for MergedSpans {
    #[inline]
    fn begin(&mut self, row: usize, _start: i64, _end: Option<i64>, _first: bool) {
        self.first_row.push(row as u32);
        self.last_row.push(row as u32);
    }

    #[inline]
    fn extend(&mut self, row: usize, _end: Option<i64>) {
        if let Some(last) = self.last_row.last_mut() {
            *last = row as u32;
        }
    }

    #[inline]
    fn member(&mut self, _row: usize) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use epistat_core::Classify;

    /// The sweep `merge_sorted_spans` had before it shared that of `stays`.
    fn merge_by_own_sweep(new_key: &[bool], start: &[i64], end: &[i64], grace: i64) -> MergedSpans {
        let mut merged = MergedSpans::default();
        let mut reach = i64::MIN;
        let mut latest = 0_u32;
        for row in 0..start.len() {
            let i = row as u32;
            if new_key[row] || start[row] > reach.saturating_add(grace) {
                if row > 0 {
                    merged.last_row.push(latest);
                }
                merged.first_row.push(i);
                reach = end[row];
                latest = i;
            } else if end[row] > reach {
                reach = end[row];
                latest = i;
            }
        }
        if !start.is_empty() {
            merged.last_row.push(latest);
        }
        merged
    }

    #[test]
    fn the_shared_sweep_gives_the_spans_of_the_own_sweep() {
        let mut state = 7_u64;
        let mut next = |m: u64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) % m).cast_signed()
        };
        // Unsorted starts and negative graces included, which the merge
        // takes without a check.
        for _ in 0..20_000 {
            let n = next(9).unsigned_abs() as usize;
            let start: Vec<i64> = (0..n).map(|_| next(30)).collect();
            let end: Vec<i64> = start.iter().map(|&s| s + next(8)).collect();
            let new_key: Vec<bool> = (0..n).map(|row| row == 0 || next(4) == 0).collect();
            let grace = next(6) - 2;
            assert_eq!(
                merge_sorted_spans(&new_key, &start, &end, grace).unwrap(),
                merge_by_own_sweep(&new_key, &start, &end, grace),
                "{start:?} {end:?} {new_key:?} {grace}"
            );
        }
    }

    #[test]
    fn bounds_refuse_a_span_beyond_the_rows() {
        let merged = MergedSpans {
            first_row: vec![0],
            last_row: vec![1],
        };
        let error = merged.bounds(&[0], &[1]).unwrap_err();
        assert_eq!(error.code(), "register.out_of_range");
        assert_eq!(
            error,
            Error::OutOfRange {
                what: "last_row",
                row: Some(0),
                value: 1,
                limit: 1,
            }
        );
    }

    #[test]
    fn a_merge_refuses_an_inverted_row_and_a_first_row_of_no_key() {
        assert_eq!(
            merge_sorted_spans(&[true, false], &[0, 5], &[3, 4], 0).unwrap_err(),
            Error::EndBeforeStart {
                what: "end",
                row: 1
            }
        );
        assert_eq!(
            merge_sorted_spans(&[false], &[0], &[3], 0).unwrap_err(),
            Error::FirstRowBeginsNoKey { what: "new_key" }
        );
    }

    fn merge(keys: &[bool], start: &[i64], end: &[i64], grace: i64) -> Vec<(u32, u32)> {
        let m = merge_sorted_spans(keys, start, end, grace).unwrap();
        m.first_row.into_iter().zip(m.last_row).collect()
    }

    #[test]
    fn overlapping_and_touching_intervals_merge() {
        let keys = [true, false, false];
        assert_eq!(merge(&keys, &[1, 4, 9], &[5, 9, 12], 0), [(0, 2)]);
        assert_eq!(
            merge(&keys, &[1, 6, 9], &[5, 7, 12], 0),
            [(0, 0), (1, 1), (2, 2)]
        );
    }

    #[test]
    fn a_gap_within_the_grace_merges_and_one_beyond_it_does_not() {
        let keys = [true, false];
        assert_eq!(merge(&keys, &[0, 7], &[5, 9], 2), [(0, 1)]);
        assert_eq!(merge(&keys, &[0, 8], &[5, 9], 2), [(0, 0), (1, 1)]);
    }

    #[test]
    fn the_latest_end_is_the_first_row_that_holds_it() {
        let keys = [true, false, false];
        assert_eq!(merge(&keys, &[0, 1, 2], &[10, 3, 10], 0), [(0, 0)]);
    }

    #[test]
    fn an_interval_inside_an_earlier_one_does_not_shorten_the_reach() {
        let keys = [true, false, false];
        assert_eq!(merge(&keys, &[0, 1, 9], &[10, 2, 11], 0), [(0, 2)]);
    }

    #[test]
    fn a_new_key_always_begins_a_span() {
        let keys = [true, false, true, false];
        assert_eq!(
            merge(&keys, &[0, 1, 0, 1], &[5, 6, 5, 6], 100),
            [(0, 1), (2, 3)]
        );
    }

    #[test]
    fn a_grace_near_the_range_limit_saturates() {
        let keys = [true, false];
        assert_eq!(
            merge(&keys, &[0, 1], &[i64::MAX - 1, i64::MAX], 10),
            [(0, 1)]
        );
    }

    #[test]
    fn empty_input_gives_no_spans() {
        assert_eq!(
            merge_sorted_spans(&[], &[], &[], 0).unwrap(),
            MergedSpans::default()
        );
    }

    #[test]
    fn bounds_give_the_start_and_the_latest_end_of_each_span() {
        let start = [0, 1, 20];
        let end = [10, 3, 25];
        let m = merge_sorted_spans(&[true, false, false], &start, &end, 0).unwrap();
        assert_eq!(m.bounds(&start, &end).unwrap(), (vec![0, 20], vec![10, 25]));
        assert!(m.bounds(&start[..2], &end[..2]).is_err());
        assert!(m.bounds(&start, &end[..2]).is_err());
    }

    #[test]
    fn refusals() {
        assert!(merge_sorted_spans(&[false], &[0], &[1], 0).is_err());
        assert!(merge_sorted_spans(&[true], &[2], &[1], 0).is_err());
        assert!(merge_sorted_spans(&[true], &[0, 1], &[1], 0).is_err());
    }
}
