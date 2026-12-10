//! Merging overlapping intervals in one sweep.
//!
//! The intervals arrive sorted by key, then start, then end. Within a key an
//! interval begins a new span when its start is later than the latest end of
//! every earlier interval of the key plus the grace, and extends the current
//! span otherwise. The merge returns, for each span, the row that holds its
//! start and the row that holds its latest end, so the caller reads both
//! bounds, with their own type, from its columns.
//!
//! The sweep has no unit. [`merge_sorted_spans`] takes the bounds as integers
//! in any one unit, such as days, or microseconds since an epoch, with the
//! grace in the same unit. Two typed doors name the unit:
//! [`merge_sorted_day_spans`] takes [`DateCol`]s and a grace in whole days,
//! and [`merge_sorted_instant_spans`] takes date-times as counts of an
//! [`InstantUnit`], as Arrow and polars store them, and a grace as a
//! [`Duration`].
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
//! first row that holds that end. With $g = 0$, intervals that share a bound
//! merge. For days, intervals that touch with no day between them, such as
//! days 1 to 5 and 6 to 7, do not, and a grace of $g$ days merges an interval
//! that starts at most $g$ days after the latest end, so up to $g - 1$ days
//! may lie between them.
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
//! - The sum of $\text{reach}$ and $g$ saturates, so a very late end plus a
//!   grace cannot wrap round and merge unrelated intervals.
//! - An interval inside an earlier one does not shorten the reach.
//! - Empty input gives no spans.
//! - Columns of different lengths, a null day, a first row that does not begin
//!   a key, a start before the start of the row above it within a key, a row
//!   that ends before it starts, a negative grace, a grace that is not a whole
//!   number of the unit, and more rows than a `u32` holds are refused.

#![expect(
    clippy::cast_possible_truncation,
    reason = "row numbers are checked against the u32 limit before they are narrowed"
)]

use std::time::Duration;

use epistat_core::{DateCol, Day, InputError};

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

/// Merge intervals sorted by key, start and end, with bounds in any one
/// unit.
///
/// `new_key[i]` says row `i` is the first row of a key, and must be true for
/// row 0. `start` and `end` are the bounds of each interval, with
/// `end[i] >= start[i]`, as integers in one unit: days, or seconds or
/// microseconds since an epoch. A row extends the current span when its start
/// is at most `grace` after the latest end of the earlier rows of the key,
/// with `grace` in the unit of the bounds.
///
/// ```
/// use epistat_register::spans::merge_sorted_spans;
///
/// // Two hospital stays of one person, in hours, six hours apart.
/// let new_key = [true, false];
/// let (start, end) = ([0, 30], [24, 48]);
/// assert_eq!(merge_sorted_spans(&new_key, &start, &end, 6)?.first_row, [0]);
/// assert_eq!(merge_sorted_spans(&new_key, &start, &end, 5)?.first_row, [0, 1]);
/// # Ok::<(), epistat_register::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::Input`] when the columns differ in length, there are more rows
/// than a `u32` row number holds, the grace is negative
/// ([`InputError::Domain`]), or a start is before the start of the row above
/// it within a key ([`InputError::Unsorted`] at the row),
/// [`Error::FirstRowBeginsNoKey`] when the first row does not begin a key,
/// and [`Error::EndBeforeStart`] for a row with an end before its start.
pub fn merge_sorted_spans(
    new_key: &[bool],
    start: &[i64],
    end: &[i64],
    grace: i64,
) -> Result<MergedSpans, Error> {
    if grace < 0 {
        return Err(InputError::Domain {
            what: "grace",
            value: grace as f64,
            domain: "[0, inf)",
            row: None,
        }
        .into());
    }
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
        grace,
        true,
        &mut spans,
    )?;
    Ok(spans)
}

/// [`merge_sorted_spans`] on intervals of days, with a grace in whole days.
///
/// `start` and `end` are the first and last days of each interval, so with
/// no grace two intervals with no day between them stay apart.
/// [`MergedSpans::bounds`] reads the days of each span from the same
/// columns.
///
/// # Errors
///
/// As [`merge_sorted_spans`], and [`Error::Input`] for a null day.
pub fn merge_sorted_day_spans(
    new_key: &[bool],
    start: &DateCol<'_>,
    end: &DateCol<'_>,
    grace_days: u32,
) -> Result<MergedSpans, Error> {
    let start = dates::required("start", start)?;
    let end = dates::required("end", end)?;
    merge_sorted_spans(new_key, start.values(), end.values(), i64::from(grace_days))
}

/// The unit of a date-time stored as a count since an epoch, as Arrow's
/// `Timestamp` and polars' `Datetime` store it.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InstantUnit {
    /// Seconds.
    Seconds,
    /// Milliseconds.
    Milliseconds,
    /// Microseconds, polars' default.
    Microseconds,
    /// Nanoseconds.
    Nanoseconds,
}

impl InstantUnit {
    /// The nanoseconds in one unit.
    const fn nanos(self) -> u128 {
        match self {
            Self::Seconds => 1_000_000_000,
            Self::Milliseconds => 1_000_000,
            Self::Microseconds => 1_000,
            Self::Nanoseconds => 1,
        }
    }

    /// `duration` as a count of this unit.
    ///
    /// # Errors
    ///
    /// [`InputError::Domain`] when `duration` is not a whole number of the
    /// unit or its count does not fit in an `i64`.
    pub fn count(self, duration: Duration) -> Result<i64, InputError> {
        let nanos = duration.as_nanos();
        let unit = self.nanos();
        let refuse = |domain| InputError::Domain {
            what: "grace",
            value: duration.as_secs_f64(),
            domain,
            row: None,
        };
        if !nanos.is_multiple_of(unit) {
            return Err(refuse("a whole number of the unit of the bounds"));
        }
        i64::try_from(nanos / unit).map_err(|_| refuse("at most i64::MAX units"))
    }
}

/// [`merge_sorted_spans`] on date-times stored as counts of `unit` since an
/// epoch, with the grace as a duration.
///
/// ```
/// use std::time::Duration;
///
/// use epistat_register::spans::{InstantUnit, merge_sorted_instant_spans};
///
/// // Two stays in microseconds, the second admitted 90 minutes after the
/// // first discharge.
/// let hour = 3_600_000_000;
/// let (start, end) = ([0, 25 * hour + hour / 2], [24 * hour, 30 * hour]);
/// let unit = InstantUnit::Microseconds;
/// let two_hours = Duration::from_secs(2 * 3_600);
/// let merged = merge_sorted_instant_spans(&[true, false], &start, &end, unit, two_hours)?;
/// assert_eq!(merged.first_row, [0]);
/// let one_hour = Duration::from_secs(3_600);
/// let apart = merge_sorted_instant_spans(&[true, false], &start, &end, unit, one_hour)?;
/// assert_eq!(apart.first_row, [0, 1]);
/// # Ok::<(), epistat_register::Error>(())
/// ```
///
/// # Errors
///
/// As [`merge_sorted_spans`], and [`Error::Input`] with
/// [`InputError::Domain`] for a grace that is not a whole number of `unit`
/// or does not fit in an `i64` of it.
pub fn merge_sorted_instant_spans(
    new_key: &[bool],
    start: &[i64],
    end: &[i64],
    unit: InstantUnit,
    grace: Duration,
) -> Result<MergedSpans, Error> {
    merge_sorted_spans(new_key, start, end, unit.count(grace)?)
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
    #[allow(unused_imports)]
    use crate::test_days::*;
    use super::*;
    use epistat_core::{Classify, Concept};

    /// The rule of the module documentation, written out as its own loop.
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
        // Starts sorted within each key, as the merge requires.
        for _ in 0..20_000 {
            let n = next(9).unsigned_abs() as usize;
            let new_key: Vec<bool> = (0..n).map(|row| row == 0 || next(4) == 0).collect();
            let mut start: Vec<i64> = Vec::with_capacity(n);
            for row in 0..n {
                let floor = if new_key[row] { 0 } else { start[row - 1] };
                start.push(floor + next(8));
            }
            let end: Vec<i64> = start.iter().map(|&s| s + next(8)).collect();
            let grace = next(6);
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
        let error = merged.bounds(&ucol(&[0]), &ucol(&[1])).unwrap_err();
        assert_eq!(error.code(), Concept::Domain);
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
        let m = merge_sorted_day_spans(&[true, false, false], &ucol(&start), &ucol(&end), 0).unwrap();
        assert_eq!(
            m.bounds(&ucol(&start), &ucol(&end)).unwrap(),
            (udays(&[0, 20]), udays(&[10, 25]))
        );
        assert!(m.bounds(&ucol(&start[..2]), &ucol(&end[..2])).is_err());
        assert!(m.bounds(&ucol(&start), &ucol(&end[..2])).is_err());
    }

    #[test]
    fn refusals() {
        assert!(merge_sorted_spans(&[false], &[0], &[1], 0).is_err());
        assert!(merge_sorted_spans(&[true], &[2], &[1], 0).is_err());
        assert!(merge_sorted_spans(&[true], &[0, 1], &[1], 0).is_err());
        assert!(merge_sorted_day_spans(&[true], &uocol(&[None]), &ucol(&[1]), 0).is_err());
    }

    #[test]
    fn a_start_before_the_row_above_and_a_negative_grace_are_refused() {
        assert!(matches!(
            merge_sorted_spans(&[true, false], &[5, 4], &[6, 6], 0),
            Err(Error::Input(InputError::Unsorted { row: 1, .. }))
        ));
        // A new key starts its own order.
        assert!(merge_sorted_spans(&[true, true], &[5, 4], &[6, 6], 0).is_ok());
        assert!(matches!(
            merge_sorted_spans(&[true], &[0], &[1], -1),
            Err(Error::Input(InputError::Domain { what: "grace", .. }))
        ));
    }

    #[test]
    fn days_merge_as_their_counts_do() {
        let keys = [true, false, true, false];
        let (start, end) = ([0, 7, 0, 8], [5, 9, 5, 9]);
        let counts = merge_sorted_spans(&keys, &start, &end, 2).unwrap();
        assert_eq!(
            merge_sorted_day_spans(&keys, &ucol(&start), &ucol(&end), 2).unwrap(),
            counts
        );
        // SAS days count from another epoch; the spans are the same rows.
        let sas = |d: &[i64]| -> Vec<i64> { d.iter().map(|v| v + 3_653).collect() };
        let (sas_start, sas_end) = (sas(&start), sas(&end));
        let from_sas = merge_sorted_day_spans(
            &keys,
            &DateCol::sas(&sas_start[..]).unwrap(),
            &DateCol::sas(&sas_end[..]).unwrap(),
            2,
        );
        assert_eq!(from_sas.unwrap(), counts);
    }

    #[test]
    fn date_times_in_hours_merge_within_a_grace_of_hours() {
        // Microsecond date-times of one person's three stays: discharged at
        // hour 24, readmitted 5 hours later, discharged at hour 40, and
        // readmitted 7 hours after that.
        let hour: i64 = 3_600_000_000;
        let start = [0, 29 * hour, 47 * hour];
        let end = [24 * hour, 40 * hour, 50 * hour];
        let keys = [true, false, false];
        let unit = InstantUnit::Microseconds;
        let spans = |grace_hours: u64| {
            let grace = Duration::from_secs(grace_hours * 3_600);
            let m = merge_sorted_instant_spans(&keys, &start, &end, unit, grace).unwrap();
            m.first_row.into_iter().zip(m.last_row).collect::<Vec<_>>()
        };
        assert_eq!(spans(4), [(0, 0), (1, 1), (2, 2)]);
        assert_eq!(spans(5), [(0, 1), (2, 2)]);
        assert_eq!(spans(7), [(0, 2)]);
        // The same in seconds and in nanoseconds, with the grace converted.
        let five = Duration::from_secs(5 * 3_600);
        let expected = merge_sorted_spans(&keys, &start, &end, 5 * hour).unwrap();
        let seconds = |v: &[i64]| -> Vec<i64> { v.iter().map(|x| x / 1_000_000).collect() };
        let nanos = |v: &[i64]| -> Vec<i64> { v.iter().map(|x| x * 1_000).collect() };
        let (s, e) = (seconds(&start), seconds(&end));
        let got = merge_sorted_instant_spans(&keys, &s, &e, InstantUnit::Seconds, five);
        assert_eq!(got.unwrap(), expected);
        let (s, e) = (nanos(&start), nanos(&end));
        let got = merge_sorted_instant_spans(&keys, &s, &e, InstantUnit::Nanoseconds, five);
        assert_eq!(got.unwrap(), expected);
    }

    #[test]
    fn a_grace_must_be_a_whole_number_of_the_unit() {
        let one_and_a_half = Duration::from_millis(1_500);
        assert_eq!(InstantUnit::Milliseconds.count(one_and_a_half), Ok(1_500));
        assert_eq!(InstantUnit::Microseconds.count(one_and_a_half), Ok(1_500_000));
        assert!(matches!(
            InstantUnit::Seconds.count(one_and_a_half),
            Err(InputError::Domain { what: "grace", .. })
        ));
        let seconds = InstantUnit::Seconds;
        assert!(merge_sorted_instant_spans(&[true], &[0], &[1], seconds, one_and_a_half).is_err());
        assert!(InstantUnit::Nanoseconds.count(Duration::MAX).is_err());
        assert_eq!(InstantUnit::Seconds.count(Duration::ZERO), Ok(0));
    }
}
