//! Intersection, difference, complement and clipping of interval sets per key.
//!
//! A [`SpanSet`] holds, for each key (a person), a sorted list of disjoint
//! half-open intervals $[\text{start}, \text{end})$ of integer days, in CSR layout: the
//! intervals of key `k` are `key_offsets[k]..key_offsets[k + 1]`. Follow-up,
//! residence, exposure and enrolment are such sets, and the operations here
//! answer "follow-up within residence" ([`intersect`]), "exposure outside
//! hospital stays" ([`subtract`]), "the part of a window not covered"
//! ([`complement_within`]) and "follow-up within a study period" ([`clip`]).
//!
//! # Convention
//!
//! Every function here takes half-open intervals, so a day $t$ belongs to
//! $[\text{start}, \text{end})$ when $\text{start} \le t \lt \text{end}$, the
//! length is $\text{end} - \text{start}$, and two intervals that share only an
//! endpoint do not overlap. The closed intervals of
//! [`crate::spans::merge_sorted_spans`] and
//! [`crate::person_time::calendar_year_overlaps`] convert with
//! [`closed_to_half_open`] ($\text{end} + 1$) and [`half_open_to_closed`], and a
//! [`SpanSet`] is built from closed ends with [`SpanSet::from_closed`].
//!
//! A set is malformed when its columns differ in length or its offsets are
//! not a layout ([`Error::Input`]), an interval is empty or inverted
//! ([`Error::EndBeforeStart`]), or two intervals of a key are out of order or
//! overlap ([`Error::Input`] with `input.unsorted`), each with the row of the
//! interval.
//!
//! # Conversions
//!
//! | Form | Day `t` is inside when | Into a [`SpanSet`] |
//! | --- | --- | --- |
//! | Residence spell | $\text{from} \le t \le \text{to}$, open ends `None` | [`crate::residence::Spells::span_set`] |
//! | Closed interval, open ends | $\text{start} \le t \le \text{last}$ | [`SpanSet::from_closed_within`] |
//! | Merged span | $\text{start} \le t \le \text{last}$ | [`SpanSet::from_merged_spans`] |
//! | Exposure period | $\text{start} \le t \lt \text{end}$, $\text{end}$ real | [`crate::exposure::Periods::span_set`] |
//! | Follow-up row | $t_{\text{start}} \lt t \le t_{\text{stop}}$, real | [`SpanSet::switches`], [`SpanSet::follow_up_rows`] |
//!
//! An open end becomes the edge of the key's window, a closed last day $d$
//! the half-open end $d + 1$, and a real end of supply $e$ the first whole day
//! not covered, $\lceil e \rceil$. On the real time scale of a follow-up row,
//! day $t$ counted from an origin $o$ is the interval $(t - o, t - o + 1]$, so
//! the days $[\text{start}, \text{end})$ are
//! $(\text{start} - o, \text{end} - o]$ and an event on day $t$ has the time
//! $t - o + 1$.
//!
//! # Algorithm
//!
//! For one key, `a` and `b` are sorted and disjoint, so both are walked once
//! with a pointer in each. Let $[s_a, e_a)$ and $[s_b, e_b)$ be the intervals
//! of `a` and `b` under the pointers.
//!
//! - [`intersect`] emits $[\max(s_a, s_b), \min(e_a, e_b))$ when it is not
//!   empty, then advances the pointer whose interval ends first (both when
//!   they end together). Each emitted piece lies in one `a` interval and one
//!   `b` interval, and every common day is in exactly one piece.
//! - [`subtract`] keeps a cursor $c$, the first day of the current `a`
//!   interval not yet decided. It skips the `b` intervals with $e_b \le c$,
//!   emits $[c, s_b)$ when $s_b > c$, moves $c$ to $e_b$, and emits what
//!   remains of the `a` interval when no `b` interval reaches it.
//! - [`complement_within`] is the difference of the window, one interval per
//!   key, and the set.
//! - [`clip`] intersects each interval with the key's $[\text{lo}, \text{hi})$.
//!
//! The work is $O(\lvert a \rvert + \lvert b \rvert)$ per key, with
//! $\lvert a \rvert$ the number of intervals of the key in `a`, and the
//! output is in key and time order. Pieces that touch, such as $[1, 5)$ and
//! $[5, 8)$ produced from two input
//! intervals that touched, are not joined: the input structure is kept.
//!
//! # Edge cases
//!
//! - An input set must have every interval non-empty
//!   ($\text{start} \lt \text{end}$), sorted, and not overlapping its
//!   predecessor ($\text{start}$ at least the previous end). Anything
//!   else is refused with the key, because a result computed on it would not
//!   mean what the caller thinks. [`validate_intervals`] counts missing,
//!   inverted and empty rows in raw columns so a caller can raise, drop or
//!   warn before building a set.
//! - Two sets must have the same number of keys. A key with no interval is
//!   an empty list, not an error.
//! - A window or clip bound with $\text{hi} \lt \text{lo}$ is refused.
//!   $\text{hi} = \text{lo}$ is an empty window.
//! - Days are [`Day`]s, and a last day of [`Day::MAX`], whose half-open end
//!   is not a day, is refused in a conversion from closed ends.

use epistat_core::{Col, DateCol, Day, InputError};

use crate::Error;
use crate::asof::DayColumn;
use crate::dates;
use crate::error::{csr, length, row_count};
use crate::spans::MergedSpans;

/// Per-key lists of disjoint half-open intervals `[start, end)` of days.
///
/// `key_offsets` has one more entry than there are keys, starts at 0 and ends
/// at `start.len()`. Within a key the intervals are sorted, non-empty and do
/// not overlap. [`SpanSet::new`] checks this, and every function that takes a
/// set checks it again, so a set built by filling the fields directly is
/// still refused when it is malformed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct SpanSet {
    /// First day of each interval.
    pub start: Vec<Day>,
    /// One past the last day of each interval.
    pub end: Vec<Day>,
    /// Row range of each key, of length keys plus one.
    pub key_offsets: Vec<usize>,
}

impl SpanSet {
    /// A set from its parts, after checking that it is well formed.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when the columns differ in length, the offsets
    /// are not a non-decreasing sequence from 0 to the number of intervals, or
    /// an interval overlaps the one before it, and [`Error::EndBeforeStart`]
    /// for an empty or inverted interval.
    pub fn new(start: Vec<Day>, end: Vec<Day>, key_offsets: Vec<usize>) -> Result<Self, Error> {
        let set = Self {
            start,
            end,
            key_offsets,
        };
        set.check("span set")?;
        Ok(set)
    }

    /// A set whose intervals are given with inclusive last days, as
    /// [`crate::spans::merge_sorted_spans`] and
    /// [`crate::person_time::calendar_year_overlaps`] use them.
    ///
    /// # Errors
    ///
    /// As [`SpanSet::new`], [`Error::Input`] when a day is null, and
    /// [`Error::DayOverflow`] when a last day is [`Day::MAX`].
    pub fn from_closed(
        start: &DateCol<'_>,
        last_day: &DateCol<'_>,
        key_offsets: Vec<usize>,
    ) -> Result<Self, Error> {
        let start = days_of(&dates::required("start", start)?);
        let last_day = days_of(&dates::required("last_day", last_day)?);
        let end = last_day
            .iter()
            .enumerate()
            .map(|(row, &day)| {
                closed_to_half_open(day).ok_or(Error::DayOverflow {
                    what: "last_day",
                    row,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Self::new(start, end, key_offsets)
    }

    /// A set from closed intervals whose ends may be open, inside a window
    /// per key.
    ///
    /// Key `k` has the intervals `key_offsets[k]..key_offsets[k + 1]` and the
    /// window `[window_start[k], window_end[k])`. A missing start is the start
    /// of the window, a missing last day the end of the window, a last day $d$
    /// becomes the half-open end $d + 1$, and each interval is clipped to the
    /// window. An interval that lies outside the window is dropped, and a key
    /// with no interval inside it is empty.
    ///
    /// Residence spells with an unknown arrival or no departure are such
    /// intervals. A person with no spell at all is empty here; the residence
    /// reading of such a person, resident on every day, is
    /// [`crate::residence::Spells::span_set`].
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when the columns differ in length, the offsets
    /// are not a non-decreasing sequence from 0 to the number of intervals, the
    /// window columns do not have one entry per key or hold a null, or the
    /// intervals of a key overlap or are out of order, and
    /// [`Error::EndBeforeStart`] when a window ends before it starts or an
    /// interval has a last day before its start.
    pub fn from_closed_within(
        start: &DateCol<'_>,
        last_day: &DateCol<'_>,
        key_offsets: &[usize],
        window_start: &DateCol<'_>,
        window_end: &DateCol<'_>,
    ) -> Result<Self, Error> {
        let window_start = dates::required("window_start", window_start)?;
        let window_end = dates::required("window_end", window_end)?;
        Self::closed_within(
            &dates::nullable(start),
            &dates::nullable(last_day),
            key_offsets,
            window_start.values(),
            window_end.values(),
        )
    }

    /// [`SpanSet::from_closed_within`] on columns of Unix days.
    pub(crate) fn closed_within<S: DayColumn + ?Sized, L: DayColumn + ?Sized>(
        start: &S,
        last_day: &L,
        key_offsets: &[usize],
        window_start: &[i64],
        window_end: &[i64],
    ) -> Result<Self, Error> {
        length("last_day", start.rows(), last_day.rows())?;
        check_offsets(key_offsets, start.rows(), "closed intervals")?;
        let keys = key_offsets.len() - 1;
        check_window(window_start, window_end, keys)?;
        let mut out = Builder::new(keys);
        for key in 0..keys {
            let (lo, hi) = (window_start[key], window_end[key]);
            for i in key_offsets[key]..key_offsets[key + 1] {
                let (first, last) = (start.day_at(i), last_day.day_at(i));
                if let (Some(s), Some(d)) = (first, last)
                    && d < s
                {
                    return Err(Error::EndBeforeStart {
                        what: "last_day",
                        row: i,
                    });
                }
                let s = first.map_or(lo, |s| s.max(lo));
                let e = last.map_or(hi, |d| d.saturating_add(1).min(hi));
                out.push_days(s, e);
            }
            out.close_key();
        }
        out.out.check("closed intervals")?;
        Ok(out.out)
    }

    /// The set of the spans of [`crate::spans::merge_sorted_spans`], whose
    /// columns hold inclusive last days.
    ///
    /// The keys are the runs of `new_key`: key 0 begins at row 0 and key `k`
    /// at the `k`-th row with `new_key` set after it. `start` and `last_day`
    /// are the columns given to the merge, so span `j` is
    /// `[start[first_row[j]], last_day[last_row[j]] + 1)`. Merged spans of one
    /// key never share a day, so the set is well formed.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when the columns differ in length, the spans are not
    /// in key order or a span crosses keys, [`Error::FirstRowBeginsNoKey`]
    /// when the first row does not begin a key, [`Error::OutOfRange`] when a
    /// span names a row out of range or a day is null, and
    /// [`Error::DayOverflow`] when a last day is [`Day::MAX`].
    pub fn from_merged_spans(
        merged: &MergedSpans,
        new_key: &[bool],
        start: &DateCol<'_>,
        last_day: &DateCol<'_>,
    ) -> Result<Self, Error> {
        let start = days_of(&dates::required("start", start)?);
        let last_day = days_of(&dates::required("last_day", last_day)?);
        let n = new_key.len();
        length("start", n, start.len())?;
        length("last_day", n, last_day.len())?;
        length("last_row", merged.first_row.len(), merged.last_row.len())?;
        if n > 0 && !new_key[0] {
            return Err(Error::FirstRowBeginsNoKey { what: "new_key" });
        }
        let mut key_of_row = Vec::with_capacity(n);
        let mut keys = 0_usize;
        for &begins in new_key {
            if begins {
                keys += 1;
            }
            key_of_row.push(keys - 1);
        }
        let mut out = Builder::new(keys);
        let mut key = 0;
        for (span, (&first, &last)) in merged.first_row.iter().zip(&merged.last_row).enumerate() {
            let out_of_range = |what, value: usize, limit: usize| Error::OutOfRange {
                what,
                row: Some(span),
                value: value as u64,
                limit: limit as u64,
            };
            let (first, last) = (first as usize, last as usize);
            if first >= n {
                return Err(out_of_range("first_row", first, n));
            }
            if last >= n {
                return Err(out_of_range("last_row", last, n));
            }
            // A span whose last row lies in another key than its first is out
            // of order with the keys as much as a span of an earlier key.
            if key_of_row[first] < key || key_of_row[last] != key_of_row[first] {
                return Err(InputError::Unsorted {
                    what: "merged spans",
                    row: span,
                }
                .into());
            }
            while key < key_of_row[first] {
                out.close_key();
                key += 1;
            }
            let end = closed_to_half_open(last_day[last]).ok_or(Error::DayOverflow {
                what: "last_day",
                row: last,
            })?;
            out.out.start.push(start[first]);
            out.out.end.push(end);
        }
        while key < keys {
            out.close_key();
            key += 1;
        }
        out.out.check("merged spans")?;
        Ok(out.out)
    }

    /// The inclusive last day of each interval.
    #[must_use]
    pub fn last_days(&self) -> Vec<Day> {
        self.end
            .iter()
            .map(|&end| half_open_to_closed(end))
            .collect()
    }

    /// The number of keys.
    #[must_use]
    pub fn n_keys(&self) -> usize {
        self.key_offsets.len().saturating_sub(1)
    }

    /// The number of intervals.
    #[must_use]
    pub fn len(&self) -> usize {
        self.start.len()
    }

    /// Whether there are no intervals.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.start.is_empty()
    }

    /// The total number of days in the set.
    #[must_use]
    pub fn total_days(&self) -> i128 {
        self.start
            .iter()
            .zip(&self.end)
            .map(|(&s, &e)| i128::from(e.days_since(s)))
            .sum()
    }

    fn range(&self, key: usize) -> std::ops::Range<usize> {
        self.key_offsets[key]..self.key_offsets[key + 1]
    }

    fn check(&self, what: &'static str) -> Result<(), Error> {
        length("end", self.start.len(), self.end.len())?;
        check_offsets(&self.key_offsets, self.start.len(), what)?;
        for key in 0..self.n_keys() {
            let mut previous_end = Day::MIN;
            for row in self.range(key) {
                let (s, e) = (self.start[row], self.end[row]);
                if s >= e {
                    return Err(Error::EndBeforeStart { what, row });
                }
                if s < previous_end {
                    return Err(InputError::Unsorted { what, row }.into());
                }
                previous_end = e;
            }
        }
        Ok(())
    }
}

/// The half-open end for an inclusive last day: the day after, or [`None`]
/// for [`Day::MAX`].
#[must_use]
pub fn closed_to_half_open(last_day: Day) -> Option<Day> {
    last_day.checked_add_days(1)
}

/// The inclusive last day for a half-open end: the day before, saturating at
/// [`Day::MIN`].
#[must_use]
pub fn half_open_to_closed(end: Day) -> Day {
    end.checked_add_days(-1).unwrap_or(Day::MIN)
}

/// The days of a column of Unix days, each checked to be a [`Day`] when the
/// column was made.
fn days_of(col: &Col<'_, i64>) -> Vec<Day> {
    col.values()
        .iter()
        .map(|&d| Day::from_unix_days(d).unwrap_or(Day::MIN))
        .collect()
}

/// Counts of the rows of raw start and end columns by what is wrong with them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct IntervalCounts {
    /// Rows with both ends present and $\text{start} \lt \text{end}$.
    pub valid: usize,
    /// Rows with a missing start or end.
    pub missing: usize,
    /// Rows with $\text{end} \lt \text{start}$.
    pub inverted: usize,
    /// Rows with $\text{end} = \text{start}$: nothing in a half-open interval.
    pub empty: usize,
}

/// Counts the rows of raw columns that are valid half-open intervals and the
/// rows that are missing, inverted or empty, so that the caller decides
/// whether to raise, drop or warn.
///
/// # Errors
///
/// [`Error::Input`] when the columns differ in length.
pub fn validate_intervals(start: &DateCol<'_>, end: &DateCol<'_>) -> Result<IntervalCounts, Error> {
    let (start, end) = (dates::nullable(start), dates::nullable(end));
    length("end", start.len(), end.len())?;
    let mut counts = IntervalCounts::default();
    for (s, e) in start.iter().zip(end.iter()) {
        match (s, e) {
            (Some(s), Some(e)) if s < e => counts.valid += 1,
            (Some(s), Some(e)) if s == e => counts.empty += 1,
            (Some(_), Some(_)) => counts.inverted += 1,
            _ => counts.missing += 1,
        }
    }
    Ok(counts)
}

struct Builder {
    out: SpanSet,
}

impl Builder {
    fn new(keys: usize) -> Self {
        let mut key_offsets = Vec::with_capacity(keys + 1);
        key_offsets.push(0);
        Self {
            out: SpanSet {
                start: Vec::new(),
                end: Vec::new(),
                key_offsets,
            },
        }
    }

    fn push(&mut self, start: Day, end: Day) {
        if start < end {
            self.out.start.push(start);
            self.out.end.push(end);
        }
    }

    /// [`Builder::push`] of Unix days, which are [`Day`]s whenever
    /// $\text{start} \lt \text{end}$: both lie between days of the input.
    fn push_days(&mut self, start: i64, end: i64) {
        if let (true, Some(start), Some(end)) = (
            start < end,
            Day::from_unix_days(start),
            Day::from_unix_days(end),
        ) {
            self.out.start.push(start);
            self.out.end.push(end);
        }
    }

    fn close_key(&mut self) {
        self.out.key_offsets.push(self.out.start.len());
    }
}

fn same_keys(a: &SpanSet, b: &SpanSet) -> Result<(), Error> {
    a.check("first span set")?;
    b.check("second span set")?;
    length("second span set keys", a.n_keys(), b.n_keys())
}

/// The days that are in both sets, key by key.
///
/// # Errors
///
/// [`Error::Input`] when either set is malformed or the key counts
/// differ.
pub fn intersect(a: &SpanSet, b: &SpanSet) -> Result<SpanSet, Error> {
    same_keys(a, b)?;
    let mut out = Builder::new(a.n_keys());
    for key in 0..a.n_keys() {
        let (ra, rb) = (a.range(key), b.range(key));
        let (mut ia, mut ib) = (ra.start, rb.start);
        while ia < ra.end && ib < rb.end {
            out.push(a.start[ia].max(b.start[ib]), a.end[ia].min(b.end[ib]));
            match a.end[ia].cmp(&b.end[ib]) {
                std::cmp::Ordering::Less => ia += 1,
                std::cmp::Ordering::Greater => ib += 1,
                std::cmp::Ordering::Equal => {
                    ia += 1;
                    ib += 1;
                }
            }
        }
        out.close_key();
    }
    Ok(out.out)
}

/// The days that are in `a` and not in `b`, key by key.
///
/// # Errors
///
/// [`Error::Input`] when either set is malformed or the key counts
/// differ.
pub fn subtract(a: &SpanSet, b: &SpanSet) -> Result<SpanSet, Error> {
    same_keys(a, b)?;
    let mut out = Builder::new(a.n_keys());
    for key in 0..a.n_keys() {
        let sub = b.range(key);
        let mut first_b = sub.start;
        for ia in a.range(key) {
            let mut cursor = a.start[ia];
            let end = a.end[ia];
            // `b` intervals that end before this `a` interval starts cannot
            // matter to it or to any later one.
            while first_b < sub.end && b.end[first_b] <= cursor {
                first_b += 1;
            }
            let mut jb = first_b;
            while jb < sub.end && b.start[jb] < end {
                if b.start[jb] > cursor {
                    out.push(cursor, b.start[jb]);
                }
                cursor = cursor.max(b.end[jb]);
                jb += 1;
            }
            out.push(cursor, end);
        }
        out.close_key();
    }
    Ok(out.out)
}

/// The days of each key's window `[window_start, window_end)` that are not in
/// `a`. The set comes first and the window after it, as in [`clip`].
///
/// # Errors
///
/// [`Error::Input`] when `a` is malformed or the window columns do not
/// have one entry per key of `a`, and [`Error::EndBeforeStart`] when a window
/// ends before it starts.
pub fn complement_within(
    a: &SpanSet,
    window_start: &DateCol<'_>,
    window_end: &DateCol<'_>,
) -> Result<SpanSet, Error> {
    let window = window_set(window_start, window_end, a.n_keys())?;
    subtract(&window, a)
}

/// The part of each interval of `a` inside the key's $[\text{lo}, \text{hi})$.
///
/// # Errors
///
/// [`Error::Input`] when `a` is malformed or `lo` and `hi` do not have
/// one entry per key of `a`, and [`Error::EndBeforeStart`] when
/// $\text{hi} \lt \text{lo}$.
pub fn clip(a: &SpanSet, lo: &DateCol<'_>, hi: &DateCol<'_>) -> Result<SpanSet, Error> {
    let window = window_set(lo, hi, a.n_keys())?;
    intersect(a, &window)
}

fn check_window(lo: &[i64], hi: &[i64], keys: usize) -> Result<(), Error> {
    length("window start", keys, lo.len())?;
    length("window end", keys, hi.len())?;
    if let Some(key) = (0..keys).find(|&k| hi[k] < lo[k]) {
        return Err(Error::EndBeforeStart {
            what: "window",
            row: key,
        });
    }
    Ok(())
}

fn check_offsets(offsets: &[usize], rows: usize, what: &'static str) -> Result<(), Error> {
    csr(what, offsets, rows)?;
    row_count(what, offsets.len() - 1)?;
    Ok(())
}

fn window_set(lo: &DateCol<'_>, hi: &DateCol<'_>, keys: usize) -> Result<SpanSet, Error> {
    let lo = dates::required("window start", lo)?;
    let hi = dates::required("window end", hi)?;
    let (lo, hi) = (lo.values(), hi.values());
    check_window(lo, hi, keys)?;
    let mut out = Builder::new(keys);
    for (&s, &e) in lo.iter().zip(hi) {
        out.push_days(s, e);
        out.close_key();
    }
    Ok(out.out)
}

/// Switches of a covariate that is 1 inside a set and 0 outside it, in the
/// form of `tmerge`'s time-dependent covariate: `(key, time, value)` rows in
/// key and time order.
///
/// The columns are those of `Observations` in `epistat_survival::tmerge`, so
/// `Observations { id: &s.key, time: &s.time, value: Some(&s.value) }` passes
/// them to `Tmerge::tdc`.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct Switches {
    /// The key of each switch.
    pub key: Vec<u32>,
    /// The time of each switch on the real scale, days since the key's origin.
    pub time: Vec<Option<f64>>,
    /// 1 where the covariate switches on and 0 where it switches off.
    pub value: Vec<Option<f64>>,
}

/// Follow-up rows that tile a window, each inside or outside a set, in the
/// counting-process form $(t_{\text{start}}, t_{\text{stop}}]$ of `tmerge`
/// and `SurvData`.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct FollowUpRows {
    /// The key of each row.
    pub key: Vec<u32>,
    /// The start of each row, days since the key's origin, excluded.
    pub tstart: Vec<f64>,
    /// The stop of each row, days since the key's origin, included.
    pub tstop: Vec<f64>,
    /// Whether the days of the row are in the set.
    pub inside: Vec<bool>,
}

impl SpanSet {
    /// The switches on and off of the indicator of the set, with times in days
    /// since `origin[k]` for key `k`.
    ///
    /// With $o$ the origin of the key, day $t$ is the interval
    /// $(t - o, t - o + 1]$ of the real time scale, so the days
    /// $[\text{start}, \text{end})$ of an interval are
    /// $(\text{start} - o, \text{end} - o]$: the covariate switches on at
    /// $\text{start} - o$ and off at $\text{end} - o$, and an event on day $t$
    /// has the time $t - o + 1$. Intervals of a key that touch, the end of one
    /// equal to the start of the next, give no switch between them.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when the set is malformed or `origin` does not
    /// have one entry per key.
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "day differences of register data are far below 2^53, and keys are checked against u32"
    )]
    pub fn switches(&self, origin: &DateCol<'_>) -> Result<Switches, Error> {
        let origin = dates::required("origin", origin)?;
        let origin = origin.values();
        self.check("span set")?;
        length("origin", self.n_keys(), origin.len())?;
        let mut out = Switches::default();
        for (key, &o) in origin.iter().enumerate() {
            let range = self.range(key);
            let mut row = range.start;
            while row < range.end {
                let s = self.start[row];
                let mut e = self.end[row];
                row += 1;
                while row < range.end && self.start[row] == e {
                    e = self.end[row];
                    row += 1;
                }
                for (day, value) in [(s, 1.0), (e, 0.0)] {
                    out.key.push(key as u32);
                    out.time
                        .push(Some((i128::from(day.unix_days()) - i128::from(o)) as f64));
                    out.value.push(Some(value));
                }
            }
        }
        Ok(out)
    }

    /// Rows that tile each key's window `[window_start, window_end)` of days,
    /// alternately inside and outside the set, as
    /// $(t_{\text{start}}, t_{\text{stop}}]$ in days since `origin`.
    ///
    /// With $o$ the origin of the key, the days $[a, b)$ of a row are
    /// $(a - o, b - o]$ on the real
    /// scale, as in [`SpanSet::switches`]. Parts of the set outside the window
    /// are not used, touching intervals give one row, and an empty window
    /// gives no row. A key whose set is empty in its window has one row
    /// outside.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when the set is malformed or a window or origin
    /// column does not have one entry per key, and [`Error::EndBeforeStart`]
    /// when a window ends before it starts.
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "day differences of register data are far below 2^53, and keys are checked against u32"
    )]
    pub fn follow_up_rows(
        &self,
        window_start: &DateCol<'_>,
        window_end: &DateCol<'_>,
        origin: &DateCol<'_>,
    ) -> Result<FollowUpRows, Error> {
        let inside = clip(self, window_start, window_end)?;
        let window_start = dates::required("window start", window_start)?;
        let window_end = dates::required("window end", window_end)?;
        let origin = dates::required("origin", origin)?;
        let (window_start, window_end, origin) =
            (window_start.values(), window_end.values(), origin.values());
        length("origin", self.n_keys(), origin.len())?;
        let mut out = FollowUpRows::default();
        let time = |day: i64, o: i64| (i128::from(day) - i128::from(o)) as f64;
        for key in 0..self.n_keys() {
            let (lo, hi, o) = (window_start[key], window_end[key], origin[key]);
            let mut push = |a: i64, b: i64, flag: bool| {
                if a < b {
                    out.key.push(key as u32);
                    out.tstart.push(time(a, o));
                    out.tstop.push(time(b, o));
                    out.inside.push(flag);
                }
            };
            let mut cursor = lo;
            let range = inside.range(key);
            let mut row = range.start;
            while row < range.end {
                let s = inside.start[row].unix_days();
                let mut e = inside.end[row].unix_days();
                row += 1;
                while row < range.end && inside.start[row].unix_days() == e {
                    e = inside.end[row].unix_days();
                    row += 1;
                }
                push(cursor, s, false);
                push(s, e, true);
                cursor = e;
            }
            push(cursor, hi, false);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        reason = "small whole numbers in test data"
    )]
    use crate::test_days::*;

    use super::*;

    fn set(keys: &[&[(i64, i64)]]) -> SpanSet {
        let mut s = SpanSet {
            key_offsets: vec![0],
            ..SpanSet::default()
        };
        for key in keys {
            for &(a, b) in *key {
                s.start.push(uday(a));
                s.end.push(uday(b));
            }
            s.key_offsets.push(s.start.len());
        }
        s
    }

    fn pieces(s: &SpanSet, key: usize) -> Vec<(i64, i64)> {
        s.range(key)
            .map(|r| (s.start[r].unix_days(), s.end[r].unix_days()))
            .collect()
    }

    #[test]
    fn hand_cases() {
        let a = set(&[&[(0, 10), (20, 30)]]);
        let b = set(&[&[(5, 8), (9, 22), (25, 26)]]);
        assert_eq!(
            pieces(&intersect(&a, &b).unwrap(), 0),
            [(5, 8), (9, 10), (20, 22), (25, 26)]
        );
        assert_eq!(
            pieces(&subtract(&a, &b).unwrap(), 0),
            [(0, 5), (8, 9), (22, 25), (26, 30)]
        );
    }

    #[test]
    fn touching_intervals_do_not_intersect() {
        let a = set(&[&[(0, 5)]]);
        let b = set(&[&[(5, 9)]]);
        assert!(intersect(&a, &b).unwrap().is_empty());
        assert_eq!(pieces(&subtract(&a, &b).unwrap(), 0), [(0, 5)]);
    }

    #[test]
    fn empty_keys_and_windows() {
        let a = set(&[&[], &[(1, 4)]]);
        let b = set(&[&[(0, 9)], &[]]);
        let i = intersect(&a, &b).unwrap();
        assert!(i.is_empty());
        assert_eq!(i.n_keys(), 2);
        assert_eq!(pieces(&subtract(&a, &b).unwrap(), 1), [(1, 4)]);
        let c = complement_within(&a, &ucol([0, 0]), &ucol([0, 6])).unwrap();
        assert_eq!(pieces(&c, 0), []);
        assert_eq!(pieces(&c, 1), [(0, 1), (4, 6)]);
    }

    #[test]
    fn clip_cuts_both_sides() {
        let a = set(&[&[(0, 10), (12, 20)]]);
        assert_eq!(
            pieces(&clip(&a, &ucol([5]), &ucol([15])).unwrap(), 0),
            [(5, 10), (12, 15)]
        );
    }

    #[test]
    fn refusals() {
        let ok = set(&[&[(0, 5)]]);
        assert!(SpanSet::new(vec![uday(5)], vec![uday(5)], vec![0, 1]).is_err());
        assert!(SpanSet::new(vec![uday(0), uday(4)], vec![uday(5), uday(9)], vec![0, 2]).is_err());
        assert!(SpanSet::new(vec![uday(4), uday(0)], vec![uday(5), uday(3)], vec![0, 2]).is_err());
        assert!(SpanSet::new(vec![uday(0)], vec![uday(5)], vec![0, 2]).is_err());
        assert!(intersect(&ok, &set(&[&[], &[]])).is_err());
        assert!(clip(&ok, &ucol([5]), &ucol([4])).is_err());
        assert!(clip(&ok, &ucol([]), &ucol([])).is_err());
        let last = Day::MAX.unix_days();
        assert!(matches!(
            SpanSet::from_closed(&ucol([0]), &ucol([last]), vec![0, 1]),
            Err(Error::DayOverflow { .. })
        ));
    }

    #[test]
    fn closed_ends_convert() {
        let s = SpanSet::from_closed(&ucol([1, 6]), &ucol([5, 7]), vec![0, 2]).unwrap();
        assert_eq!(s.end, udays(&[6, 8]));
        assert_eq!(s.last_days(), udays(&[5, 7]));
        assert_eq!(s.total_days(), 7);
    }

    #[test]
    fn closed_intervals_with_open_ends_fill_the_window() {
        let s = SpanSet::from_closed_within(
            &uocol([None, Some(20), Some(5), Some(40)]),
            &uocol([Some(9), None, Some(5), Some(60)]),
            &[0, 2, 3, 4],
            &ucol([0, 0, 0]),
            &ucol([30, 30, 30]),
        )
        .unwrap();
        assert_eq!(pieces(&s, 0), [(0, 10), (20, 30)]);
        // A one-day spell is one day long.
        assert_eq!(pieces(&s, 1), [(5, 6)]);
        // A spell after the window is dropped, and the key is empty.
        assert_eq!(pieces(&s, 2), []);
        let inverted = SpanSet::from_closed_within(
            &uocol([Some(5)]),
            &uocol([Some(4)]),
            &[0, 1],
            &ucol([0]),
            &ucol([9]),
        );
        assert!(inverted.is_err());
        let overlap = SpanSet::from_closed_within(
            &uocol([Some(0), Some(5)]),
            &uocol([Some(5), Some(9)]),
            &[0, 2],
            &ucol([0]),
            &ucol([20]),
        );
        assert!(overlap.is_err());
        assert!(
            SpanSet::from_closed_within(
                &uocol([None]),
                &uocol([None]),
                &[0, 1],
                &ucol([3]),
                &ucol([2])
            )
            .is_err()
        );
    }

    #[test]
    fn merged_spans_convert_key_by_key() {
        use crate::spans::merge_sorted_spans;
        let new_key = [true, false, false, true, true, false];
        let start = [1, 4, 9, 0, 3, 7];
        let last = [5, 6, 12, 2, 4, 8];
        let merged = merge_sorted_spans(&new_key, &start, &last, 0).unwrap();
        let s = SpanSet::from_merged_spans(&merged, &new_key, &ucol(start), &ucol(last)).unwrap();
        assert_eq!(s.n_keys(), 3);
        assert_eq!(pieces(&s, 0), [(1, 7), (9, 13)]);
        assert_eq!(pieces(&s, 1), [(0, 3)]);
        assert_eq!(pieces(&s, 2), [(3, 5), (7, 9)]);
        // With a grace the spans of a key still never share a day.
        let graced = merge_sorted_spans(&new_key, &start, &last, 3).unwrap();
        let s = SpanSet::from_merged_spans(&graced, &new_key, &ucol(start), &ucol(last)).unwrap();
        assert_eq!(pieces(&s, 0), [(1, 13)]);
        assert_eq!(pieces(&s, 2), [(3, 9)]);
        let empty = merge_sorted_spans(&[], &[], &[], 0).unwrap();
        assert!(
            SpanSet::from_merged_spans(&empty, &[], &ucol([]), &ucol([]))
                .unwrap()
                .is_empty()
        );
        assert!(
            SpanSet::from_merged_spans(&merged, &new_key[..3], &ucol(start), &ucol(last)).is_err()
        );
    }

    #[test]
    fn switches_join_touching_intervals_and_count_from_the_origin() {
        let a = set(&[&[(10, 15), (15, 20), (30, 31)], &[]]);
        let sw = a.switches(&ucol([10, 0])).unwrap();
        assert_eq!(sw.key, [0, 0, 0, 0]);
        assert_eq!(sw.time, [Some(0.0), Some(10.0), Some(20.0), Some(21.0)]);
        assert_eq!(sw.value, [Some(1.0), Some(0.0), Some(1.0), Some(0.0)]);
        assert!(a.switches(&ucol([0])).is_err());
    }

    #[test]
    fn follow_up_rows_tile_the_window() {
        let a = set(&[&[(5, 10), (10, 12), (20, 40)], &[], &[(0, 3)]]);
        let rows = a
            .follow_up_rows(&ucol([0, 0, 5]), &ucol([30, 7, 5]), &ucol([0, 0, 5]))
            .unwrap();
        let got: Vec<(u32, f64, f64, bool)> = (0..rows.key.len())
            .map(|i| (rows.key[i], rows.tstart[i], rows.tstop[i], rows.inside[i]))
            .collect();
        assert_eq!(
            got,
            [
                (0, 0.0, 5.0, false),
                (0, 5.0, 12.0, true),
                (0, 12.0, 20.0, false),
                (0, 20.0, 30.0, true),
                (1, 0.0, 7.0, false),
            ]
        );
        assert!(
            a.follow_up_rows(&ucol([0, 0]), &ucol([1, 1]), &ucol([0, 0]))
                .is_err()
        );
    }

    #[test]
    fn counts_of_raw_rows() {
        let c = validate_intervals(
            &uocol([Some(0), Some(5), None, Some(3), Some(1)]),
            &uocol([Some(4), Some(5), Some(2), Some(1), None]),
        )
        .unwrap();
        assert_eq!(
            c,
            IntervalCounts {
                valid: 1,
                empty: 1,
                missing: 2,
                inverted: 1
            }
        );
    }

    /// Day-by-day arrays decide every operation on random small sets.
    #[test]
    fn agrees_with_boolean_arrays_on_random_sets() {
        const DAYS: usize = 31;
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let random_set = |next: &mut dyn FnMut() -> u64| {
            let mut days = [false; DAYS];
            let mut pos = 0;
            let mut list = Vec::new();
            while pos < DAYS {
                pos += (next() % 4) as usize;
                let len = 1 + (next() % 5) as usize;
                if pos >= DAYS {
                    break;
                }
                let end = (pos + len).min(DAYS);
                list.push((pos as i64, end as i64));
                for d in &mut days[pos..end] {
                    *d = true;
                }
                pos = end + (next() % 2) as usize;
            }
            (list, days)
        };
        let to_days = |s: &SpanSet, key: usize| {
            let mut d = [false; DAYS];
            for (a, b) in pieces(s, key) {
                for x in a..b {
                    assert!(!d[x as usize], "overlap in output");
                    d[x as usize] = true;
                }
            }
            d
        };
        for _ in 0..4000 {
            let (la, da) = random_set(&mut next);
            let (lb, db) = random_set(&mut next);
            let (a, b) = (set(&[&la]), set(&[&lb]));
            let i = to_days(&intersect(&a, &b).unwrap(), 0);
            let s = to_days(&subtract(&a, &b).unwrap(), 0);
            let c = to_days(
                &complement_within(&a, &ucol([0]), &ucol([DAYS as i64])).unwrap(),
                0,
            );
            let lo = (next() % 20) as i64;
            let hi = lo + (next() % 12) as i64;
            let k = to_days(&clip(&a, &ucol([lo]), &ucol([hi])).unwrap(), 0);
            for x in 0..DAYS {
                assert_eq!(i[x], da[x] && db[x]);
                assert_eq!(s[x], da[x] && !db[x]);
                assert_eq!(c[x], !da[x]);
                assert_eq!(k[x], da[x] && (lo..hi).contains(&(x as i64)));
            }
        }
    }
}
