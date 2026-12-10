//! Civil date arithmetic on day counts, and the split of an interval of days
//! across the calendar years it spans.
//!
//! Dates are counts of days since 1970-01-01, negative before it, in the
//! proleptic Gregorian calendar. The conversions to and from year, month and
//! day, and the addition of whole years and months, are those of
//! [`epistat_core::day`], re-exported here under this crate's names:
//! [`days_from_civil`] is `from_civil`, [`civil_from_days`] is `to_civil` and
//! [`year_from_days`] is `year_of`. The algorithm and its reference are in
//! that module.
//!
//! # Algorithm
//!
//! The interval $[\text{start}, \text{end}]$ has both days included. Its
//! share of calendar year $y$, optionally clipped below at a floor day and
//! above at a cap day, is
//!
//! $$
//! \begin{aligned}
//! \operatorname{overlap}(y) &= \max\bigl(0, \min(\text{end}, \text{31 Dec } y, \text{cap}) - \max(\text{start}, \text{1 Jan } y, \text{floor}) + 1\bigr), \cr
//! \operatorname{length}(y) &= \begin{cases} 366 & \text{if } y \text{ is a leap year,} \cr 365 & \text{otherwise,} \end{cases}
//! \end{aligned}
//! $$
//!
//! for every year from the year of `start` to the year of `end`. The ratio
//! $\operatorname{overlap}(y) / \operatorname{length}(y)$ prorates an annual
//! value to the part of the year the interval covers. The overlaps of one
//! interval sum to its inclusive length when there is no floor and no cap,
//! and to the number of its days from the floor to the cap otherwise. A floor and a cap together apportion a window
//! of fixed length, such as the first year after an index date, over the
//! calendar years it spans ([`calendar_year_overlaps`]).
//!
//! # SAS epoch
//!
//! SAS stores a date as days since 1960-01-01 and a datetime as seconds since
//! 1960-01-01 00:00:00. The Unix epoch is 3 653 days, or 315 619 200 seconds,
//! later (10 years with 3 leap days, 1960, 1964 and 1968, times 86 400).
//! [`SAS_EPOCH_OFFSET_DAYS`] and [`SAS_EPOCH_OFFSET_SECONDS`] are those
//! offsets. A SAS date read as a Unix day is ten years off and nothing in the
//! number shows it, so SAS dates enter through `epistat_core::Day`, which
//! names the epoch: [`Day::from_sas_days`] for one date,
//! [`DateCol::sas`](epistat_core::DateCol::sas) for a column, and
//! [`day_from_sas_seconds`] for a datetime.
//!
//! ```
//! use epistat_core::Day;
//! use epistat_register::person_time::day_from_sas_seconds;
//!
//! let day = Day::from_sas_days(23_435).expect("a day");
//! assert_eq!(day.to_string(), "2024-02-29");
//! assert_eq!(day.unix_days(), 19_782);
//! let (when, seconds) = day_from_sas_seconds(23_435 * 86_400 + 3_600).expect("a day");
//! assert_eq!((when, seconds), (day, 3_600));
//! ```
//!
//! # Edge cases
//!
//! - An `end` in an earlier year than `start` spans no year and gives nothing.
//! - An `end` earlier than `start` in the same year gives that year with an
//!   overlap of zero, which is kept only under [`EmptyYears::Keep`].
//! - A floor after the end, a cap before the start, or a cap before the
//!   floor clips every overlap to zero. The years listed are those of
//!   `start` to `end` whatever the floor and cap, so with
//!   [`EmptyYears::Keep`] the
//!   years outside them are listed with an overlap of zero.
//!

use epistat_core::day::is_leap_year;
use epistat_core::{Col, Day};

use crate::Error;
use crate::error::length;

pub use crate::door::{YearOverlaps, Years};
pub use epistat_core::day::year_of as year_from_days;
pub use epistat_core::day::{add_months, add_years};
pub use epistat_core::day::{from_civil as days_from_civil, to_civil as civil_from_days};

/// Days from 1960-01-01, the SAS date epoch, to 1970-01-01: 3 653.
pub const SAS_EPOCH_OFFSET_DAYS: i64 = 3_653;

/// Seconds from 1960-01-01 00:00:00, the SAS datetime epoch, to
/// 1970-01-01 00:00:00: 315 619 200.
pub const SAS_EPOCH_OFFSET_SECONDS: i64 = SAS_EPOCH_OFFSET_DAYS * 86_400;

/// A SAS datetime, in seconds from 1960-01-01 00:00:00, as seconds from
/// 1970-01-01 00:00:00.
#[must_use]
pub const fn sas_seconds_to_unix(sas_seconds: i64) -> i64 {
    sas_seconds - SAS_EPOCH_OFFSET_SECONDS
}

/// Seconds from 1970-01-01 00:00:00 as a SAS datetime.
#[must_use]
pub const fn unix_seconds_to_sas(unix_seconds: i64) -> i64 {
    unix_seconds + SAS_EPOCH_OFFSET_SECONDS
}

/// The day of a SAS datetime, in seconds from 1960-01-01 00:00:00, and the
/// seconds since midnight of that day, from 0 to 86 399, also before 1960.
/// `None` for a day beyond [`Day::MIN`] to [`Day::MAX`].
#[must_use]
pub fn day_from_sas_seconds(sas_seconds: i64) -> Option<(Day, i64)> {
    let unix = sas_seconds_to_unix(sas_seconds);
    Some((
        Day::from_unix_days(unix.div_euclid(86_400))?,
        unix.rem_euclid(86_400),
    ))
}

/// One calendar year's share of an interval.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct YearOverlap {
    /// The calendar year.
    pub calendar_year: i64,
    /// Days of the interval in this year on or after the floor, both ends
    /// included, and zero rather than negative.
    pub overlap_days: i64,
    /// Length of the calendar year, 365 or 366.
    pub calendar_days: i64,
}

epistat_core::spec! {
    /// Which days of an interval count in [`calendar_year_overlaps`], and
    /// whether years without any are listed. By default every day counts and
    /// only years with overlap are listed.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct YearOverlapOptions {
        optional {
            /// Whether years with no overlap are listed.
            empty_years / get_empty_years: EmptyYears = EmptyYears::Skip, r _;
        }
        maybe {
            /// The first day that counts.
            floor / get_floor: Day, r _;
            /// The last day that counts.
            cap / get_cap: Day, r _;
        }
    }
}

impl Default for YearOverlapOptions {
    fn default() -> Self {
        Self::new()
    }
}

/// Whether [`calendar_year_overlaps`] lists the years of an interval in
/// which no day counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum EmptyYears {
    /// Only years with overlap are listed.
    #[default]
    Skip,
    /// Every year from that of `start` to that of `end` is listed, with an
    /// overlap of zero where no day counts.
    Keep,
}

/// Append to `out` the calendar years `[start, end]` spans, with its overlap
/// in each, every day counting and only years with overlap listed: the
/// defaults of [`YearOverlapOptions`]. [`calendar_year_overlaps_with`] takes
/// a floor, a cap and the empty years.
///
/// ```
/// use epistat_core::Day;
/// use epistat_register::person_time::calendar_year_overlaps;
///
/// let mut years = Vec::new();
/// calendar_year_overlaps(Day::civil(2019, 7, 1)?, Day::civil(2021, 3, 31)?, &mut years);
/// let days: Vec<_> = years.iter().map(|y| (y.calendar_year, y.overlap_days)).collect();
/// assert_eq!(days, [(2019, 184), (2020, 366), (2021, 90)]);
/// # Ok::<(), epistat_core::InputError>(())
/// ```
pub fn calendar_year_overlaps(start: Day, end: Day, out: &mut Vec<YearOverlap>) {
    calendar_year_overlaps_with(start, end, &YearOverlapOptions::new(), out);
}

/// Append to `out` the calendar years `[start, end]` spans, with its overlap in
/// each, counting only days from the floor to the cap of `options`.
///
/// The overlap with year $y$ is
/// $\min(\text{end}, \text{31 Dec } y, \text{cap}) - \max(\text{start}, \text{1 Jan } y, \text{floor}) + 1$,
/// clipped at zero, with a missing bound setting no limit. The years are those of
/// `start` to `end`; years with no overlap, outside the floor and the cap
/// included, are appended only under [`EmptyYears::Keep`]. A floor after the
/// cap counts no day. An `end` in an earlier year than `start` spans no year
/// and appends nothing, and an `end` earlier in the same year appends that
/// year with an overlap of zero.
///
/// ```
/// use epistat_core::Day;
/// use epistat_register::person_time::{YearOverlapOptions, calendar_year_overlaps_with};
///
/// // The first 365 days after an index date of 1 July 2020, within
/// // follow-up to the end of 2022.
/// let index = Day::civil(2020, 7, 1).expect("a date");
/// let options = YearOverlapOptions::new()
///     .floor(index)
///     .cap(index.checked_add_days(364).expect("a date"));
/// let mut out = Vec::new();
/// let end = Day::civil(2022, 12, 31).expect("a date");
/// calendar_year_overlaps_with(index, end, &options, &mut out);
/// let days: Vec<_> = out.iter().map(|y| (y.calendar_year, y.overlap_days)).collect();
/// assert_eq!(days, [(2020, 184), (2021, 181)]);
/// ```
pub fn calendar_year_overlaps_with(
    start: Day,
    end: Day,
    options: &YearOverlapOptions,
    out: &mut Vec<YearOverlap>,
) {
    let (start, end) = (start.unix_days(), end.unix_days());
    let keep_empty = options.empty_years == EmptyYears::Keep;
    let lower = options
        .floor
        .map_or(start, |floor| start.max(floor.unix_days()));
    let upper = options.cap.map_or(end, |cap| end.min(cap.unix_days()));
    // Only the years of `lower` to `upper` can have overlap, and they lie
    // within those of `start` to `end`, so without empty years the walk
    // covers them alone. The first day of each year is stepped from the
    // one before.
    let years = if keep_empty {
        year_from_days(start)..=year_from_days(end)
    } else if lower <= upper {
        year_from_days(lower)..=year_from_days(upper)
    } else {
        return;
    };
    let mut calendar_start = days_from_civil(*years.start(), 1, 1);
    for year in years {
        let calendar_days = if is_leap_year(year) { 366 } else { 365 };
        let calendar_end = calendar_start + calendar_days - 1;
        let overlap_days = (upper.min(calendar_end) - lower.max(calendar_start) + 1).max(0);
        if overlap_days > 0 || keep_empty {
            out.push(YearOverlap {
                calendar_year: year,
                overlap_days,
                calendar_days,
            });
        }
        calendar_start = calendar_end + 1;
    }
}

/// The calendar year that holds most of an interval: the year with the most
/// overlap days, the earlier on a tie. `years` and `overlap_days` are
/// parallel, as [`calendar_year_overlaps`] gives them; `None` when they are
/// empty.
///
/// # Errors
///
/// [`Error::Input`] when the columns differ in length.
pub fn dominant_year(years: &[i64], overlap_days: &[i64]) -> Result<Option<i64>, Error> {
    length("overlap_days", years.len(), overlap_days.len())?;
    Ok(years
        .iter()
        .zip(overlap_days)
        .min_by_key(|&(&year, &days)| (std::cmp::Reverse(days), year))
        .map(|(&year, _)| year))
}

/// The mean of yearly values weighted by each year's overlap days, over the
/// years that have a value, $\sum_y v_y d_y / \sum_y d_y$ with $v_y$ the value
/// and $d_y$ the overlap days of year $y$, summed in the order given.
/// A missing year leaves the weights of the others to sum alone, so a year of
/// life with one year's income recorded has that year's value. `None` when no
/// year with a value has overlap.
///
/// `values` is null in a year with no value: a [`Col`] borrowed from a
/// nullable column, or `&[Option<f64>]`, copied.
///
/// # Errors
///
/// [`Error::Input`] when the columns differ in length.
#[expect(clippy::cast_precision_loss, reason = "day counts are far below 2^53")]
pub fn overlap_weighted_mean<'a>(
    overlap_days: &[i64],
    values: impl Into<Col<'a, f64>>,
) -> Result<Option<f64>, Error> {
    let values = values.into();
    length("values", overlap_days.len(), values.len())?;
    let (mut weighted, mut days) = (0.0, 0_i64);
    for (row, &d) in overlap_days.iter().enumerate() {
        if let Some(value) = values.get(row) {
            weighted += value * d as f64;
            days += d;
        }
    }
    Ok((days != 0).then(|| weighted / days as f64))
}

#[cfg(test)]
mod tests {
    use crate::test_days::*;
    #[test]
    fn adding_years_and_months() {
        use crate::LeapBirthday::{February28, March1};
        let leap_day = days_from_civil(2000, 2, 29);
        assert_eq!(add_years(leap_day, 4, March1), days_from_civil(2004, 2, 29));
        assert_eq!(add_years(leap_day, 18, March1), days_from_civil(2018, 3, 1));
        assert_eq!(
            add_years(leap_day, 18, February28),
            days_from_civil(2018, 2, 28)
        );
        assert_eq!(
            add_years(days_from_civil(2020, 5, 17), -3, March1),
            days_from_civil(2017, 5, 17)
        );
        let jan31 = days_from_civil(2021, 1, 31);
        assert_eq!(add_months(jan31, 1), days_from_civil(2021, 2, 28));
        assert_eq!(add_months(jan31, 13), days_from_civil(2022, 2, 28));
        assert_eq!(
            add_months(days_from_civil(2020, 1, 31), 1),
            days_from_civil(2020, 2, 29)
        );
        assert_eq!(add_months(jan31, -2), days_from_civil(2020, 11, 30));
        assert_eq!(add_months(jan31, 0), jan31);
    }

    use super::*;

    /// The walk over every year of the interval with both calendar bounds
    /// converted per year.
    fn overlaps_by_every_year(
        start: i64,
        end: i64,
        options: &YearOverlapOptions,
    ) -> Vec<YearOverlap> {
        let lower = options
            .floor
            .map_or(start, |floor| start.max(floor.unix_days()));
        let upper = options.cap.map_or(end, |cap| end.min(cap.unix_days()));
        let mut out = Vec::new();
        for year in year_from_days(start)..=year_from_days(end) {
            let calendar_start = days_from_civil(year, 1, 1);
            let calendar_end = days_from_civil(year, 12, 31);
            let overlap_days = (upper.min(calendar_end) - lower.max(calendar_start) + 1).max(0);
            if overlap_days > 0 || options.empty_years == EmptyYears::Keep {
                out.push(YearOverlap {
                    calendar_year: year,
                    overlap_days,
                    calendar_days: calendar_end - calendar_start + 1,
                });
            }
        }
        out
    }

    #[test]
    fn the_walk_over_the_capped_years_gives_the_walk_over_every_year() {
        let mut state = 41_u64;
        let mut below = |m: u64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) % m).cast_signed()
        };
        let mut out = Vec::new();
        for _ in 0..50_000 {
            let start = -40_000 + below(80_000);
            let end = start - 400 + below(4_000);
            let (fb, fj, cb, cj) = (below(6), below(400), below(8), below(400));
            let bound = |b: i64, jitter: i64| (b != 0).then_some(start - 800 + b * 400 + jitter);
            let empty_years = if below(2) == 0 {
                EmptyYears::Keep
            } else {
                EmptyYears::Skip
            };
            let options = with_bounds(
                bound(fb, fj),
                bound(cb, cj),
                YearOverlapOptions::new().empty_years(empty_years),
            );
            out.clear();
            calendar_year_overlaps_with(uday(start), uday(end), &options, &mut out);
            assert_eq!(
                out,
                overlaps_by_every_year(start, end, &options),
                "{start} {end} {options:?}"
            );
        }
    }

    /// `options` with the floor and the cap that are given.
    fn with_bounds(
        floor: Option<i64>,
        cap: Option<i64>,
        options: YearOverlapOptions,
    ) -> YearOverlapOptions {
        let options = match floor {
            Some(floor) => options.floor(uday(floor)),
            None => options,
        };
        match cap {
            Some(cap) => options.cap(uday(cap)),
            None => options,
        }
    }

    fn split(start: i64, end: i64, floor: Option<i64>, keep_empty: bool) -> Vec<YearOverlap> {
        let empty_years = if keep_empty {
            EmptyYears::Keep
        } else {
            EmptyYears::Skip
        };
        let options = with_bounds(
            floor,
            None,
            YearOverlapOptions::new().empty_years(empty_years),
        );
        let mut out = Vec::new();
        calendar_year_overlaps_with(uday(start), uday(end), &options, &mut out);
        out
    }

    #[test]
    fn the_dominant_year_and_the_weighted_mean() {
        assert_eq!(dominant_year(&[2000, 2001], &[100, 265]), Ok(Some(2001)));
        assert_eq!(dominant_year(&[2000, 2001], &[183, 183]), Ok(Some(2000)));
        assert_eq!(dominant_year(&[], &[]), Ok(None));
        let mean = overlap_weighted_mean(&[100, 265], &[Some(1.0), Some(2.0)][..]);
        assert_eq!(mean, Ok(Some((100.0 + 530.0) / 365.0)));
        assert_eq!(
            overlap_weighted_mean(&[100, 265], &[None, Some(2.0)][..]),
            Ok(Some(2.0))
        );
        assert_eq!(overlap_weighted_mean(&[0], &[Some(2.0)][..]), Ok(None));
        // Columns of different lengths are refused.
        assert!(dominant_year(&[2000, 2001], &[100]).is_err());
        assert!(overlap_weighted_mean(&[100], &[Some(1.0), None][..]).is_err());
    }

    #[test]
    fn epoch_round_trips_known_dates() {
        assert_eq!(days_from_civil(1970, 1, 1), 0);
        assert_eq!(days_from_civil(2000, 1, 1), 10957);
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(18262), (2020, 1, 1));
        assert_eq!(year_from_days(days_from_civil(2019, 6, 15)), 2019);
        assert_eq!(year_from_days(-1), 1969);
    }

    #[test]
    fn leap_year_has_366_days() {
        let whole = |year| {
            split(
                days_from_civil(year, 1, 1),
                days_from_civil(year, 12, 31),
                None,
                false,
            )
        };
        assert_eq!(whole(2020)[0].calendar_days, 366);
        assert_eq!(whole(2020)[0].overlap_days, 366);
        assert_eq!(whole(2021)[0].calendar_days, 365);
        assert_eq!(whole(1900)[0].calendar_days, 365);
        assert_eq!(whole(2000)[0].calendar_days, 366);
    }

    #[test]
    fn an_interval_spanning_two_years_is_split_between_them() {
        let out = split(
            days_from_civil(2020, 7, 1),
            days_from_civil(2021, 6, 30),
            Some(days_from_civil(2020, 1, 1)),
            false,
        );
        assert_eq!(out.len(), 2);
        // Jul 1 .. Dec 31 of a leap year, then Jan 1 .. Jun 30.
        assert_eq!((out[0].calendar_year, out[0].overlap_days), (2020, 184));
        assert_eq!((out[1].calendar_year, out[1].overlap_days), (2021, 181));
    }

    #[test]
    fn the_floor_clips_early_days() {
        let jan1 = days_from_civil(2020, 1, 1);
        let out = split(jan1, days_from_civil(2020, 12, 31), Some(jan1 + 90), false);
        // 2020 is a leap year: 366 days less the 90 before the floor.
        assert_eq!(out[0].overlap_days, 276);
    }

    #[test]
    fn years_before_the_floor_are_kept_only_on_request() {
        let start = days_from_civil(2019, 6, 1);
        let end = days_from_civil(2021, 6, 1);
        let floor = Some(days_from_civil(2020, 3, 1));
        let dropped = split(start, end, floor, false);
        assert_eq!(dropped[0].calendar_year, 2020);
        let kept = split(start, end, floor, true);
        assert_eq!(kept.len(), 3);
        assert_eq!((kept[0].calendar_year, kept[0].overlap_days), (2019, 0));
    }

    fn capped(start: i64, end: i64, floor: Option<i64>, cap: Option<i64>) -> Vec<(i64, i64)> {
        let mut out = Vec::new();
        let options = with_bounds(
            floor,
            cap,
            YearOverlapOptions::new().empty_years(EmptyYears::Keep),
        );
        calendar_year_overlaps_with(uday(start), uday(end), &options, &mut out);
        out.iter()
            .map(|y| (y.calendar_year, y.overlap_days))
            .collect()
    }

    #[test]
    fn the_cap_clips_late_days_as_the_floor_clips_early_ones() {
        let start = days_from_civil(2019, 6, 1);
        let end = days_from_civil(2021, 6, 1);
        // 31 May 2020 caps 2020 at 152 days of a leap year and empties 2021.
        let cap = Some(days_from_civil(2020, 5, 31));
        assert_eq!(
            capped(start, end, None, cap),
            [(2019, 214), (2020, 152), (2021, 0)]
        );
        let floor = Some(days_from_civil(2020, 3, 1));
        assert_eq!(
            capped(start, end, floor, cap),
            [(2019, 0), (2020, 92), (2021, 0)]
        );
        // A cap on the floor day counts that day; a cap before it none.
        assert_eq!(
            capped(start, end, floor, floor),
            [(2019, 0), (2020, 1), (2021, 0)]
        );
        let before = floor.map(|f| f - 1);
        assert_eq!(
            capped(start, end, floor, before),
            [(2019, 0), (2020, 0), (2021, 0)]
        );
        // A cap after the end changes nothing.
        let late = Some(end + 1000);
        assert_eq!(
            capped(start, end, None, late),
            capped(start, end, None, None)
        );
        let mut dropped = Vec::new();
        let options = with_bounds(None, cap, YearOverlapOptions::new());
        calendar_year_overlaps_with(uday(start), uday(end), &options, &mut dropped);
        assert_eq!(dropped.len(), 2);
    }

    #[test]
    fn an_end_before_the_start_spans_nothing_or_an_empty_year() {
        let day = days_from_civil(2020, 5, 5);
        assert_eq!(split(day, days_from_civil(2019, 5, 5), None, true), []);
        let same_year = split(day, day - 3, None, true);
        assert_eq!(same_year.len(), 1);
        assert_eq!(same_year[0].overlap_days, 0);
        assert_eq!(split(day, day - 3, None, false), []);
    }

    #[test]
    fn the_overlaps_sum_to_the_inclusive_length() {
        let start = days_from_civil(1996, 2, 29);
        for length in [0_i64, 1, 305, 366, 1461, 4000] {
            let total: i64 = split(start, start + length, None, false)
                .iter()
                .map(|year| year.overlap_days)
                .sum();
            assert_eq!(total, length + 1);
        }
    }

    #[expect(
        clippy::cast_possible_wrap,
        reason = "a copy of the tool's code, where a month and a day are small"
    )]
    /// `days_since_sas_epoch` of `sas7bdat-writer` (and `days_from_civil` of
    /// `register-delivery`, which is the same arithmetic in another type).
    fn tool_days_since_sas_epoch(year: i32, month: u32, day: u32) -> f64 {
        let adjusted_year = if month <= 2 { year - 1 } else { year };
        let era = if adjusted_year >= 0 {
            adjusted_year
        } else {
            adjusted_year - 399
        } / 400;
        let year_of_era = adjusted_year - era * 400;
        let day_of_year =
            (153 * (if month > 2 { month - 3 } else { month + 9 }) as i32 + 2) / 5 + day as i32 - 1;
        let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
        f64::from(era * 146_097 + day_of_era - 719_468 + 3_653)
    }

    /// `iso_date` of `dst-disclose`, applied to days from 1970-01-01.
    fn tool_iso_date(days: i64) -> String {
        let z = days + 719_468;
        let era = z.div_euclid(146_097);
        let doe = z.rem_euclid(146_097);
        let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let day = doy - (153 * mp + 2) / 5 + 1;
        let month = if mp < 10 { mp + 3 } else { mp - 9 };
        let year = yoe + era * 400 + i64::from(month <= 2);
        format!("{year:04}-{month:02}-{day:02}")
    }

    #[test]
    fn the_sas_epoch_is_3653_days_and_the_tools_agree() {
        assert_eq!(SAS_EPOCH_OFFSET_DAYS, 3_653);
        assert_eq!(SAS_EPOCH_OFFSET_DAYS, epistat_core::day::SAS_OFFSET_DAYS);
        assert_eq!(SAS_EPOCH_OFFSET_SECONDS, 315_619_200);
        let sas_of = |y, m, d| Day::civil(y, m, d).unwrap().sas_days();
        assert_eq!(sas_of(1960, 1, 1), 0);
        assert_eq!(sas_of(1970, 1, 1), 3_653);
        assert_eq!(Day::from_sas_days(-1).unwrap().to_civil(), (1959, 12, 31));
        for sas in -40_000..60_000 {
            let day = Day::from_sas_days(sas).unwrap();
            let (y, m, d) = day.to_civil();
            assert_eq!(sas_of(y, m, d), sas);
            let tool = tool_days_since_sas_epoch(
                i32::try_from(y).unwrap(),
                u32::try_from(m).unwrap(),
                u32::try_from(d).unwrap(),
            );
            assert_eq!(tool.to_bits(), (sas as f64).to_bits());
            assert_eq!(
                tool_iso_date(day.unix_days()),
                format!("{y:04}-{m:02}-{d:02}")
            );
            assert_eq!(day.to_string(), format!("{y:04}-{m:02}-{d:02}"));
        }
    }

    #[test]
    fn sas_seconds_split_into_a_day_and_a_time_of_day() {
        let day = |y, m, d| Day::civil(y, m, d).unwrap();
        assert_eq!(day_from_sas_seconds(0), Some((day(1960, 1, 1), 0)));
        assert_eq!(
            day_from_sas_seconds(SAS_EPOCH_OFFSET_SECONDS + 86_399),
            Some((day(1970, 1, 1), 86_399))
        );
        assert_eq!(day_from_sas_seconds(-1), Some((day(1959, 12, 31), 86_399)));
        assert_eq!(day_from_sas_seconds(i64::MAX), None);
        assert_eq!(sas_seconds_to_unix(unix_seconds_to_sas(-5)), -5);
    }
}
