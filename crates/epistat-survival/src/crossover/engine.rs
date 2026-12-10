//! The engine forms of [`crossover`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// The first and last day of the stratum of each event, both included, for
/// strata the caller defines.
#[derive(Debug, Clone, Copy)]
pub struct EventStrata<'a> {
    /// The first day of the stratum of each event.
    pub first: &'a [Day],
    /// The last day of the stratum of each event.
    pub last: &'a [Day],
}

/// The days of observation of each event's person, both ends included.
#[derive(Debug, Clone, Copy)]
pub struct Observation<'a> {
    /// The first observed day of each event's person.
    pub start: &'a [Day],
    /// The last observed day of each event's person.
    pub end: &'a [Day],
}

/// Intervals of exposure, both ends included, one per element.
#[derive(Debug, Clone, Copy)]
pub struct ExposureIntervals<'a> {
    /// The id of the person of each interval.
    pub id: &'a [u32],
    /// The first day of each interval.
    pub start: &'a [Day],
    /// The last day of each interval, not before the first.
    pub end: &'a [Day],
}

/// Builds the hazard and referent windows of each event.
///
/// `event_day` and `person` have one entry per event, and so does each column
/// of `observation` when given. `hazard_days` is the length $h$ of the hazard
/// window, at least 1, and `lag` the days between its end and the event, at
/// least 0. See the module documentation for what is dropped.
///
/// # Errors
///
/// An input error when the columns differ in length, `hazard_days` is below
/// 1, `lag` is negative, a referent has no window or a step below
/// `hazard_days` (below 7 days for a time-stratified referent, whose smallest
/// shift is 7, and below the spacing of a stratified one), a fixed stratum or
/// a spacing is shorter than a day, an observation period ends before it
/// starts, there are more events than a `u32` addresses, or a window kept
/// reaches beyond the days a [`Day`] holds.
pub fn build_windows(
    event_day: &[Day],
    person: &[u32],
    hazard_days: i64,
    lag: i64,
    referent: Referent,
    observation: Option<Observation<'_>>,
) -> Result<Windows> {
    let smallest = match referent {
        Referent::Unidirectional { n, step } | Referent::Bidirectional { n, step } => {
            if n == 0 {
                return Err(Error::options("a referent needs at least one window"));
            }
            step
        }
        Referent::TimeStratified { unit } => {
            check_unit(unit)?;
            7
        }
        Referent::Stratified { unit, spacing } => {
            check_unit(unit)?;
            if spacing < 1 {
                return Err(Error::options(format!(
                    "the spacing of the referents is {spacing}, which is less than a day"
                )));
            }
            spacing
        }
    };
    check_events(event_day, person, hazard_days, lag, smallest, observation)?;
    build_with(event_day, person, hazard_days, lag, observation, |_, t| {
        shifts(t, referent)
    })
}

/// Builds the hazard and referent windows of each event with strata the
/// caller defines: the referents of event `i` are the shifts that are
/// nonzero multiples of `spacing` days and keep the event day within
/// $[\text{first} _i, \text{last} _i]$. Otherwise as [`build_windows`].
///
/// # Errors
///
/// As [`build_windows`], and when the strata do not have one entry per event
/// or an event day is not within its stratum, or `spacing` is below
/// `hazard_days`.
pub fn build_windows_in_strata(
    event_day: &[Day],
    person: &[u32],
    hazard_days: i64,
    lag: i64,
    strata: EventStrata<'_>,
    spacing: i64,
    observation: Option<Observation<'_>>,
) -> Result<Windows> {
    let n = event_day.len();
    check_lengths(&[
        ("event_day", n),
        ("strata first", strata.first.len()),
        ("strata last", strata.last.len()),
    ])?;
    if let Some(i) =
        (0..n).find(|&i| !(strata.first[i] <= event_day[i] && event_day[i] <= strata.last[i]))
    {
        return Err(Error::value(format!(
            "event {i} on day {} is not within its stratum [{}, {}]",
            event_day[i], strata.first[i], strata.last[i]
        )));
    }
    if spacing < 1 {
        return Err(Error::options(format!(
            "the spacing of the referents is {spacing}, which is less than a day"
        )));
    }
    check_events(event_day, person, hazard_days, lag, spacing, observation)?;
    build_with(event_day, person, hazard_days, lag, observation, |i, t| {
        stratum_shifts(
            t,
            strata.first[i].unix_days(),
            strata.last[i].unix_days(),
            spacing,
        )
    })
}

/// The exposure in each window: the days of the window covered by the
/// intervals of the window's person, or whether there are any, as
/// [`Measure`] says.
///
/// Intervals that overlap or touch are merged first, so a day is counted once.
///
/// # Errors
///
/// An input error when the columns of `exposure` differ in length, an
/// interval ends before it starts, or the columns of `windows` differ in
/// length.
pub fn exposure_in_windows(
    windows: &Windows,
    exposure: &ExposureIntervals<'_>,
    measure: Measure,
) -> Result<Vec<f64>> {
    let m = exposure.id.len();
    check_lengths(&[
        ("exposure id", m),
        ("exposure start", exposure.start.len()),
        ("exposure end", exposure.end.len()),
    ])?;
    if let Some(i) = (0..m).find(|&i| exposure.end[i] < exposure.start[i]) {
        return Err(Error::value(format!(
            "exposure interval {i} ends before it starts"
        )));
    }
    check_lengths(&[
        ("windows set", windows.len()),
        ("windows id", windows.id.len()),
        ("windows start", windows.start.len()),
        ("windows end", windows.end.len()),
    ])?;
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by_key(|&i| (exposure.id[i], exposure.start[i], exposure.end[i]));
    // Merged intervals as (person, start, end) in day counts, sorted.
    let mut merged: Vec<(u32, i64, i64)> = Vec::with_capacity(m);
    for &i in &order {
        let (p, a, b) = (
            exposure.id[i],
            exposure.start[i].unix_days(),
            exposure.end[i].unix_days(),
        );
        match merged.last_mut() {
            Some(last) if last.0 == p && a <= last.2.saturating_add(1) => last.2 = last.2.max(b),
            _ => merged.push((p, a, b)),
        }
    }
    let out = (0..windows.len())
        .into_par_iter()
        .map(|r| {
            let (p, a, b) = (
                windows.id[r],
                windows.start[r].unix_days(),
                windows.end[r].unix_days(),
            );
            let mut k = merged.partition_point(|&(q, _, e)| (q, e) < (p, a));
            let mut days = 0_i64;
            while k < merged.len() && merged[k].0 == p && merged[k].1 <= b {
                days += merged[k].2.min(b) - merged[k].1.max(a) + 1;
                k += 1;
            }
            match measure {
                Measure::Days => days as f64,
                Measure::Indicator => f64::from(u8::from(days > 0)),
            }
        })
        .collect();
    Ok(out)
}

/// The two columns of the case-time-control model: the exposure, and the
/// exposure times the group, 1 for the sets of the cases and 0 for the sets of
/// the control persons.
///
/// # Errors
///
/// An input error when the two have different lengths or an exposure is not
/// finite.
pub fn case_time_control_design(exposure: &[f64], case_group: &[bool]) -> Result<Mat<f64>> {
    check_lengths(&[
        ("exposure", exposure.len()),
        ("case_group", case_group.len()),
    ])?;
    refuse_non_finite(exposure, "exposure")?;
    Ok(Mat::from_fn(exposure.len(), 2, |i, j| {
        if j == 0 || case_group[i] {
            exposure[i]
        } else {
            0.0
        }
    }))
}
