//! The engine forms of [`sccs`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// A risk window: the times from `from` to `to` after an exposure date, as
/// $[\text{date} + \text{from}, \text{date} + \text{to})$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindowSpec {
    /// The start relative to the exposure date, negative for a pre-exposure
    /// window.
    pub from: f64,
    /// The end relative to the exposure date, greater than `from`; infinite
    /// for a window that lasts to the end of observation.
    pub to: f64,
}

/// One exposure series: the exposure dates of each person and the risk
/// windows that every date of the series opens.
///
/// The dates are ragged: person `i` has `dates[offsets[i]..offsets[i + 1]]`.
#[derive(Debug, Clone, Copy, Default)]
pub struct ExposureSeries<'a> {
    /// The offsets of each person's dates, one more entry than people.
    pub offsets: &'a [usize],
    /// The exposure dates. A date outside the observation period is allowed,
    /// since its windows may reach into it.
    pub dates: &'a [f64],
    /// The risk windows of the series, which do not overlap one another.
    pub windows: &'a [WindowSpec],
}

/// The first day of a season, as a day of the calendar year.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeasonStart {
    /// The month, 1 to 12.
    pub month: u32,
    /// The day of the month. 29 February is refused, since it is missing in
    /// most years.
    pub day: u32,
}

/// Cuts on the calendar: calendar periods and seasons.
///
/// The time of the pieces is in days, and `origin` places each person's time
/// scale on the calendar: time `t` of person `i` is `t` days after the day
/// `origin[i]`. With time as age in days, `origin` is the date of birth; with
/// time as days since 1970-01-01, it is that day, `Day::default()`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Calendar<'a> {
    /// The day at time 0 of each person.
    pub origin: &'a [Day],
    /// Strictly increasing calendar dates. Calendar period $c$ is
    /// $[\text{cut}_ {c-1}, \text{cut}_ c)$, with period 0 before the first cut.
    pub cuts: &'a [Day],
    /// The first days of the seasons, in calendar order from 1 January and at
    /// least two when given. Season `s` runs from `season_starts[s]` to the day
    /// before the next start; the days of the year before the first start
    /// belong to the last season, and season 0 is the reference.
    pub season_starts: &'a [SeasonStart],
}

/// The observation, events and exposures of the people, and how to cut them.
///
/// Events are ragged: person `i` has the entries
/// `events[event_offsets[i]..event_offsets[i + 1]]`. Fields left out with
/// `..PieceSpec::default()` are empty: no exposure, no age cut, no calendar.
#[derive(Debug, Clone, Copy, Default)]
pub struct PieceSpec<'a> {
    /// The start of observation of each person.
    pub start: &'a [f64],
    /// The end of observation of each person, after `start`, exclusive.
    pub end: &'a [f64],
    /// The offsets of each person's events, one more entry than people.
    pub event_offsets: &'a [usize],
    /// The event times, each in `[start, end)` of its person.
    pub events: &'a [f64],
    /// The exposure series. Each has its own windows and its own columns in
    /// the design, and windows of different series may overlap.
    pub exposures: &'a [ExposureSeries<'a>],
    /// The strictly increasing age cut points. Age band `b` is `[cut_(b-1),
    /// cut_b)`, with band 0 below the first cut.
    pub age_cuts: &'a [f64],
    /// Calendar periods and seasons, when the time is in days.
    pub calendar: Option<Calendar<'a>>,
}

/// Cuts the observation period of each person into pieces of constant age
/// band, risk window of each exposure series, season and calendar period, and
/// counts the events in each. See the module documentation for the rules.
///
/// # Errors
///
/// An input error when the columns and offsets disagree in length, a time is
/// not finite, an observation period is empty, an event lies outside its
/// person's observation period, the age or calendar cut points are not
/// strictly increasing, a window is empty, two windows of one series overlap,
/// or a season start is not a day of every year or out of calendar order.
pub fn build(spec: &PieceSpec<'_>) -> Result<Pieces> {
    let n = check_spec(spec)?;
    let blocks = ordered_reduce(
        n,
        PERSON_BLOCK,
        64,
        |r| {
            let mut part = empty(spec);
            let mut status = Ok(());
            for i in r {
                if let Err(e) = cut_person(spec, i, &mut part) {
                    status = Err(e);
                    break;
                }
            }
            (part, status)
        },
        |total, next| {
            if total.1.is_ok() {
                if next.1.is_err() {
                    total.1 = next.1;
                } else {
                    total.0.person.extend(next.0.person);
                    total.0.start.extend(next.0.start);
                    total.0.end.extend(next.0.end);
                    total.0.events.extend(next.0.events);
                    total.0.age_band.extend(next.0.age_band);
                    total.0.season.extend(next.0.season);
                    total.0.calendar_period.extend(next.0.calendar_period);
                    for (w, v) in total.0.window.iter_mut().zip(next.0.window) {
                        w.extend(v);
                    }
                }
            }
        },
    );
    blocks.1?;
    Ok(blocks.0)
}
