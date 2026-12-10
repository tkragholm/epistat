//! Windows for the case-crossover and case-time-control designs: the hazard
//! window before each event, its referent windows, and the exposure in each.
//! The analysis of the windows is [`clogit`](crate::clogit::Clogit).
//!
//! # Design
//!
//! Each case is compared with itself. For an event on day $t$, the hazard
//! window is the $h$ days $[t - l - h,\ t - l - 1]$ before it, with $l$ the lag,
//! and each referent window is the hazard window moved by a shift $s$,
//! $[t - l - h + s,\ t - l - 1 + s]$ \[1\]. A set holds the hazard window, the
//! case, and its referent windows, the controls, and the analysis is the
//! conditional logistic regression of the exposure in the window on the case
//! indicator within sets. Days are [`Day`]s, and both ends of a window are
//! included; lengths, lags and shifts are whole numbers of days. The shifts are those of the [`Referent`]
//! chosen:
//!
//! - [`Referent::Unidirectional`]: $-\text{step}, -2\thinspace\text{step}, \dots, -n\thinspace\text{step}$, windows
//!   before the hazard window only.
//! - [`Referent::Bidirectional`]: the same on both sides,
//!   $\pm\text{step}, \dots, \pm n\thinspace\text{step}$ \[2\].
//! - [`Referent::TimeStratified`]: every nonzero shift that is a multiple of 7 days
//!   and puts the day $t + s$ in the same stratum as $t$: the calendar month,
//!   quarter or year, or a block of fixed length ([`StratumUnit`]). The
//!   referents are the days with the same weekday as the event in the same
//!   stratum, which keeps the referent days balanced around the event and
//!   avoids the bias of unidirectional selection when the exposure trends
//!   \[3, 4\].
//! - [`Referent::Stratified`]: the same with a spacing other than 7 days, 14
//!   or 28 to keep the weekday with fewer referents, or at least the hazard
//!   window for a hazard window longer than a week, such as 35 days in the
//!   calendar year for a 30-day window.
//! - [`build_windows_in_strata`]: the same with a stratum the caller gives for
//!   each event, such as one that follows a holiday calendar.
//!
//! A referent window is dropped when it contains the event day or does not lie
//! within the observation period of the person, and a set that has no referent
//! left is dropped with its case. A set whose hazard window is not within
//! observation is dropped too. Each of these is counted or listed in
//! [`Windows`]. The shifts must be at least $h$ days apart from zero (a step,
//! and for time stratification 7 days or the spacing, of at least `h`) so that
//! referent windows do not overlap the hazard window.
//!
//! # Exposure
//!
//! [`exposure_in_windows`] measures each window against the intervals of an
//! exposure series, such as the days covered by a dispensing: the number of days
//! of the window covered by any interval of the person, which counts a day
//! covered by two intervals once, or whether that number is above zero. The
//! intervals are sorted and merged by person, and each window is found by binary
//! search, so the cost is $O((I + W) \log I)$ for $I$ intervals and $W$ windows.
//!
//! # Case-time-control
//!
//! The case-time-control design \[5\] adds sets of control persons, built the
//! same way at a date matched to each case, and fits the conditional logistic
//! model with the exposure and the product of the exposure and the group (1 for the sets of
//! the cases and 0 for the sets of the controls). [`case_time_control_design`]
//! forms those two columns. $\exp(\hat\beta_{\text{exposure}})$ is the odds ratio
//! of the control persons, the time trend of the exposure, and $\exp(\hat\beta_{\text{interaction}})$ is the ratio of the case odds ratio to it, the case-time-control
//! estimate. It removes the bias of a trend in the exposure only if the trend is
//! the same in cases and controls, which fails when it differs for reasons
//! related to the event \[6\]. The matching of the control persons is the
//! caller's, by `epistat-matching` or by [`sample_controls`](crate::engine::crossover::sample_controls), which draws
//! control persons at the date of each case: people without the event by
//! then for the case-time-control design, or people who have it later for the
//! case-case-time-control design \[7\], whose controls are closer to the cases
//! in whatever leads to the event. [`case_time_control_windows`](crate::engine::crossover::case_time_control_windows) builds the
//! windows of both and the group of each window.
//!
//! # Agreement with R
//!
//! The tests compare every window and every count of the construction with an
//! explicit R loop over calendar days (R's `Date`, for weekday and month
//! length), the exposure with the union of days in R, and the analysis with
//! `survival::clogit`, with the exact likelihood and with a cluster-robust
//! variance by the approximate method and `cluster(person)`. The
//! time-stratified referents by month, 7 and 14 days apart, are compared with
//! the referent days of `rSPARCS::CXover.data` (rSPARCS 0.1.1), and the
//! analysis in fixed 28- and 35-day strata and by month with
//! `season::casecross` (season 0.3.16), which puts the hazard on the event day
//! itself; a hazard window here ends the day before, so its one-day windows
//! stand for the day after them. No R package samples control persons at the
//! case's date by these rules, so [`sample_controls`](crate::engine::crossover::sample_controls) is checked for
//! eligibility, uniformity and thread independence on its own.
//!
//! # References
//!
//! 1. Maclure M. The case-crossover design: a method for studying transient
//!    effects on the risk of acute events. Am J Epidemiol 1991;133(2):144-53.
//! 2. Navidi W. Bidirectional case-crossover designs for exposures with time
//!    trends. Biometrics 1998;54(2):596-605.
//! 3. Lumley T, Levy D. Bias in the case-crossover design: implications for
//!    studies of air pollution. Environmetrics 2000;11(6):689-704.
//! 4. Janes H, Sheppard L, Lumley T. Case-crossover analyses of air pollution
//!    exposure data: referent selection strategies and their implications for
//!    bias. Epidemiology 2005;16(6):717-26.
//! 5. Suissa S. The case-time-control design. Epidemiology 1995;6(3):248-53.
//! 6. Greenland S. Confounding and exposure trends in case-crossover and
//!    case-time-control designs. Epidemiology 1996;7(3):231-9.
//! 7. Wang S, Linkletter C, Maclure M, Dore D, Mor V, Buka S, et al. Future
//!    cases as present controls to adjust for exposure trend bias in
//!    case-only studies. Epidemiology 2011;22(4):568-74.

pub(crate) mod controls;

pub use controls::{CaseTimeControlWindows, ControlRule, Controls};

use core::fmt;

use epistat_core::role::Role;
use epistat_core::{CodeOrder, Day, InputError, Table, day};
use epistat_linalg::Mat;
use rayon::prelude::*;

use crate::bind::{self, Subjects};
use crate::check::{check_lengths, refuse_non_finite};
use crate::error::{Error, Result};

pub(crate) mod engine;
pub(crate) use engine::*;

epistat_core::spec! {
    /// The hazard and referent windows of a case-crossover design, one set
    /// per event: the person, the event date and the observation period by
    /// column name, the window length, the lag and the referents.
    ///
    /// [`apply`](Self::apply) gives the [`Windows`], whose sets are the
    /// rows of the events table; [`exposure`](Self::exposure) measures each
    /// window against a table of exposure intervals; the analysis of the
    /// windows is [`Clogit`](crate::Clogit). The sampling of control
    /// persons of the case-time-control design is on the engine path,
    /// [`engine::crossover::sample_controls`](crate::engine::crossover::sample_controls).
    /// See the [module documentation](self).
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_survival::crossover::{Crossover, Measure, Referent, StratumUnit};
    ///
    /// let events = Table::builder()
    ///     .col("id", [1, 2])
    ///     .unix_days("onset", &[19_000_i64, 19_100])
    ///     .build()?;
    /// let design = Crossover::new("id", "onset", 1, Referent::TimeStratified { unit: StratumUnit::Month });
    /// let windows = design.apply(&events)?;
    /// let dispensed = Table::builder()
    ///     .col("id", [1])
    ///     .unix_days("from", &[18_990_i64])
    ///     .unix_days("to", &[19_010_i64])
    ///     .build()?;
    /// let exposed = design.exposure(&windows, &events, &dispensed, "from", "to", Measure::Indicator)?;
    /// assert_eq!(exposed.len(), windows.len());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct Crossover {
        required {
            /// The column of the person, in the events table and in every
            /// table of exposure intervals.
            id / get_id: String as into, r _;
            /// The date column of the event.
            event_date / get_event_date: String as into, r _;
            /// The length of the hazard window in days, at least 1.
            hazard_days / get_hazard_days: i64, r _;
            /// How the referent windows are chosen.
            referent / get_referent: Referent, r _;
        }
        optional {
            /// The days between the end of the hazard window and the event.
            lag_days / get_lag_days: i64 = 0, r _;
        }
        maybe {
            /// The date column of the first day each person is observed.
            entry / get_entry: String as into, r _;
            /// The date column of the last day each person is observed.
            exit / get_exit: String as into, r _;
        }
    }
}

impl Crossover {
    /// The windows of the events in `events`, one set per row.
    ///
    /// # Errors
    ///
    /// An input error for a column that is missing, of the wrong kind or
    /// null, only one of [`entry`](Self::entry) and [`exit`](Self::exit),
    /// and the errors of
    /// [`engine::crossover::build_windows`](crate::engine::crossover::build_windows).
    pub fn apply(&self, events: &Table<'_>) -> Result<Windows> {
        let person = Role::new("id", self.get_id()).code(events, CodeOrder::FirstSeen)?;
        let day = bind::days(events, "event_date", self.get_event_date())?;
        let observed = match (self.get_entry(), self.get_exit()) {
            (Some(entry), Some(exit)) => Some((
                bind::days(events, "entry", entry)?,
                bind::days(events, "exit", exit)?,
            )),
            (None, None) => None,
            _ => {
                return Err(Error::options(
                    "entry and exit: give both ends of the observation period, or neither",
                ));
            }
        };
        build_windows(
            &day,
            person.codes().values(),
            *self.get_hazard_days(),
            *self.get_lag_days(),
            *self.get_referent(),
            observed
                .as_ref()
                .map(|(start, end)| Observation { start, end }),
        )
    }

    /// The exposure in each window of `windows`, made by
    /// [`apply`](Self::apply) from `events`, from the intervals of
    /// `intervals`: the person in the column [`id`](Self::id), and the
    /// first and last day of each interval in the date columns `start` and
    /// `end`. A person of `intervals` without an event is not read.
    ///
    /// # Errors
    ///
    /// An input error for a column that is missing, of the wrong kind or
    /// null, an interval that ends before it starts, and `windows` not made
    /// from `events`.
    pub fn exposure(
        &self,
        windows: &Windows,
        events: &Table<'_>,
        intervals: &Table<'_>,
        start: &str,
        end: &str,
        measure: Measure,
    ) -> Result<Vec<f64>> {
        let person = Role::new("id", self.get_id()).code(events, CodeOrder::FirstSeen)?;
        let subjects = Subjects::of(self.get_id(), &person);
        let coded = Role::new("id", self.get_id()).code(intervals, CodeOrder::FirstSeen)?;
        let id = subjects.codes_in(&coded);
        let start = bind::days(intervals, "start", start)?;
        let end = bind::days(intervals, "end", end)?;
        exposure_in_windows(
            windows,
            &ExposureIntervals {
                id: &id,
                start: &start,
                end: &end,
            },
            measure,
        )
    }
}

impl fmt::Display for Windows {
    /// The sets and windows, and what was dropped.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let sets = self.is_case.iter().filter(|&&case| case).count();
        write!(
            f,
            "{sets} sets, {} windows; dropped: {} sets without a referent, {} with the hazard \
             window outside observation, {} referents outside observation, {} on the event day",
            self.len(),
            self.sets_without_referent.len(),
            self.sets_case_outside_observation.len(),
            self.n_referents_outside_observation,
            self.n_referents_on_event_day
        )
    }
}

/// The calendar stratum within which time-stratified referents are chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum StratumUnit {
    /// The same calendar month and year.
    Month,
    /// The same calendar quarter and year: January to March, April to June,
    /// July to September, October to December.
    Quarter,
    /// The same calendar year.
    Year,
    /// Consecutive blocks of `length` days, one of them starting on
    /// `origin`, as the strata of `season::casecross` with `stratalength`.
    Fixed {
        /// The first day of a stratum.
        origin: Day,
        /// The days of each stratum, at least 1.
        length: i64,
    },
}

/// How the referent windows of an event are chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum Referent {
    /// $n$ windows before the hazard window, `step` days apart.
    Unidirectional {
        /// The number of referent windows.
        n: usize,
        /// The days between windows, at least the hazard window length.
        step: i64,
    },
    /// $n$ windows on each side of the hazard window, `step` days apart.
    Bidirectional {
        /// The number of referent windows on each side.
        n: usize,
        /// The days between windows, at least the hazard window length.
        step: i64,
    },
    /// The same weekday within the calendar stratum of the event: every
    /// shift that is a multiple of 7 days and stays in the stratum.
    TimeStratified {
        /// The stratum.
        unit: StratumUnit,
    },
    /// Every shift that is a multiple of `spacing` days and stays in the
    /// calendar stratum of the event. A spacing of 7 is
    /// [`Referent::TimeStratified`]; 14 or 28 keep the weekday with fewer
    /// referents, and a spacing of at least the hazard window allows a hazard
    /// window longer than a week.
    Stratified {
        /// The stratum.
        unit: StratumUnit,
        /// The days between referents, at least the hazard window length.
        spacing: i64,
    },
}

/// The windows of a set of events, grouped by set, the hazard window first.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Windows {
    pub(crate) set: Vec<u32>,
    pub(crate) id: Vec<u32>,
    pub(crate) start: Vec<Day>,
    pub(crate) end: Vec<Day>,
    pub(crate) is_case: Vec<bool>,
    pub(crate) sets_without_referent: Vec<u32>,
    pub(crate) sets_case_outside_observation: Vec<u32>,
    pub(crate) n_referents_outside_observation: usize,
    pub(crate) n_referents_on_event_day: usize,
}

impl Windows {
    /// The set of each window: the position of its event in the input.
    #[must_use]
    pub fn set(&self) -> &[u32] {
        &self.set
    }

    /// The id of the person of each window.
    #[must_use]
    pub fn id(&self) -> &[u32] {
        &self.id
    }

    /// The first day of each window.
    #[must_use]
    pub fn start(&self) -> &[Day] {
        &self.start
    }

    /// The last day of each window.
    #[must_use]
    pub fn end(&self) -> &[Day] {
        &self.end
    }

    /// Whether the window is the hazard window of its set.
    #[must_use]
    pub fn is_case(&self) -> &[bool] {
        &self.is_case
    }

    /// The sets dropped because no referent window was left.
    #[must_use]
    pub fn sets_without_referent(&self) -> &[u32] {
        &self.sets_without_referent
    }

    /// The sets dropped because the hazard window is not within observation.
    #[must_use]
    pub fn sets_case_outside_observation(&self) -> &[u32] {
        &self.sets_case_outside_observation
    }

    /// The referent windows dropped because they are not within observation.
    #[must_use]
    pub const fn n_referents_outside_observation(&self) -> usize {
        self.n_referents_outside_observation
    }

    /// The referent windows dropped because they contain the event day.
    #[must_use]
    pub const fn n_referents_on_event_day(&self) -> usize {
        self.n_referents_on_event_day
    }
}

impl Windows {
    /// One row per window: `set`, the row of its event, `start` and `end`
    /// as dates, and `is_case`.
    ///
    /// # Panics
    ///
    /// Never: the columns have one length and distinct names.
    #[must_use]
    pub fn to_table(&self) -> Table<'static> {
        let days = |d: &[Day]| d.iter().map(|d| d.unix_days()).collect::<Vec<i64>>();
        Table::builder()
            .col("set", self.set.clone())
            .unix_days("start", days(&self.start))
            .unix_days("end", days(&self.end))
            .col("is_case", self.is_case.clone())
            .build()
            .expect("the columns have one length and distinct names")
    }

    /// The number of windows.
    #[must_use]
    pub fn len(&self) -> usize {
        self.set.len()
    }

    /// Whether there is no window.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.set.is_empty()
    }

    /// A value of each event repeated on every window of its set, for a
    /// covariate that belongs to the event, such as the group: `per_event`
    /// holds one value per event of the input, in its order.
    ///
    /// # Errors
    ///
    /// An input error when `per_event` has no value for the event of some
    /// window.
    pub fn gather<T: Copy>(&self, per_event: &[T]) -> Result<Vec<T>> {
        crate::expanded::gather(&self.set, per_event, "per_event")
    }
}

/// How an exposure interval series is turned into a number per window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum Measure {
    /// The days of the window covered by the series.
    Days,
    /// 1 when any day of the window is covered, 0 otherwise.
    Indicator,
}

/// Events per task of the construction.
const BLOCK: usize = 1024;

/// The first day of the month `months` months after January of year `y`.
fn first_of_month(y: i64, months: i64) -> i64 {
    day::from_civil(y + months.div_euclid(12), months.rem_euclid(12) + 1, 1)
}

/// The first and last day of the stratum that holds $t$.
fn stratum_of(t: i64, unit: StratumUnit) -> (i64, i64) {
    let (y, m, _) = day::to_civil(t);
    match unit {
        StratumUnit::Month => (first_of_month(y, m - 1), first_of_month(y, m) - 1),
        StratumUnit::Quarter => {
            let q = (m - 1) / 3;
            (first_of_month(y, 3 * q), first_of_month(y, 3 * q + 3) - 1)
        }
        StratumUnit::Year => (day::from_civil(y, 1, 1), day::from_civil(y + 1, 1, 1) - 1),
        StratumUnit::Fixed { origin, length } => {
            let origin = origin.unix_days();
            let first = origin + (t - origin).div_euclid(length) * length;
            (first, first + length - 1)
        }
    }
}

/// The shifts that are nonzero multiples of `spacing` and keep $t$ within
/// $[\text{first}, \text{last}]$, in increasing order.
fn stratum_shifts(t: i64, first: i64, last: i64, spacing: i64) -> Vec<i64> {
    let below = (t - first) / spacing;
    let above = (last - t) / spacing;
    (-below..=above)
        .filter(|&k| k != 0)
        .map(|k| spacing * k)
        .collect()
}

/// The shifts of the referent windows of an event on day $t$, in increasing
/// order.
#[expect(
    clippy::cast_possible_wrap,
    reason = "the number of referent windows is a small count"
)]
fn shifts(t: i64, referent: Referent) -> Vec<i64> {
    match referent {
        Referent::Unidirectional { n, step } => (1..=n as i64)
            .rev()
            .map(|k| k.saturating_mul(step).saturating_neg())
            .collect(),
        Referent::Bidirectional { n, step } => {
            let mut s: Vec<i64> = (1..=n as i64)
                .rev()
                .map(|k| k.saturating_mul(step).saturating_neg())
                .collect();
            s.extend((1..=n as i64).map(|k| k.saturating_mul(step)));
            s
        }
        Referent::TimeStratified { unit } => {
            let (first, last) = stratum_of(t, unit);
            stratum_shifts(t, first, last, 7)
        }
        Referent::Stratified { unit, spacing } => {
            let (first, last) = stratum_of(t, unit);
            stratum_shifts(t, first, last, spacing)
        }
    }
}

fn check_unit(unit: StratumUnit) -> Result<()> {
    match unit {
        StratumUnit::Fixed { length, .. } if length < 1 => Err(Error::options(format!(
            "a fixed stratum of {length} days is shorter than a day"
        ))),
        _ => Ok(()),
    }
}

fn check_events(
    event_day: &[Day],
    person: &[u32],
    hazard_days: i64,
    lag: i64,
    smallest: i64,
    observation: Option<Observation<'_>>,
) -> Result<()> {
    let n = event_day.len();
    check_lengths(&[("event_day", n), ("person", person.len())])?;
    if let Some(o) = observation {
        check_lengths(&[
            ("event_day", n),
            ("observation start", o.start.len()),
            ("observation end", o.end.len()),
        ])?;
        if let Some(i) = (0..n).find(|&i| o.end[i] < o.start[i]) {
            return Err(Error::value(format!(
                "event {i} has an observation period that ends before it starts"
            )));
        }
    }
    if u32::try_from(n).is_err() {
        return Err(InputError::TooLarge {
            what: "event_day",
            limit: u64::from(u32::MAX),
            found: n as u64,
        }
        .into());
    }
    if hazard_days < 1 || lag < 0 {
        return Err(Error::options(
            "hazard_days must be at least 1 and lag at least 0",
        ));
    }
    if smallest < hazard_days {
        return Err(Error::options(format!(
            "referent windows are {smallest} days apart, fewer than the {hazard_days} days of the hazard window, so they would overlap it"
        )));
    }
    Ok(())
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "the number of events is checked against u32 first"
)]
fn build_with(
    event_day: &[Day],
    person: &[u32],
    hazard_days: i64,
    lag: i64,
    observation: Option<Observation<'_>>,
    shifts_of: impl Fn(usize, i64) -> Vec<i64> + Sync,
) -> Result<Windows> {
    let n = event_day.len();
    let blocks: Vec<Result<Windows>> = (0..n.div_ceil(BLOCK))
        .into_par_iter()
        .map(|block| {
            let mut w = Windows::default();
            for i in block * BLOCK..((block + 1) * BLOCK).min(n) {
                let t = event_day[i].unix_days();
                // Day counts are far inside the i64 range, so only a lag, a
                // hazard window or a shift near the ends of that range can
                // overflow; such a window lies outside every observation
                // period and every Day.
                let hs = t.saturating_sub(lag).saturating_sub(hazard_days);
                let he = t.saturating_sub(lag).saturating_sub(1);
                let within = |a: i64, b: i64| {
                    observation
                        .is_none_or(|o| a >= o.start[i].unix_days() && b <= o.end[i].unix_days())
                };
                if !within(hs, he) {
                    w.sets_case_outside_observation.push(i as u32);
                    continue;
                }
                let mut referents = Vec::new();
                for s in shifts_of(i, t) {
                    let (a, b) = (hs.saturating_add(s), he.saturating_add(s));
                    if a <= t && t <= b {
                        w.n_referents_on_event_day += 1;
                    } else if !within(a, b) {
                        w.n_referents_outside_observation += 1;
                    } else {
                        referents.push((a, b));
                    }
                }
                if referents.is_empty() {
                    w.sets_without_referent.push(i as u32);
                    continue;
                }
                for (k, (a, b)) in std::iter::once((hs, he)).chain(referents).enumerate() {
                    let (Some(a), Some(b)) = (Day::from_unix_days(a), Day::from_unix_days(b))
                    else {
                        return Err(Error::out_of_range(format!(
                            "a window of event {i} reaches beyond the days a Day holds"
                        )));
                    };
                    w.set.push(i as u32);
                    w.id.push(person[i]);
                    w.start.push(a);
                    w.end.push(b);
                    w.is_case.push(k == 0);
                }
            }
            Ok(w)
        })
        .collect();
    let mut out = Windows::default();
    for w in blocks {
        let w = w?;
        out.set.extend(w.set);
        out.id.extend(w.id);
        out.start.extend(w.start);
        out.end.extend(w.end);
        out.is_case.extend(w.is_case);
        out.sets_without_referent.extend(w.sets_without_referent);
        out.sets_case_outside_observation
            .extend(w.sets_case_outside_observation);
        out.n_referents_outside_observation += w.n_referents_outside_observation;
        out.n_referents_on_event_day += w.n_referents_on_event_day;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn civil_dates_round_trip() {
        for days in [
            -800_000_i64,
            -1,
            0,
            59,
            60,
            11_016,
            18_321,
            18_322,
            2_932_896,
        ] {
            let (y, m, d) = day::to_civil(days);
            assert_eq!(day::from_civil(y, m, d), days);
        }
        assert_eq!(day::to_civil(18_321), (2020, 2, 29));
        assert_eq!(day::from_civil(1970, 1, 1), 0);
    }

    #[test]
    fn time_stratified_shifts_stay_in_the_month_and_keep_the_weekday() {
        // 2020-02-29 was a Saturday: the other Saturdays of February are the 1st, 8th, 15th, 22nd.
        let t = day::from_civil(2020, 2, 29);
        let s = shifts(
            t,
            Referent::TimeStratified {
                unit: StratumUnit::Month,
            },
        );
        assert_eq!(s, vec![-28, -21, -14, -7]);
        // 2019-01-31: Thursdays of January 2019 are the 3rd, 10th, 17th, 24th.
        let t = day::from_civil(2019, 1, 31);
        let s = shifts(
            t,
            Referent::TimeStratified {
                unit: StratumUnit::Month,
            },
        );
        assert_eq!(s, vec![-28, -21, -14, -7]);
    }
}
