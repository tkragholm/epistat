//! A curve over time, as one long table: survival, cumulative incidence,
//! state occupation, standardised risks.
//!
//! A [`Curve`] holds one or more series, one for each group and state (or
//! cause). Each series is a right-continuous step function over its
//! follow-up: rows at the times where it changes, the first at the start of
//! follow-up, and the end of follow-up, which can lie after the last change.
//! Each row has the estimate, its standard error, the interval at the
//! curve's level and the number at risk. [`Curve::at`] reads every series
//! at a [`Horizon`] and refuses a time outside a series' follow-up, where
//! the step function says nothing.
//!
//! ```
//! use epistat_core::{Curve, CurveRow, Horizon, Level, Measure, TimeUnit};
//!
//! let mut curve = Curve::builder(Measure::Survival, Level::P95);
//! curve.series("all", "alive", 0.0, 10.0)?;
//! curve.row(CurveRow::new(0.0, 1.0).with_n_at_risk(Some(20.0)))?;
//! curve.row(CurveRow::new(2.0, 0.95).with_se(Some(0.05)))?;
//! curve.row(CurveRow::new(6.0, 0.80).with_se(Some(0.09)))?;
//! let curve = curve.build()?;
//!
//! let points = curve.at(5.0)?;
//! assert_eq!(points[0].estimate.estimate, 0.95);
//! assert_eq!(points[0].estimate.se, Some(0.05));
//! assert!(curve.at(12.0).is_err());
//! assert!(curve.at(Horizon::in_unit(1.0, TimeUnit::Years)).is_err());
//! assert_eq!(curve.to_table().n_rows(), 3);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use core::fmt;

use crate::check::InputError;
use crate::col::Col;
use crate::error::{Classify, Concept};
use crate::estimate::{Estimate, Interval};
use crate::level::Level;
use crate::table::Table;
use crate::time::{Horizon, TimeUnit};

/// What a curve estimates.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Measure {
    /// The probability of being event-free, as `survfit`'s `surv`.
    Survival,
    /// The probability of each cause by each time, as the Aalen-Johansen
    /// estimator's.
    CumulativeIncidence,
    /// The probability of being in each state, as a multistate model's.
    StateOccupation,
    /// The risk under a strategy or in a standardised population.
    Risk,
    /// The cumulative hazard, as the Nelson-Aalen estimator's.
    CumulativeHazard,
}

impl Measure {
    /// The measure in words, such as `"cumulative incidence"`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Survival => "survival",
            Self::CumulativeIncidence => "cumulative incidence",
            Self::StateOccupation => "state occupation",
            Self::Risk => "risk",
            Self::CumulativeHazard => "cumulative hazard",
        }
    }
}

impl fmt::Display for Measure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One row of a series: a time where the curve changes and what it is from
/// then on.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CurveRow {
    /// The time, in the data's unit.
    pub time: f64,
    /// The estimate from this time on.
    pub estimate: f64,
    /// Its standard error, where defined.
    pub se: Option<f64>,
    /// The lower end of its interval at the curve's level.
    pub lower: Option<f64>,
    /// The upper end of its interval.
    pub upper: Option<f64>,
    /// The number at risk just before the time, weighted where the data
    /// are.
    pub n_at_risk: Option<f64>,
}

impl CurveRow {
    /// The estimate `estimate` from `time` on, with nothing else known.
    #[must_use]
    pub const fn new(time: f64, estimate: f64) -> Self {
        Self {
            time,
            estimate,
            se: None,
            lower: None,
            upper: None,
            n_at_risk: None,
        }
    }

    /// The same row with a standard error.
    #[must_use]
    pub const fn with_se(mut self, se: Option<f64>) -> Self {
        self.se = se;
        self
    }

    /// The same row with an interval.
    #[must_use]
    pub const fn with_interval(mut self, lower: Option<f64>, upper: Option<f64>) -> Self {
        self.lower = lower;
        self.upper = upper;
        self
    }

    /// The same row with the number at risk.
    #[must_use]
    pub const fn with_n_at_risk(mut self, n_at_risk: Option<f64>) -> Self {
        self.n_at_risk = n_at_risk;
        self
    }
}

/// One series read at a horizon.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct Point<'a> {
    /// The series' group.
    pub group: &'a str,
    /// The series' state or cause.
    pub state: &'a str,
    /// The time read, in the data's unit.
    pub time: f64,
    /// The estimate in force at that time, with its standard error and
    /// interval.
    pub estimate: Estimate,
    /// The number at risk in the row in force.
    pub n_at_risk: Option<f64>,
}

impl<'a> Point<'a> {
    /// The point of the series of `group` and `state` read at `time`, with
    /// its estimate and no number at risk, for a result that reads its own
    /// series.
    #[must_use]
    pub const fn new(group: &'a str, state: &'a str, time: f64, estimate: Estimate) -> Self {
        Self {
            group,
            state,
            time,
            estimate,
            n_at_risk: None,
        }
    }

    /// The same point with the number at risk.
    #[must_use]
    pub const fn with_n_at_risk(mut self, n_at_risk: Option<f64>) -> Self {
        self.n_at_risk = n_at_risk;
        self
    }
}

/// The error of building or reading a curve.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub enum CurveError {
    /// A series or row that cannot be part of a curve.
    Input(InputError),
    /// `input.domain`: a horizon outside the follow-up of a series.
    OutsideFollowUp {
        /// The series' group.
        group: String,
        /// The series' state or cause.
        state: String,
        /// The time asked for, in the data's unit.
        time: f64,
        /// The start of the series' follow-up.
        start: f64,
        /// The end of the series' follow-up.
        end: f64,
    },
    /// `unsupported.combination`: a horizon in a named unit, for a curve
    /// whose time has no unit.
    NoUnit {
        /// The horizon asked for.
        horizon: Horizon,
    },
}

impl fmt::Display for CurveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Input(error) => error.fmt(f),
            Self::OutsideFollowUp {
                group,
                state,
                time,
                start,
                end,
            } => write!(
                f,
                "time {time} lies outside the follow-up of {group}, {state}, which runs from {start} to {end}"
            ),
            Self::NoUnit { horizon } => write!(
                f,
                "the horizon {horizon} has a unit and the curve's time has none; give the horizon in the data's unit"
            ),
        }
    }
}

impl std::error::Error for CurveError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Input(error) => Some(error),
            _ => None,
        }
    }
}

impl Classify for CurveError {
    fn code(&self) -> Concept {
        match self {
            Self::Input(error) => error.code(),
            Self::OutsideFollowUp { .. } => Concept::Domain,
            Self::NoUnit { .. } => Concept::UnsupportedCombination,
        }
    }

    fn origin(&self) -> &'static str {
        "epistat-core"
    }
}

impl From<InputError> for CurveError {
    fn from(error: InputError) -> Self {
        Self::Input(error)
    }
}

/// One series: its group and state as codes, its rows and its follow-up.
#[derive(Clone, Debug, PartialEq)]
struct Series {
    group: u32,
    state: u32,
    first: usize,
    end_row: usize,
    start: f64,
    end: f64,
}

/// A curve over time, one series per group and state, as one long table.
///
/// Built with [`Curve::builder`]. The rows of a series are in time order,
/// and the series in the order they were added.
#[derive(Clone, Debug, PartialEq)]
pub struct Curve {
    measure: Measure,
    level: Level,
    unit: Option<TimeUnit>,
    groups: Vec<String>,
    states: Vec<String>,
    series: Vec<Series>,
    time: Vec<f64>,
    estimate: Vec<f64>,
    se: Vec<Option<f64>>,
    lower: Vec<Option<f64>>,
    upper: Vec<Option<f64>>,
    n_at_risk: Vec<Option<f64>>,
}

impl Curve {
    /// A builder for a curve of `measure`, with intervals at `level`.
    #[must_use]
    pub fn builder(measure: Measure, level: Level) -> CurveBuilder {
        CurveBuilder {
            curve: Self {
                measure,
                level,
                unit: None,
                groups: Vec::new(),
                states: Vec::new(),
                series: Vec::new(),
                time: Vec::new(),
                estimate: Vec::new(),
                se: Vec::new(),
                lower: Vec::new(),
                upper: Vec::new(),
                n_at_risk: Vec::new(),
            },
        }
    }

    /// What the curve estimates.
    #[must_use]
    pub const fn measure(&self) -> Measure {
        self.measure
    }

    /// The level of the intervals.
    #[must_use]
    pub const fn level(&self) -> Level {
        self.level
    }

    /// The unit of the curve's time, where the data named one.
    #[must_use]
    pub const fn unit(&self) -> Option<TimeUnit> {
        self.unit
    }

    /// The number of rows over all series.
    #[must_use]
    pub fn len(&self) -> usize {
        self.time.len()
    }

    /// Whether the curve has no rows; a built curve always has some.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.time.is_empty()
    }

    /// The number of series.
    #[must_use]
    pub fn n_series(&self) -> usize {
        self.series.len()
    }

    /// The groups, in the order their first series was added.
    #[must_use]
    pub fn groups(&self) -> &[String] {
        &self.groups
    }

    /// The states or causes, in the order their first series was added.
    #[must_use]
    pub fn states(&self) -> &[String] {
        &self.states
    }

    /// The time of each row, series after series.
    #[must_use]
    pub fn time(&self) -> &[f64] {
        &self.time
    }

    /// The estimate of each row.
    #[must_use]
    pub fn estimate(&self) -> &[f64] {
        &self.estimate
    }

    /// The standard error of each row.
    #[must_use]
    pub fn se(&self) -> &[Option<f64>] {
        &self.se
    }

    /// The lower end of each row's interval.
    #[must_use]
    pub fn lower(&self) -> &[Option<f64>] {
        &self.lower
    }

    /// The upper end of each row's interval.
    #[must_use]
    pub fn upper(&self) -> &[Option<f64>] {
        &self.upper
    }

    /// The number at risk of each row.
    #[must_use]
    pub fn n_at_risk(&self) -> &[Option<f64>] {
        &self.n_at_risk
    }

    /// The group and state of each row, as labels, for the long table.
    pub fn keys(&self) -> impl Iterator<Item = (&str, &str)> + '_ {
        self.series.iter().flat_map(move |series| {
            let group = self.groups[series.group as usize].as_str();
            let state = self.states[series.state as usize].as_str();
            (series.first..series.end_row).map(move |_| (group, state))
        })
    }

    /// The start and end of follow-up of each series, with its group and
    /// state, in the order the series were added.
    pub fn follow_up(&self) -> impl Iterator<Item = (&str, &str, f64, f64)> + '_ {
        self.series.iter().map(move |series| {
            (
                self.groups[series.group as usize].as_str(),
                self.states[series.state as usize].as_str(),
                series.start,
                series.end,
            )
        })
    }

    /// The curve as one long, owned table, the form the bindings export:
    /// `group`, `state`, `time`, `estimate`, `se`, `lower`, `upper` and
    /// `n_at_risk`, one row per row of the curve, with nulls where a number
    /// is undefined.
    ///
    /// # Panics
    ///
    /// Never: the columns have one length and distinct names.
    #[must_use]
    pub fn to_table(&self) -> Table<'static> {
        let (group, state): (Vec<String>, Vec<String>) = self
            .keys()
            .map(|(group, state)| (group.to_owned(), state.to_owned()))
            .unzip();
        Table::builder()
            .col("group", group)
            .col("state", state)
            .col("time", Col::from_vec(self.time.clone()))
            .col("estimate", Col::from_vec(self.estimate.clone()))
            .col("se", Col::from_options(&self.se))
            .col("lower", Col::from_options(&self.lower))
            .col("upper", Col::from_options(&self.upper))
            .col("n_at_risk", Col::from_options(&self.n_at_risk))
            .build()
            .expect("the columns of a curve have one length and distinct names")
    }

    /// Every series read at `horizon`: the row in force at that time, the
    /// last at or before it.
    ///
    /// # Errors
    ///
    /// [`CurveError::OutsideFollowUp`] when the time lies before the start
    /// or after the end of a series' follow-up, and
    /// [`CurveError::NoUnit`] for a horizon in a named unit when the curve's
    /// time has none, and [`CurveError::Input`] for a time that is not
    /// finite.
    pub fn at(&self, horizon: impl Into<Horizon>) -> Result<Vec<Point<'_>>, CurveError> {
        let horizon = horizon.into();
        let time = horizon
            .time_in(self.unit)
            .map_err(CurveError::Input)?
            .ok_or(CurveError::NoUnit { horizon })?;
        self.series
            .iter()
            .map(|series| self.read(series, time))
            .collect()
    }

    fn read(&self, series: &Series, time: f64) -> Result<Point<'_>, CurveError> {
        let group = self.groups[series.group as usize].as_str();
        let state = self.states[series.state as usize].as_str();
        if !(series.start <= time && time <= series.end) {
            return Err(CurveError::OutsideFollowUp {
                group: group.to_owned(),
                state: state.to_owned(),
                time,
                start: series.start,
                end: series.end,
            });
        }
        let times = &self.time[series.first..series.end_row];
        // The first row is at the start of follow-up, so at least one row
        // lies at or before `time`.
        let row = series.first + times.partition_point(|&t| t <= time) - 1;
        let interval = match (self.lower[row], self.upper[row]) {
            (None, None) => None,
            (lower, upper) => Some(Interval::new(lower, upper, self.level)),
        };
        Ok(Point {
            group,
            state,
            time,
            estimate: Estimate::point(self.estimate[row])
                .with_se(self.se[row])
                .with_interval(interval),
            n_at_risk: self.n_at_risk[row],
        })
    }
}

/// A result that is, or holds, a curve gives it through `AsRef<Curve>`, so a
/// caller and a binding read every curve the same way.
impl AsRef<Self> for Curve {
    fn as_ref(&self) -> &Self {
        self
    }
}

impl fmt::Display for Curve {
    /// A line for the curve, then one per series with its follow-up and
    /// last estimate.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} with {} intervals", self.measure, self.level)?;
        if let Some(unit) = self.unit {
            write!(f, ", time in {unit}")?;
        }
        for series in &self.series {
            let last = series.end_row - 1;
            write!(
                f,
                "\n{}, {}: {}, follow-up {} to {}, {} at {}",
                self.groups[series.group as usize],
                self.states[series.state as usize],
                rows(series.end_row - series.first),
                series.start,
                series.end,
                self.estimate[last],
                self.time[last],
            )?;
        }
        Ok(())
    }
}

/// `1 row`, `3 rows`.
fn rows(n: usize) -> String {
    if n == 1 {
        "1 row".to_owned()
    } else {
        format!("{n} rows")
    }
}

/// Builds a [`Curve`] series by series and row by row, checking each.
#[derive(Clone, Debug)]
pub struct CurveBuilder {
    curve: Curve,
}

impl CurveBuilder {
    /// The unit of the curve's time, so that a horizon in a named unit can
    /// be converted.
    pub fn unit(&mut self, unit: TimeUnit) -> &mut Self {
        self.curve.unit = Some(unit);
        self
    }

    /// Starts the series of `group` and `state`, with follow-up from `start`
    /// to `end`. Its first row must be at `start`.
    ///
    /// # Errors
    ///
    /// [`InputError::NotFinite`] for a start or end that is not finite,
    /// [`InputError::Unsorted`] for an end before the start,
    /// [`InputError::Duplicate`] for a group and state that already have a
    /// series, and [`InputError::Empty`] when the series before has no row.
    pub fn series(
        &mut self,
        group: &str,
        state: &str,
        start: f64,
        end: f64,
    ) -> Result<&mut Self, CurveError> {
        self.close()?;
        let index = self.curve.series.len();
        if !start.is_finite() || !end.is_finite() {
            return Err(InputError::NotFinite {
                what: "curve follow-up",
                row: index,
                column: None,
            }
            .into());
        }
        if end < start {
            return Err(InputError::Unsorted {
                what: "curve follow-up",
                row: index,
            }
            .into());
        }
        let group = code(&mut self.curve.groups, group)?;
        let state = code(&mut self.curve.states, state)?;
        if self
            .curve
            .series
            .iter()
            .any(|series| series.group == group && series.state == state)
        {
            return Err(InputError::Duplicate {
                what: "curve series",
                row: index,
            }
            .into());
        }
        let first = self.curve.time.len();
        self.curve.series.push(Series {
            group,
            state,
            first,
            end_row: first,
            start,
            end,
        });
        Ok(self)
    }

    /// Adds a row to the current series.
    ///
    /// # Errors
    ///
    /// [`InputError::Empty`] before any series, [`InputError::NotFinite`]
    /// for a time, estimate or other number that is not finite,
    /// [`InputError::Domain`] for a first row away from the start of
    /// follow-up or a row after its end, and [`InputError::Unsorted`] for a
    /// time not after the row before.
    pub fn row(&mut self, row: CurveRow) -> Result<&mut Self, CurveError> {
        let at = self.curve.time.len();
        let Some(series) = self.curve.series.last_mut() else {
            return Err(InputError::Empty {
                what: "curve series",
            }
            .into());
        };
        let numbers = [
            Some(row.time),
            Some(row.estimate),
            row.se,
            row.lower,
            row.upper,
            row.n_at_risk,
        ];
        if let Some(column) = numbers
            .iter()
            .position(|value| value.is_some_and(|v| !v.is_finite()))
        {
            return Err(InputError::NotFinite {
                what: "curve row",
                row: at,
                column: Some(column),
            }
            .into());
        }
        if series.end_row == series.first {
            #[expect(
                clippy::float_cmp,
                reason = "a series opens at its start time exactly, as given"
            )]
            let opens_late = row.time != series.start;
            if opens_late {
                return Err(InputError::Domain {
                    what: "first time of a curve series",
                    value: row.time,
                    domain: "the start of follow-up",
                    row: Some(at),
                }
                .into());
            }
        } else if row.time <= self.curve.time[at - 1] {
            return Err(InputError::Unsorted {
                what: "curve time",
                row: at,
            }
            .into());
        }
        if row.time > series.end {
            return Err(InputError::Domain {
                what: "curve time",
                value: row.time,
                domain: "the follow-up of its series",
                row: Some(at),
            }
            .into());
        }
        series.end_row += 1;
        self.curve.time.push(row.time);
        self.curve.estimate.push(row.estimate);
        self.curve.se.push(row.se);
        self.curve.lower.push(row.lower);
        self.curve.upper.push(row.upper);
        self.curve.n_at_risk.push(row.n_at_risk);
        Ok(self)
    }

    /// The curve.
    ///
    /// # Errors
    ///
    /// [`InputError::Empty`] for a curve without series or a series without
    /// rows.
    pub fn build(mut self) -> Result<Curve, CurveError> {
        if self.curve.series.is_empty() {
            return Err(InputError::Empty {
                what: "curve series",
            }
            .into());
        }
        self.close()?;
        Ok(self.curve)
    }

    /// Refuses a last series without rows.
    fn close(&mut self) -> Result<(), CurveError> {
        match self.curve.series.last() {
            Some(series) if series.end_row == series.first => Err(InputError::Empty {
                what: "curve series rows",
            }
            .into()),
            _ => Ok(()),
        }
    }
}

/// The code of `label` among `labels`, added at the end if new.
fn code(labels: &mut Vec<String>, label: &str) -> Result<u32, CurveError> {
    if let Some(index) = labels.iter().position(|l| l == label) {
        return Ok(u32::try_from(index).unwrap_or(u32::MAX));
    }
    let code = crate::check::fits_u32("curve labels", labels.len())?;
    labels.push(label.to_owned());
    Ok(code)
}
