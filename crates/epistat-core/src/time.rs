//! Units of follow-up time, the time a curve is read at, and rate
//! multipliers.
//!
//! Follow-up time is a plain column of numbers. Where a method combines it
//! with an outside scale, as a rate per 1,000 person-years or a horizon
//! given in years for data in days, the unit is named once with a
//! [`TimeUnit`]. A year is 365.25 days and a month a twelfth of that, the
//! convention of R's `survival` rate tables.
//!
//! ```
//! use epistat_core::{Horizon, InputError, Per, TimeUnit};
//!
//! let five_years = Horizon::in_unit(5.0, TimeUnit::Years);
//! assert_eq!(five_years.time_in(Some(TimeUnit::Days))?, Some(1826.25));
//! assert_eq!(five_years.time_in(None)?, None);
//! assert_eq!(Horizon::from(30.0).time_in(Some(TimeUnit::Days))?, Some(30.0));
//! assert!(Horizon::from(f64::NAN).time_in(None).is_err());
//!
//! let per = Per::thousand_person_years();
//! assert_eq!(per.to_string(), "per 1000 person-years");
//! // Events per person-day times this give events per 1,000 person-years.
//! assert_eq!(per.multiplier(TimeUnit::Days)?, 365_250.0);
//! assert!(Per::new(0.0, TimeUnit::Years).check().is_err());
//! # Ok::<(), InputError>(())
//! ```

use core::fmt;

use crate::check::InputError;

/// The unit of follow-up time.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum TimeUnit {
    /// Days.
    Days,
    /// Weeks of 7 days.
    Weeks,
    /// Months of 365.25 / 12 days.
    Months,
    /// Years of 365.25 days.
    Years,
}

impl TimeUnit {
    /// The length of the unit in days.
    #[must_use]
    pub const fn days(self) -> f64 {
        match self {
            Self::Days => 1.0,
            Self::Weeks => 7.0,
            Self::Months => 365.25 / 12.0,
            Self::Years => 365.25,
        }
    }

    /// `time`, given in the unit `from`, in this unit; `time` itself when
    /// the units are the same.
    #[must_use]
    pub fn convert(self, time: f64, from: Self) -> f64 {
        if self == from {
            time
        } else {
            time * from.days() / self.days()
        }
    }

    /// `"days"`, `"weeks"`, `"months"` or `"years"`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Days => "days",
            Self::Weeks => "weeks",
            Self::Months => "months",
            Self::Years => "years",
        }
    }

    /// The singular, as in `person-year`.
    const fn singular(self) -> &'static str {
        match self {
            Self::Days => "day",
            Self::Weeks => "week",
            Self::Months => "month",
            Self::Years => "year",
        }
    }
}

impl fmt::Display for TimeUnit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A time at which a curve or a risk is read: in the data's own unit, or in
/// a named unit that the method converts from.
///
/// A plain number converts into one, so a method takes `5.0` where it takes
/// `impl Into<Horizon>`. The time is checked to be finite where it is used,
/// by [`check`](Self::check) or [`time_in`](Self::time_in), and the
/// method that uses it returns the error.
///
/// Serialised as a bare number for a time in the data's unit, and as
/// `{"time": 5, "unit": "years"}` for a time in a named unit.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(try_from = "HorizonForm", into = "HorizonForm")
)]
pub struct Horizon {
    time: f64,
    unit: Option<TimeUnit>,
}

#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(untagged)]
enum HorizonForm {
    Time(f64),
    InUnit(HorizonInUnit),
}

#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct HorizonInUnit {
    time: f64,
    unit: TimeUnit,
}

#[cfg(feature = "serde")]
impl TryFrom<HorizonForm> for Horizon {
    type Error = InputError;

    fn try_from(form: HorizonForm) -> Result<Self, InputError> {
        match form {
            HorizonForm::Time(time) => Self::new(time).check(),
            HorizonForm::InUnit(HorizonInUnit { time, unit }) => Self::in_unit(time, unit).check(),
        }
    }
}

#[cfg(feature = "serde")]
impl From<Horizon> for HorizonForm {
    fn from(horizon: Horizon) -> Self {
        match horizon.unit {
            None => Self::Time(horizon.time),
            Some(unit) => Self::InUnit(HorizonInUnit {
                time: horizon.time,
                unit,
            }),
        }
    }
}

impl Horizon {
    /// `time` in the unit of the data's time.
    #[must_use]
    pub const fn new(time: f64) -> Self {
        Self { time, unit: None }
    }

    /// `time` in `unit`, for data whose time has a unit.
    #[must_use]
    pub const fn in_unit(time: f64, unit: TimeUnit) -> Self {
        Self {
            time,
            unit: Some(unit),
        }
    }

    /// The horizon, when its time is finite.
    ///
    /// # Errors
    ///
    /// [`InputError::NotFinite`] for NaN or an infinity.
    pub fn check(self) -> Result<Self, InputError> {
        if self.time.is_finite() {
            Ok(self)
        } else {
            Err(InputError::NotFinite {
                what: "horizon",
                row: 0,
                column: None,
            })
        }
    }

    /// The time as given, unchecked.
    #[must_use]
    pub const fn time(self) -> f64 {
        self.time
    }

    /// The unit it was given in, `None` for the data's unit.
    #[must_use]
    pub const fn unit(self) -> Option<TimeUnit> {
        self.unit
    }

    /// The time in the unit `data` of the data's time: as given where the
    /// horizon has no unit of its own, converted where both have one, and
    /// `None` where the horizon has a unit and the data has none, so it
    /// cannot be converted.
    ///
    /// # Errors
    ///
    /// [`InputError::NotFinite`] for a time that is NaN or an infinity.
    pub fn time_in(self, data: Option<TimeUnit>) -> Result<Option<f64>, InputError> {
        let horizon = self.check()?;
        Ok(match (horizon.unit, data) {
            (None, _) => Some(horizon.time),
            (Some(unit), Some(data)) => Some(data.convert(horizon.time, unit)),
            (Some(_), None) => None,
        })
    }
}

impl From<f64> for Horizon {
    /// The time in the data's unit, checked where it is used.
    fn from(time: f64) -> Self {
        Self::new(time)
    }
}

impl fmt::Display for Horizon {
    /// `5`, or `5 years`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.time, f)?;
        if let Some(unit) = self.unit {
            write!(f, " {unit}")?;
        }
        Ok(())
    }
}

/// The person-time a rate is expressed per, as `per 1000 person-years`.
///
/// Built plainly, as `Per::new(1000.0, TimeUnit::Years)`; the count is
/// checked to be finite and above 0 where it is used, by
/// [`check`](Self::check) or [`multiplier`](Self::multiplier).
///
/// Serialised as `{"count": 1000, "unit": "years"}`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "PerForm", into = "PerForm"))]
pub struct Per {
    count: f64,
    unit: TimeUnit,
}

#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct PerForm {
    count: f64,
    unit: TimeUnit,
}

#[cfg(feature = "serde")]
impl TryFrom<PerForm> for Per {
    type Error = InputError;

    fn try_from(form: PerForm) -> Result<Self, InputError> {
        Self::new(form.count, form.unit).check()
    }
}

#[cfg(feature = "serde")]
impl From<Per> for PerForm {
    fn from(per: Per) -> Self {
        Self {
            count: per.count,
            unit: per.unit,
        }
    }
}

impl Per {
    /// Per `count` units of person-time in `unit`, checked where it is
    /// used.
    #[must_use]
    pub const fn new(count: f64, unit: TimeUnit) -> Self {
        Self { count, unit }
    }

    /// The same, when the count is finite and above 0.
    ///
    /// # Errors
    ///
    /// [`InputError::Domain`] for a count that is not finite and above 0.
    pub fn check(self) -> Result<Self, InputError> {
        if self.count.is_finite() && self.count > 0.0 {
            Ok(self)
        } else {
            Err(InputError::Domain {
                what: "person-time per rate",
                value: self.count,
                domain: "(0, inf)",
                row: None,
            })
        }
    }

    /// Per person-year.
    #[must_use]
    pub const fn person_year() -> Self {
        Self {
            count: 1.0,
            unit: TimeUnit::Years,
        }
    }

    /// Per 1,000 person-years.
    #[must_use]
    pub const fn thousand_person_years() -> Self {
        Self {
            count: 1_000.0,
            unit: TimeUnit::Years,
        }
    }

    /// Per 100,000 person-years.
    #[must_use]
    pub const fn hundred_thousand_person_years() -> Self {
        Self {
            count: 100_000.0,
            unit: TimeUnit::Years,
        }
    }

    /// Per person-day.
    #[must_use]
    pub const fn person_day() -> Self {
        Self {
            count: 1.0,
            unit: TimeUnit::Days,
        }
    }

    /// The units of person-time, such as 1000.
    #[must_use]
    pub const fn count(self) -> f64 {
        self.count
    }

    /// The unit of person-time.
    #[must_use]
    pub const fn unit(self) -> TimeUnit {
        self.unit
    }

    /// The factor that turns a rate per one unit `data` of person-time into
    /// a rate per this much person-time.
    ///
    /// # Errors
    ///
    /// As [`check`](Self::check).
    pub fn multiplier(self, data: TimeUnit) -> Result<f64, InputError> {
        let per = self.check()?;
        Ok(if per.unit == data {
            per.count
        } else {
            per.count * per.unit.days() / data.days()
        })
    }
}

impl fmt::Display for Per {
    /// `per 1000 person-years`, `per person-day`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        #[expect(
            clippy::float_cmp,
            reason = "only a count of exactly one prints without its number"
        )]
        let one = self.count == 1.0;
        if one {
            write!(f, "per person-{}", self.unit.singular())
        } else {
            write!(f, "per {} person-{}", self.count, self.unit)
        }
    }
}
