//! [`Surv`], the outcome of a survival specification: the columns of R's
//! `Surv()` by name.

use std::marker::PhantomData;

use epistat_core::TimeUnit;

use super::{Followup, IntervalCensored, OutcomeKind};

/// The outcome of a survival model by column name, R's `Surv()`.
///
/// `K` is the kind of outcome, as on [`SurvData`](crate::engine::SurvData):
/// [`Followup`] for right-censored and counting-process data, made by
/// [`Surv::right`], and [`IntervalCensored`] for left- and interval-censored
/// times, made by [`Surv::interval`]. A specification takes the kinds its
/// method handles, so a Cox model given interval-censored times does not
/// compile.
///
/// | R | epistat |
/// |---|---|
/// | `Surv(time, status)` | `Surv::right("time", "status")` |
/// | `Surv(start, stop, status)` | `Surv::right("stop", "status").entry("start")` |
/// | `Surv(time, factor(status))` | the same, with causes or states 1 to k in `status` |
/// | `Surv(lower, upper, type = "interval2")` | `Surv::interval("lower", "upper")` |
///
/// The event column holds 0 for censoring and 1 to k for the event, cause
/// or state entered, or `true` for an event in a bool column. The number of
/// codes is the largest code present unless [`causes`](Self::causes) states
/// it. A method of one event reads a status with several codes only with
/// its `cause` set, the other codes censored, as R's `status == 1`.
///
/// The time unit is optional. A method that combines the time with an
/// outside scale, such as the expected count from a rate table, requires
/// it.
///
/// ```
/// use epistat_core::TimeUnit;
/// use epistat_survival::Surv;
///
/// let surv = Surv::right("years", "dead").unit(TimeUnit::Years);
/// assert_eq!(surv.get_time(), Some("years"));
/// assert_eq!(surv.get_unit(), Some(TimeUnit::Years));
/// ```
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields, bound = ""))]
pub struct Surv<K: OutcomeKind = Followup> {
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    time: Option<String>,
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    entry: Option<String>,
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    event: Option<String>,
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    lower: Option<String>,
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    upper: Option<String>,
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    causes: Option<u32>,
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    unit: Option<TimeUnit>,
    #[cfg_attr(feature = "serde", serde(skip))]
    kind: PhantomData<fn() -> K>,
}

impl<K: OutcomeKind> Surv<K> {
    const fn empty() -> Self {
        Self {
            time: None,
            entry: None,
            event: None,
            lower: None,
            upper: None,
            causes: None,
            unit: None,
            kind: PhantomData,
        }
    }

    /// The outcome of a specification fitted only through its `fit_data`,
    /// on data bound already: no column is named. The table door `fit`
    /// refuses it, naming the first column it lacks.
    #[must_use]
    pub const fn engine() -> Self {
        Self::empty()
    }

    /// The unit of the times, for a method that combines them with an
    /// outside scale such as a rate table.
    #[must_use]
    pub const fn unit(mut self, unit: TimeUnit) -> Self {
        self.unit = Some(unit);
        self
    }

    /// The value of [`unit`](Self::unit), `None` when unset.
    #[must_use]
    pub const fn get_unit(&self) -> Option<TimeUnit> {
        self.unit
    }
}

impl Surv<Followup> {
    /// Right-censored follow-up, `Surv(time, event)`: the column of the
    /// exit time and the column of the event status. With
    /// [`entry`](Self::entry), counting-process data,
    /// `Surv(entry, time, event)`.
    #[must_use]
    pub fn right(time: impl Into<String>, event: impl Into<String>) -> Self {
        Self::empty().time(time).event(event)
    }

    /// The column of the exit time, where the event status applies. Follows
    /// R's `time` or `time2`. Required: a parameter of [`right`](Self::right).
    #[must_use]
    pub fn time(mut self, column: impl Into<String>) -> Self {
        self.time = Some(column.into());
        self
    }

    /// The column of the entry time, for delayed entry or several rows per
    /// person. Unset, every row is at risk from 0. Follows R's `time` of
    /// `Surv(time, time2, event)`.
    #[must_use]
    pub fn entry(mut self, column: impl Into<String>) -> Self {
        self.entry = Some(column.into());
        self
    }

    /// The column of the event status: 0 for censored, 1 to k for the
    /// event, cause or state entered, or a bool. Follows R's `event`.
    /// Required: a parameter of [`right`](Self::right).
    #[must_use]
    pub fn event(mut self, column: impl Into<String>) -> Self {
        self.event = Some(column.into());
        self
    }

    /// The number of event codes, for data in which the largest cause or
    /// state does not occur. Unset, it is the largest code present, and at
    /// least 1.
    #[must_use]
    pub const fn causes(mut self, causes: u32) -> Self {
        self.causes = Some(causes);
        self
    }

    /// The value of [`time`](Self::time), `None` when unset.
    #[must_use]
    pub fn get_time(&self) -> Option<&str> {
        self.time.as_deref()
    }

    /// The value of [`entry`](Self::entry), `None` when unset.
    #[must_use]
    pub fn get_entry(&self) -> Option<&str> {
        self.entry.as_deref()
    }

    /// The value of [`event`](Self::event), `None` when unset.
    #[must_use]
    pub fn get_event(&self) -> Option<&str> {
        self.event.as_deref()
    }

    /// The value of [`causes`](Self::causes), `None` when unset.
    #[must_use]
    pub const fn get_causes(&self) -> Option<u32> {
        self.causes
    }

    /// The columns the outcome reads.
    pub(crate) fn columns(&self) -> Vec<&str> {
        [&self.entry, &self.time, &self.event]
            .into_iter()
            .filter_map(|c| c.as_deref())
            .collect()
    }

    /// Refuses the columns of interval-censored data, which only a
    /// deserialised specification can hold.
    pub(crate) fn check_kind(&self) -> Result<(), crate::Error> {
        if self.lower.is_some() || self.upper.is_some() {
            return Err(crate::Error::unsupported(
                "surv",
                "lower and upper belong to interval-censored data; follow-up data take time, \
                 entry and event",
            ));
        }
        Ok(())
    }
}

impl Surv<IntervalCensored> {
    /// Interval-censored times, `Surv(lower, upper, type = "interval2")`:
    /// the columns of the lower and the upper end of each interval. The
    /// event lies between the two times, exactly at a time where they are
    /// equal. The ends are read as
    /// [`SurvData::interval_builder`](crate::engine::SurvData::interval_builder)
    /// reads them.
    #[must_use]
    pub fn interval(lower: impl Into<String>, upper: impl Into<String>) -> Self {
        Self::empty().lower(lower).upper(upper)
    }

    /// The column of the lower end of each interval. Required: a parameter
    /// of [`interval`](Self::interval).
    #[must_use]
    pub fn lower(mut self, column: impl Into<String>) -> Self {
        self.lower = Some(column.into());
        self
    }

    /// The column of the upper end of each interval. Required: a parameter
    /// of [`interval`](Self::interval).
    #[must_use]
    pub fn upper(mut self, column: impl Into<String>) -> Self {
        self.upper = Some(column.into());
        self
    }

    /// The value of [`lower`](Self::lower), `None` when unset.
    #[must_use]
    pub fn get_lower(&self) -> Option<&str> {
        self.lower.as_deref()
    }

    /// The value of [`upper`](Self::upper), `None` when unset.
    #[must_use]
    pub fn get_upper(&self) -> Option<&str> {
        self.upper.as_deref()
    }
}
