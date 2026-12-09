//! The engine forms of [`tmerge`](super): the options and the spans and
//! observations on codes that [`TmergeRows::new`] and its operations take,
//! public in [`crate::engine`].

#[allow(unused_imports)]
use super::*;

/// Settings of a [`TmergeRows`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TmergeOptions {
    /// Move the time of a `tdc` or `cumtdc` observation later than the first
    /// start of its subject by this much. Finite, not negative.
    pub delay: f64,
    /// Drop observations with a missing value, so that a covariate carries the
    /// last value that is not missing forward.
    pub na_rm: bool,
    /// The value of a `tdc` or `cumtdc` before its first observation when the
    /// operation has no `init`. `None` is missing.
    pub tdcstart: Option<f64>,
}

impl Default for TmergeOptions {
    /// `tmerge`'s defaults: no delay, `na_rm` and a missing `tdcstart`.
    fn default() -> Self {
        Self {
            delay: 0.0,
            na_rm: true,
            tdcstart: None,
        }
    }
}

/// The follow-up spans of the first call: one row per interval.
#[derive(Debug, Clone, Copy)]
pub struct Spans<'a> {
    /// The subject of each interval.
    pub id: &'a [u32],
    /// The start of each interval, or `None` for 0.
    pub tstart: Option<&'a [f64]>,
    /// The stop of each interval.
    pub tstop: &'a [f64],
}

/// The observations of one operation: rows with an id, a time and optionally
/// a value.
#[derive(Debug, Clone)]
pub struct Observations<'a> {
    /// The subject of each observation.
    pub id: &'a [u32],
    /// The time of each observation, `None` when missing.
    pub time: epistat_core::Col<'a, f64>,
    /// The value of each observation, `None` for an operation without
    /// values.
    pub value: Option<epistat_core::Col<'a, f64>>,
}
