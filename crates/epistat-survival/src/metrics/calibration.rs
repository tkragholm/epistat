//! Observed against predicted risk in groups of the predictions, as the
//! quantile groups of `riskRegression::plotCalibration`.
//!
//! [`estimate`] takes the predicted risk of the event by one time `t` for every
//! row, sorts the rows into groups by the predicted risk, and for each group
//! returns the mean predicted risk and the observed risk by `t`: one minus the
//! Kaplan-Meier estimate in the group for single-event data, and the
//! Aalen-Johansen cumulative incidence of the cause when there is a competing
//! event. A well-calibrated prediction has the two equal in every group. The
//! observed risk of a group is the estimate of that group's own follow-up, so
//! censoring is allowed for by the estimator within the group and no weights
//! are needed. It is the same as weighting by the inverse probability of
//! censoring when the censoring distribution is estimated separately in each
//! group.
//!
//! # Groups
//!
//! [`Groups::Quantiles`] with `q` groups cuts at the type 7 quantiles of the
//! predicted risks of the used rows at `0, 1/q, ..., 1`, as `quantile(p, seq(0,
//! 1, 1/q))` does, drops repeated cut points, and puts a row with risk `r` in
//! the group `(b_{k-1}, b_k]`, the first group also containing `b_0`, as
//! `cut(include.lowest = TRUE)` does. [`Groups::Breaks`] takes the cut points
//! from the caller. When the predictions take no more distinct values than
//! there are cut points, each distinct value is a group of its own. The
//! groups are those of [`epistat_stats::cut::Cut`], which the calibration of
//! a binary outcome in `epistat_glm::calibration` shares.
//!
//! # What is left out
//!
//! The confidence limits of the observed risk are not computed: neither
//! `plotCalibration` nor `Score` gives them. The calibration by pseudo-values, the
//! smoothed curve by nearest neighbours and the calibration slope and intercept
//! are in [`recalibration`](super::recalibration).
//!
//! # Differences from `riskRegression`
//!
//! - `plotCalibration` with few distinct predictions builds its groups from
//!   `factor(sort(p))`, which orders the predictions separately from the rows, so
//!   the observed risks are those of the wrong rows. The groups here are
//!   assigned to the rows they belong to. The R script of the test shows the
//!   misassignment.
//! - A group with no row is left out. `plotCalibration` returns a row of
//!   missing values.
//! - The predicted risks must lie in `[0, 1]`.
//! - `prodlim` returns a missing value for the observed risk of a group when
//!   the time is after the last time in the group, and so does this function,
//!   as `None`.
//!
//! # Errors of the computed numbers
//!
//! The mean predicted risk is a sum of at most `n` terms in `[0, 1]`, so it has
//! the relative error `n eps` in each implementation. The observed risk is a
//! product-limit estimate of at most `n` factors, each with the relative error
//! of a division of two counts, so its absolute error is at most
//! `(n + 2) eps` in each. Quantile cut points interpolate between two risks
//! with an error of a few `eps`, and a row exactly on a cut point is therefore
//! the one place where two implementations may disagree on the group: the test
//! data has none.
//!
//! # References
//!
//! 1. Gerds TA, Kattan MW. Medical Risk Prediction Models: With Ties to
//!    Machine Learning. Chapman and Hall/CRC, 2021. Chapter on calibration.
//! 2. Ozenne B, Sorensen AL, Scheike T, Torp-Pedersen C, Gerds TA.
//!    riskRegression: predicting the risk of an event using Cox regression
//!    models. R J 2017;9(2):440-60. doi:10.32614/RJ-2017-062
//! 3. Austin PC, Harrell FE, van Klaveren D. Graphical calibration curves and
//!    the integrated calibration index (ICI) for survival models. Stat Med
//!    2020;39(21):2714-42. doi:10.1002/sim.8570

use super::marginal::marginal_risk;
use super::prepare::sort_rows;
use crate::error::{Error, Result};
use crate::surv::SurvData;
use crate::timefix::TimeFix;
use epistat_core::{Horizon, InputError};
use epistat_stats::cut::Cut;

pub(crate) mod engine;
pub(crate) use engine::*;

/// How the rows are divided into groups.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Groups {
    /// This many groups of about equal size, from the quantiles of the
    /// predictions. At least 1.
    Quantiles(usize),
    /// The cut points, which must cover every prediction.
    Breaks(Vec<f64>),
}


impl CalibrationOptions {
    /// The options with the given groups and the defaults of the others.
    #[must_use]
    pub fn new(groups: Groups) -> Self {
        Self {
            timefix: TimeFix::Exact,
            cause: None,
            groups,
        }
    }
}

/// One group of the predictions.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct RiskGroup {
    /// The lower cut point: the group holds risks above it, or at it for the
    /// first group. For a group of one distinct value, that value.
    pub lower: f64,
    /// The upper cut point, included. For a group of one distinct value, that
    /// value.
    pub upper: f64,
    /// The number of rows.
    pub n: usize,
    /// The mean predicted risk.
    pub predicted: f64,
    /// The observed risk by the time, `None` when the time is after the last
    /// time in the group.
    pub observed: Option<f64>,
}

/// The result of [`estimate`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Calibration {
    /// The time the risks are for.
    pub time: f64,
    /// The cut points, ascending. Empty when each distinct prediction is a
    /// group.
    pub breaks: Vec<f64>,
    /// The groups with at least one row, by ascending risk.
    pub groups: Vec<RiskGroup>,
    /// The number of rows given.
    pub n_rows: usize,
    /// The number of rows of positive weight.
    pub n_used: usize,
}


