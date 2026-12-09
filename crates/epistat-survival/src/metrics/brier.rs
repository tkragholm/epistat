//! The Brier score and its R-squared at chosen times, as `survival::brier`.
//!
//! [`estimate`] takes the predicted probability of the event by each time, for
//! every row, and returns the censoring-weighted mean squared difference
//! between that probability and the outcome, with the same for a model that
//! predicts the Kaplan-Meier estimate to everyone, and the ratio of the two.
//! The predictions are supplied: for a Cox model they are one minus the
//! survival curves of [`cox::predict::survfit`](crate::cox::predict::survfit)
//! read at the times.
//!
//! # Method
//!
//! Let `T_i` be the time of row `i`, `d_i` its status (1 for the event, 0 for
//! censored), `w_i` its case weight divided by the total weight, `p_i(t)` its
//! predicted probability of the event by `t` and `p_0(t)` one minus the
//! Kaplan-Meier estimate of survival. `G` is the Kaplan-Meier estimate of the
//! censoring distribution, weighted by `w`. At time `t` a row is given the
//! weight and the squared error
//!
//! ```text
//! v_i = 0                          if T_i < t and d_i = 0
//!     = w_i / G(min(T_i, t))       otherwise
//! e_i = p_i(t)^2                   if T_i > t
//!     = (d_i - p_i(t))^2           if T_i <= t
//! ```
//!
//! and the score is `B(t) = sum v_i e_i / sum v_i`. The score of the
//! Kaplan-Meier model, `B_0(t)`, is the same with `p_0` in place of `p_i`,
//! `rsquared = 1 - B(t) / B_0(t)`, and `eff_n = 1 / sum v_i^2` is the number of
//! rows that equal weights would have to carry for the same variance of the
//! weighted mean. `survival` calls this the effective sample size.
//!
//! With `ties`, every censoring time is moved right by half the smallest gap
//! between distinct times before the censoring distribution is estimated, and
//! everything above uses the moved times. A death and a censoring at one time
//! are then ordered with the death first, and a row censored at exactly `t` is
//! counted as still at risk beyond `t`. Without it the times are used as they
//! are, a row censored at `t` counts at `t` with outcome 0, and the censoring
//! distribution is the plain Kaplan-Meier estimate.
//!
//! # What is supported
//!
//! Right-censored data with one event code and case weights. A start column
//! is accepted with an id column, one row per subject and one common start
//! time: the start then only says when follow-up began, and the score is that of
//! the follow-up to the stop. `survival::brier` also accepts a subject on
//! several rows, with an id, but takes every row for a subject, so a subject
//! split into two rows is counted twice and the censoring distribution sees
//! the split as a censoring. That is wrong whatever the model, the R script
//! shows it, and such data is an error here. Strata are not part of the score:
//! the censoring distribution is estimated over all rows, as in `brier`.
//! `brier` can also use the Efron approximation for the baseline of a Cox
//! model fitted with it (`efron = TRUE`), which is not offered here since the
//! predictions are the caller's.
//!
//! # Errors of the computed numbers
//!
//! `G` is a product of at most `m` rounded factors, so a weight has a relative
//! error of at most `(m + 3) eps`. The score is a ratio of two sums of `n`
//! non-negative terms, each with that error, so `B` has a relative error of at
//! most `(2 (m + 3) + 2 n) eps` including a second implementation's, and
//! `rsquared` inherits it multiplied by `B / B_0 / (1 - B / B_0)`.
//!
//! # References
//!
//! 1. Therneau TM. A Package for Survival Analysis in R. R package `survival`
//!    3.8: `brier` and its help page.
//! 2. Graf E, Schmoor C, Sauerbrei W, Schumacher M. Assessment and comparison
//!    of prognostic classification schemes for survival data. Stat Med
//!    1999;18(17-18):2529-45.
//!    doi:10.1002/(SICI)1097-0258(19990915/30)18:17/18<2529::AID-SIM274>3.0.CO;2-5
//! 3. Gerds TA, Schumacher M. Consistent estimation of the expected Brier
//!    score in general survival models with right-censored event times.
//!    Biom J 2006;48(6):1029-40. doi:10.1002/bimj.200610301

use epistat_core::InputError;
use epistat_linalg::MatRef;
use rayon::prelude::*;

use super::censoring::CensoringKm;
use super::prepare::{check_common_start, check_shape};
use crate::error::{Error, Result};
use crate::order::sort_by_key;
use crate::surv::SurvData;
use crate::timefix::TimeFix;

pub(crate) mod engine;
pub(crate) use engine::*;

/// How a censoring time tied with an event time is ordered, `ties` of
/// `brier`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum CensoringTies {
    /// The censoring times move right by half the smallest gap between
    /// times, so a row censored at an event time is at risk at it, as
    /// `ties = TRUE`.
    #[default]
    Shift,
    /// The times stay as they are, as `ties = FALSE`.
    Keep,
}



impl Default for BrierOptions {
    fn default() -> Self {
        Self {
            timefix: TimeFix::default(),
            ties: CensoringTies::Shift,
        }
    }
}

/// The result of [`estimate`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Brier {
    /// The times, as given.
    pub times: Vec<f64>,
    /// The Brier score of the predictions at each time.
    pub brier: Vec<f64>,
    /// The Brier score of the Kaplan-Meier model at each time.
    pub null_brier: Vec<f64>,
    /// `1 - brier / null_brier`, `None` where the Kaplan-Meier model has score 0.
    pub rsquared: Vec<Option<f64>>,
    /// One minus the Kaplan-Meier estimate of survival at each time,
    /// `detail = TRUE` of `brier`.
    pub p0: Vec<f64>,
    /// The effective sample size at each time.
    pub eff_n: Vec<f64>,
    /// The number of rows given.
    pub n_rows: usize,
    /// The number of rows of positive weight.
    pub n_used: usize,
}


/// One minus the weighted Kaplan-Meier estimate at each of `times`, with
/// events before censorings at a tied time. `time` is ascending. The estimate
/// is the product limit of the events, which [`CensoringKm`] computes for the
/// flag it is given, here the event.
fn km_risk(time: &[f64], event: &[bool], weight: &[f64], times: &[f64]) -> Vec<f64> {
    let km = CensoringKm::new(time, event, weight, false);
    times.iter().map(|&t| 1.0 - km.at(t)).collect()
}


