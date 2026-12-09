//! Survival curves for a covariate path that changes over time, as
//! `survfit.coxph` with `newdata` in counting-process form and `id`.
//!
//! A subject is given as consecutive intervals `(start_i, stop_i]`, each with
//! its covariates, offset and stratum. The curve of the subject adds, over the
//! baseline times in each interval, the baseline increments of that interval's
//! stratum multiplied by the relative risk `theta_i` of the interval:
//!
//! ```text
//! H(t)   = sum over s <= t of theta(s) h(s)
//! S(t)   = exp(-H(t))            or     exp(sum over s <= t of theta(s) l(s))
//! var H  = sum over s <= t of theta(s)^2 v(s)  +  d(t)' V d(t)
//! d(t)   = sum over s <= t of theta(s) (h(s) z(s) - xbar(s)),
//! ```
//!
//! where `h`, `v`, `xbar` and `l` are the increments of the baseline of the
//! stratum the subject is in at `s`, `z(s)` the covariates less the reference
//! of the baseline, and `V` the covariance of the coefficients. This is the
//! delta-method variance of Tsiatis \[1\] with the covariates a step function
//! of time, which `survfit.coxph` gives for the same input.
//!
//! The times of the curve are the baseline times of the strata. Where the
//! intervals of a subject leave a gap, `survfit.coxph` shifts the times after
//! the gap back by its length. The times here are the baseline times as they
//! are, and no hazard accrues in the gap. Intervals of one subject must be in
//! time order and may not overlap.
//!
//! # References
//!
//! 1. Tsiatis AA. A large sample study of Cox's regression model. Ann Stat
//!    1981;9(1):93-108. doi:10.1214/aos/1176345335
//! 2. Therneau TM, Grambsch PM. Modeling survival data: extending the Cox
//!    model. New York: Springer; 2000.

use std::collections::HashMap;

use epistat_core::InputError;
use epistat_linalg::MatRef;
use epistat_stats::dist::normal;

use super::{
    CoxSurvfitOptions, CurveType, FittedModel, Model, NewData, bands, centred_row, curve_baseline,
    quad,
};
use crate::check::check_lengths;
use crate::error::{Error, Result};

pub(crate) mod engine;
pub(crate) use engine::*;


/// The curve of one subject, at the baseline times inside its intervals.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct PathCurve {
    /// The subject.
    pub id: u32,
    /// The times, ascending when the intervals are in order.
    pub time: Vec<f64>,
    /// The caller's code of the stratum each time is read from, `None`
    /// without strata.
    pub stratum: Vec<Option<u32>>,
    /// The sum of the case weights at risk at each time, in its stratum.
    pub n_risk: Vec<f64>,
    /// The sum of the case weights of the events at each time.
    pub n_event: Vec<f64>,
    /// The sum of the case weights that leave without the event.
    pub n_censor: Vec<f64>,
    /// The cumulative hazard.
    pub cumulative_hazard: Vec<f64>,
    /// The survival.
    pub survival: Vec<f64>,
    /// The standard error of the cumulative hazard, that is of `log S`.
    pub se: Option<Vec<f64>>,
    /// The lower confidence limit, `None` where it is undefined.
    pub lower: Option<Vec<Option<f64>>>,
    /// The upper confidence limit.
    pub upper: Option<Vec<Option<f64>>>,
}

/// The curves of [`survfit_paths`], one per subject in order of first appearance.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct PathCurves {
    /// The caller's code of each stratum, `None` without strata.
    pub strata: Vec<Option<u32>>,
    /// One curve per subject.
    pub curves: Vec<PathCurve>,
}


