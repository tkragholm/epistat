//! Survival curves for a covariate path that changes over time, as
//! `survfit.coxph` with `newdata` in counting-process form and `id`.
//!
//! A subject is given as consecutive intervals `(start_i, stop_i]`, each with
//! its covariates, offset and stratum. The curve of the subject adds, over the
//! baseline times in each interval, the baseline increments of that interval's
//! stratum multiplied by the relative risk $\theta_i$ of the interval:
//!
//! $$
//! \begin{aligned}
//! H(t) &= \sum_{s \le t} \theta(s) h(s), \cr
//! S(t) &= \exp(-H(t)) \quad\text{or}\quad \exp\Bigl(\sum_{s \le t} \theta(s) l(s)\Bigr), \cr
//! \operatorname{Var} H &= \sum_{s \le t} \theta(s)^2 v(s) + d(t)^\top V d(t), \cr
//! d(t) &= \sum_{s \le t} \theta(s) \bigl(h(s) z(s) - \bar x(s)\bigr),
//! \end{aligned}
//! $$
//!
//! where $h$, $v$, $\bar x$ and $l$ are the increments of the baseline of the
//! stratum the subject is in at $s$, $z(s)$ the covariates less the reference
//! of the baseline, and $V$ the covariance of the coefficients. This is the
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
};
use crate::check::check_lengths;
use crate::covariance::standard_error;
use crate::error::{Error, Result};

pub(crate) mod engine;

/// The curve of one subject, at the baseline times inside its intervals.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct PathCurve {
    pub(crate) id: u32,
    pub(crate) time: Vec<f64>,
    pub(crate) stratum: Vec<Option<u32>>,
    pub(crate) n_risk: Vec<f64>,
    pub(crate) n_event: Vec<f64>,
    pub(crate) n_censor: Vec<f64>,
    pub(crate) cumulative_hazard: Vec<f64>,
    pub(crate) survival: Vec<f64>,
    pub(crate) se: Option<Vec<Option<f64>>>,
    pub(crate) lower: Option<Vec<Option<f64>>>,
    pub(crate) upper: Option<Vec<Option<f64>>>,
}

impl PathCurve {
    /// The subject.
    #[must_use]
    pub const fn id(&self) -> u32 {
        self.id
    }

    /// The times, ascending when the intervals are in order.
    #[must_use]
    pub fn time(&self) -> &[f64] {
        &self.time
    }

    /// The caller's code of the stratum each time is read from, `None`
    /// without strata.
    #[must_use]
    pub fn stratum(&self) -> &[Option<u32>] {
        &self.stratum
    }

    /// The sum of the case weights at risk at each time, in its stratum.
    #[must_use]
    pub fn n_risk(&self) -> &[f64] {
        &self.n_risk
    }

    /// The sum of the case weights of the events at each time.
    #[must_use]
    pub fn n_event(&self) -> &[f64] {
        &self.n_event
    }

    /// The sum of the case weights that leave without the event.
    #[must_use]
    pub fn n_censor(&self) -> &[f64] {
        &self.n_censor
    }

    /// The cumulative hazard.
    #[must_use]
    pub fn cumulative_hazard(&self) -> &[f64] {
        &self.cumulative_hazard
    }

    /// The survival.
    #[must_use]
    pub fn survival(&self) -> &[f64] {
        &self.survival
    }

    /// The standard error of the cumulative hazard, that is of `log S`, at
    /// each time, `None` where the covariance of the coefficients is
    /// undefined.
    #[must_use]
    pub fn se(&self) -> Option<&[Option<f64>]> {
        self.se.as_deref()
    }

    /// The lower confidence limit, `None` where it is undefined.
    #[must_use]
    pub fn lower(&self) -> Option<&[Option<f64>]> {
        self.lower.as_deref()
    }

    /// The upper confidence limit.
    #[must_use]
    pub fn upper(&self) -> Option<&[Option<f64>]> {
        self.upper.as_deref()
    }
}

/// The curves of [`survfit_paths`](crate::engine::cox::survfit_paths), one per subject in order of first appearance.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct PathCurves {
    pub(crate) strata: Vec<Option<u32>>,
    pub(crate) curves: Vec<PathCurve>,
}

impl PathCurves {
    /// The caller's code of each stratum, `None` without strata.
    #[must_use]
    pub fn strata(&self) -> &[Option<u32>] {
        &self.strata
    }

    /// One curve per subject.
    #[must_use]
    pub fn curves(&self) -> &[PathCurve] {
        &self.curves
    }
}
