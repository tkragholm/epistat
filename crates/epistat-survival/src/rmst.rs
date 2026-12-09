//! Restricted mean survival time and restricted mean time lost in two groups,
//! with their difference and ratios, as `survRM2::rmst2` gives them without
//! covariates.
//!
//! # Algorithm
//!
//! Each group has a Kaplan-Meier curve `S`. Its restricted mean survival time
//! up to the horizon `tau` is the area under the curve, and the restricted
//! mean time lost is the area above it,
//!
//! ```text
//! RMST = integral of S(t) dt from the origin to tau,     RMTL = tau - RMST.
//! ```
//!
//! The variance of the area is the one of [`GroupCurve::rmean`] \[1\]\[2\]. It is
//! the same for the time lost, whose confidence limits are those of the mean
//! turned around `tau`. The two groups are independent, so for group 1 against
//! group 0, with the variances `v1` and `v0`,
//!
//! ```text
//! difference     RMST1 - RMST0,        standard error sqrt(v1 + v0)
//! ratio          RMST1 / RMST0,        standard error of its log
//!                                      sqrt(v1 / RMST1^2 + v0 / RMST0^2)
//! loss ratio     RMTL1 / RMTL0,        standard error of its log
//!                                      sqrt(v1 / RMTL1^2 + v0 / RMTL0^2)
//! ```
//!
//! The limits of the difference are `est -+ z se`, those of a ratio are
//! `exp(log est -+ z se)`, and the p-value of each is the two-sided normal one
//! for the estimate over its standard error, on the log scale for a ratio \[3\].
//! An undefined value is `None`: a ratio with a restricted mean or time lost of
//! zero in either group, and a p-value of `0 / 0`.
//!
//! # The horizon
//!
//! The horizon has no default. [`RmstHorizon::At`] is a horizon the caller
//! chooses, which is the question the analysis asks. [`RmstHorizon::Largest`] is the
//! rule of `rmst2` when it is given no `tau`: the largest horizon up to which
//! both curves are determined by the data. A curve is determined to its last
//! time, and beyond it only when every row at the last time has the event, so
//! that the curve is zero from there on. With `U` that limit of each group and
//! `L` the last time of each, the largest horizon is the smaller of `U` of the
//! two groups, and at most the larger of the two last times. A horizon above
//! the largest is an error, as in `rmst2`, since the curve beyond it would
//! be carried forward by assumption.
//!
//! # Input
//!
//! The data are follow-up data with one event code, and the arm is an
//! argument with one code per row and two levels, not the stratum column of
//! the data, which these functions refuse. The arm with the smaller code is
//! group 0, the reference, and the other is group 1, as `arm == 0` and
//! `arm == 1` in `rmst2`. The tie rule of [`TimeFix`] is applied first, as `survfit` does.
//! Rows of weight 0 are not used, and a group with no row of positive weight
//! is an error. Case weights, delayed entry and the other things
//! [`survfit`](crate::survfit) accepts are accepted here, which `rmst2` does
//! not take.
//!
//! # Differences from survRM2
//!
//! - `rmst2` calls the origin 0 whatever the data. The origin here is that of
//!   the curves, the smaller of 0 and every time, which is the same for times
//!   that are not negative.
//! - `rmst2` with `covariates` is [`rmst2_regression`], see below. It takes the
//!   arm as an argument and the covariates as a matrix, and refuses
//!   case weights and delayed entry, which `rmst2` does not take.
//!
//! # Covariates
//!
//! [`rmst2_regression`] fits the regression of the restricted mean on the arm
//! and covariates by inverse probability of censoring weighting \[4\]. With
//! `Y = min(T, tau)`, `D = 1` for an event or when `Y = tau` and `0` otherwise,
//! and `G` the Kaplan-Meier estimate of the censoring distribution of the
//! subject's own arm, with the censorings at a time counted as if they came
//! after the events at it, so that `G(Y)` includes them, the coefficients
//! solve
//!
//! ```text
//! sum over subjects of  D / G(Y)  x  (Y - g^-1(x' beta)) = 0,
//! ```
//!
//! with `x` the intercept, the arm and the covariates. The link is the identity
//! for a difference, the log for a ratio of restricted means, where the
//! equation is that of the quasi-Poisson model, and the log again for a ratio of
//! restricted times lost, with `tau - Y` for `Y`. The covariance is `A^-1 S A^-1`,
//! with `A` the sum of `x x'` over all subjects, times `exp(x' beta)` for a log
//! link, and `S` the sum over subjects of the products of
//!
//! ```text
//! kappa_i = s_i + (1 - D_i) q(Y_i) / R(Y_i) - sum over k with Y_k <= Y_i of (1 - D_k) q(Y_k) / R(Y_k)^2,
//! s_i = D_i / G(Y_i) x_i e_i,     q(u) = sum of s_j over subjects with Y_j >= u,
//! ```
//!
//! `e_i` the residual and `R(u)` the number of subjects of the arm with
//! `Y >= u`. The third term is the effect of estimating `G`. The limits and the
//! p-value are Wald, `exp` of the limits for a ratio, and the p-value is the
//! normal one, `2 Phi(-|z|)`, where `rmst2` forms `1 - pchisq(z^2, 1)`, which
//! is 0 below about `1e-16` and cannot show a smaller one.
//!
//! # References
//!
//! 1. Miller R. G. (1981) Survival Analysis, Wiley, pp. 195-6.
//! 2. Royston P., Parmar M. K. B. (2013) Restricted mean survival time: an
//!    alternative to the hazard ratio for the design and analysis of randomized
//!    trials with a time-to-event outcome, BMC Med Res Methodol 13: 152.
//! 3. Uno H., Claggett B., Tian L. et al. (2014) Moving beyond the hazard
//!    ratio in quantifying the between-group difference in survival analysis,
//!    J Clin Oncol 32: 2380-5.
//! 4. Tian L., Zhao L., Wei L. J. (2014) Predicting the restricted mean event
//!    time with the subject's baseline covariates in survival analysis,
//!    Biostatistics 15: 222-233.

use epistat_core::{Covariance, Horizon, InputError, Level};
use epistat_glm::{Family, Glm, Link};
use epistat_inference::sandwich::sandwich;
use epistat_linalg::{Attempt, Mat, MatRef, weighted_gram};

use crate::check::refuse_non_finite_matrix;
use crate::covariance;
use crate::error::{Error, Result};
use crate::metrics::censoring::CensoringKm;
use crate::surv::SurvData;
use crate::survfit::{ConfType, GroupCurve, Survfit, by_strata};
use crate::timefix::TimeFix;

pub(crate) mod engine;
pub(crate) use engine::*;

/// The horizon of the restricted means, `tau` of `rmst2`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum RmstHorizon {
    /// A horizon chosen by the caller, in the data's unit.
    At(Horizon),
    /// The largest horizon up to which both curves are determined, the rule
    /// `rmst2` follows without a `tau`. See the [module documentation](self).
    Largest,
}

impl From<Horizon> for RmstHorizon {
    /// [`RmstHorizon::At`] the horizon.
    fn from(horizon: Horizon) -> Self {
        Self::At(horizon)
    }
}

impl From<f64> for RmstHorizon {
    /// [`RmstHorizon::At`] the time, in the data's unit.
    fn from(time: f64) -> Self {
        Self::At(Horizon::from(time))
    }
}


impl RmstOptions {
    /// Options with the horizon given, a time, a [`Horizon`] or
    /// [`RmstHorizon::Largest`], the tie rule of `survfit` and 95 per cent
    /// limits.
    #[must_use]
    pub fn new(horizon: impl Into<RmstHorizon>) -> Self {
        Self {
            horizon: horizon.into(),
            timefix: TimeFix::default(),
            level: Level::default(),
        }
    }
}

/// The restricted mean survival time and time lost of one group.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct GroupRmst {
    /// The caller's arm code of the group.
    pub group: u32,
    /// The number of rows used in the group.
    pub n: usize,
    /// The restricted mean survival time.
    pub rmst: f64,
    /// Its standard error, which is also that of the time lost, `None` where
    /// it is undefined.
    pub se: Option<f64>,
    /// The lower confidence limit of the restricted mean survival time.
    pub rmst_lower: Option<f64>,
    /// The upper confidence limit of the restricted mean survival time.
    pub rmst_upper: Option<f64>,
    /// The restricted mean time lost, `tau - rmst`.
    pub rmtl: f64,
    /// The lower confidence limit of the time lost.
    pub rmtl_lower: Option<f64>,
    /// The upper confidence limit of the time lost.
    pub rmtl_upper: Option<f64>,
    /// The last time of the group's curve.
    pub last_time: f64,
    /// Whether every row at the last time has the event, so that the curve is
    /// determined beyond it.
    pub ends_in_event: bool,
}

/// A contrast between the groups with its limits and p-value.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct RmstContrast {
    /// The difference or ratio, group 1 against group 0.
    pub estimate: Option<f64>,
    /// The standard error of the difference, or of the logarithm of a ratio.
    pub se: Option<f64>,
    /// The lower confidence limit.
    pub lower: Option<f64>,
    /// The upper confidence limit.
    pub upper: Option<f64>,
    /// The two-sided p-value of no difference, or of a ratio of 1.
    pub p_value: Option<f64>,
}

/// The restricted means of two groups and their contrasts.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Rmst2 {
    /// The horizon used.
    pub tau: f64,
    /// The largest horizon the data determine, see [`RmstHorizon::Largest`].
    pub tau_largest: f64,
    /// The reference group, the arm with the smaller code.
    pub group0: GroupRmst,
    /// The other group.
    pub group1: GroupRmst,
    /// `RMST1 - RMST0`.
    pub difference: RmstContrast,
    /// `RMST1 / RMST0`.
    pub ratio: RmstContrast,
    /// `RMTL1 / RMTL0`.
    pub loss_ratio: RmstContrast,
    /// The confidence level of the limits.
    pub level: Level,
    /// The number of rows given.
    pub n_rows: usize,
    /// The number of rows of positive weight, which are the rows used.
    pub n_used: usize,
}


/// The data with `arm` as its groups, checked to have two levels.
fn with_arm<'a>(data: &SurvData<'a>, arm: &'a [u32]) -> Result<SurvData<'a>> {
    let data = data.with_groups(Some(arm), "rmst2", "arm")?;
    if data.n_strata() != 2 {
        return Err(Error::not_applicable(format!(
            "rmst2 compares two arms, and the arm has {} levels",
            data.n_strata()
        )));
    }
    Ok(data)
}

/// The two curves and the horizon: the one asked for, checked against the
/// largest the data determine, and that largest.
fn horizon(data: &SurvData<'_>, opts: &RmstOptions) -> Result<(GroupCurve, GroupCurve, f64, f64)> {
    let fit = by_strata(
        data,
        &Survfit::engine()
            .timefix(opts.timefix)
            .conf_type(ConfType::None),
    )?;
    let [curve0, curve1] = fit.groups.as_slice() else {
        return Err(Error::no_information(
            "rmst2 needs rows of positive weight in both groups",
        ));
    };
    let (limit0, limit1) = (determined_to(curve0), determined_to(curve1));
    let last = curve0.time[curve0.time.len() - 1].max(curve1.time[curve1.time.len() - 1]);
    let tau_largest = limit0.min(limit1).min(last);
    let tau = match opts.horizon {
        RmstHorizon::Largest => tau_largest,
        RmstHorizon::At(horizon) => {
            let tau = crate::check::horizon_time(horizon, None)?;
            if tau > tau_largest {
                return Err(Error::options(format!(
                    "the horizon {tau} is above {tau_largest}, the largest up to which \
                     both curves are determined by the data"
                )));
            }
            tau
        }
    };
    Ok((curve0.clone(), curve1.clone(), tau, tau_largest))
}

/// Up to which horizon a curve is determined: its last time, or without limit
/// when every row at the last time has the event.
fn determined_to(curve: &GroupCurve) -> f64 {
    if ends_in_event(curve) {
        f64::INFINITY
    } else {
        curve.time[curve.time.len() - 1]
    }
}

fn ends_in_event(curve: &GroupCurve) -> bool {
    let last = curve.time.len() - 1;
    curve.count_censor[last] == 0 && curve.count_event[last] > 0
}

fn group_rmst(curve: &GroupCurve, tau: f64, z: f64) -> Result<GroupRmst> {
    let r = crate::survfit::restricted_mean(curve, tau)?;
    let half = r.se.map(|se| z * se);
    let rmtl = tau - r.mean;
    Ok(GroupRmst {
        group: curve.group,
        n: curve.n,
        rmst: r.mean,
        se: r.se,
        rmst_lower: half.map(|half| r.mean - half),
        rmst_upper: half.map(|half| r.mean + half),
        rmtl,
        rmtl_lower: half.map(|half| tau - (r.mean + half)),
        rmtl_upper: half.map(|half| tau - (r.mean - half)),
        last_time: curve.time[curve.time.len() - 1],
        ends_in_event: ends_in_event(curve),
    })
}

/// A contrast of `centre`, on the scale the limits are formed on, with
/// standard error `se`. What is reported is `exp(centre)` when `exponentiate`
/// is set.
pub(crate) fn contrast(centre: f64, se: f64, z: f64, exponentiate: bool) -> RmstContrast {
    let map = |v: f64| if exponentiate { v.exp() } else { v };
    let statistic = centre / se;
    let p_value = if statistic.is_nan() {
        None
    } else {
        Some(epistat_stats::dist::normal::two_sided_p(statistic))
    };
    let defined = |v: f64| Some(v).filter(|v| !v.is_nan());
    RmstContrast {
        estimate: defined(map(centre)),
        se: defined(se),
        lower: defined(map(centre - z * se)),
        upper: defined(map(centre + z * se)),
        p_value,
    }
}

/// The effect of an arm or covariate on the restricted mean.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RmstEffect {
    /// A difference of restricted mean survival times, the identity link.
    Difference,
    /// A ratio of restricted mean survival times, the log link.
    Ratio,
    /// A ratio of restricted mean times lost, the log link on `tau - Y`.
    LossRatio,
}

/// The coefficients of a regression of the restricted mean.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct RmstRegression {
    /// The effect modelled.
    pub effect: RmstEffect,
    /// The horizon used.
    pub tau: f64,
    /// The largest horizon the data determine, see [`RmstHorizon::Largest`].
    pub tau_largest: f64,
    /// The coefficients: the intercept, the arm and then the covariates.
    pub coefficients: Vec<f64>,
    /// Their standard errors.
    pub se: Vec<Option<f64>>,
    /// The covariance matrix, `p` by `p`.
    pub covariance: Covariance,
    /// `coefficient / se`.
    pub z: Vec<Option<f64>>,
    /// The two-sided normal p-value of each coefficient.
    pub p_value: Vec<Option<f64>>,
    /// `exp(coefficient)` for a ratio, `None` for a difference.
    pub ratio: Option<Vec<f64>>,
    /// The lower limit, on the scale of the ratio for a ratio and of the
    /// coefficient for a difference.
    pub lower: Vec<Option<f64>>,
    /// The upper limit, on the same scale.
    pub upper: Vec<Option<f64>>,
    /// The confidence level of the limits.
    pub level: Level,
    /// The number of rows used.
    pub n_used: usize,
    /// The number of rows given.
    pub n_rows: usize,
    /// The convergence of the weighted fit, which a fit that did not
    /// converge never reaches.
    pub(crate) diagnostics: epistat_core::Diagnostics,
}

/// The three effects of `rmst2` with covariates.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct AdjustedRmst {
    /// The difference of restricted mean survival times.
    pub difference: RmstRegression,
    /// The ratio of restricted mean survival times.
    pub ratio: RmstRegression,
    /// The ratio of restricted mean times lost.
    pub loss_ratio: RmstRegression,
}



