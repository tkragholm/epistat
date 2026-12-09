//! Pseudo-observations made by inverse probability of censoring weighting, with
//! a Cox model of the censoring, as `eventglm` makes them with
//! `model.censoring = "coxph"`.
//!
//! # Algorithm
//!
//! For a subject with follow-up time $T_i$, status $D_i$ (0 for censored) and the
//! covariates $z_i$ of the censoring model, and a time $t$, the outcome of the
//! target is
//!
//! $$
//! \begin{aligned}
//! \text{Survival} &: V_i = 1 - \mathbf{1}(T_i < t,\ D_i > 0) \cr
//! \text{CumulativeIncidence}(k) &: V_i = \mathbf{1}(T_i < t,\ D_i = k) \cr
//! \text{RestrictedMean} &: V_i = \min(T_i, t) \cr
//! \text{RestrictedTimeLost}(k) &: V_i = \bigl(t - \min(T_i, t)\bigr)\thinspace \mathbf{1}(D_i = k)
//! \end{aligned}
//! $$
//!
//! and it is observed when $I_i = \mathbf{1}(T_i \ge t \text{ or } D_i > 0)$. The estimand is the
//! target at $t$. The probability of not
//! being censored, $G_i = G(\min(T_i, t) \mid z_i)$, comes from the Cox model of the
//! censoring, fitted to $(T_i, \mathbf{1}(D_i = 0))$ on $z$, whose survival function at the
//! subject's covariates is $\exp(-\theta_i H_0)$ with the Efron or Breslow
//! baseline of [`cox::predict`](crate::cox::predict), as `survfit.coxph` gives it
//! \[1\]\[2\]. A time before the first exit time has $G = 1$. With
//! $X_i = I_i V_i / G_i$ and $n$ subjects, the pseudo-observation is
//!
//! $$
//! \begin{aligned}
//! \text{Binder} &: \hat\theta + (n - 1)\Bigl(\hat\theta - \frac{1}{n - 1}\sum_{j \ne i} X_j\Bigr) = X_i,
//!   \qquad \hat\theta = \frac{1}{n}\sum_j X_j \cr
//! \text{Hajek} &: n\hat\theta - (n - 1)\hat\theta_{(-i)}, \qquad \hat\theta = \frac{\sum X}{\sum I / G}
//! \end{aligned}
//! $$
//!
//! where $\hat\theta_{(-i)}$ leaves out subject $i$ from both sums. The Binder form
//! reduces to the weighted outcome itself. It is `eventglm`'s default. The
//! regression on the pseudo-observations is [`Pseudo::regress`].
//!
//! # The other censoring models of `eventglm`
//!
//! `model.censoring = "independent"`, the default of `eventglm`, is not weighted.
//! It is the exact jackknife of the Kaplan-Meier or Aalen-Johansen estimate of
//! the whole sample, which is [`PseudoMethod::Jackknife`](super::PseudoMethod) without a
//! stratum column. `"stratified"` is the exact jackknife within the strata of the
//! interaction of the censoring covariates, which is [`PseudoMethod::Jackknife`](super::PseudoMethod)
//! with that interaction as the stratum column. Both are checked against
//! `eventglm`. `"aareg"`, a censoring model of Aalen's additive regression, is
//! not provided.
//!
//! # Differences from eventglm
//!
//! `eventglm` reads `coxsurv$time <= t` and falls back to the first time of the
//! curve when no time is that early, so for a time before every exit time it takes
//! `G` at the first exit time, which is below 1 when someone is censored there. The
//! probability of not being censored is 1 before any censoring, and that is what is
//! used here. The difference concerns only times before the first exit time.
//!
//! # References
//!
//! 1. Binder D. A. (1992) Fitting Cox's proportional hazards models from survey
//!    data, Biometrika 79: 139-147.
//! 2. Sachs M. C., Gabriel E. E. (2022) Event history regression with
//!    pseudo-observations: computation and an implementation in R, J Stat
//!    Softw 102(9).

use epistat_core::InputError;
use epistat_linalg::MatRef;

use crate::check::{check_ascending, refuse_non_finite_matrix};
use crate::cox::predict::{CoxPredictOptions, CoxPredictType, FittedModel, NewData, predict};
use crate::cox::{Cox, fit};
use crate::error::{Error, Result};
use crate::surv::SurvData;
use crate::timefix::TimeFix;

use super::{GroupEstimate, PseudoValues, Target};

pub(crate) mod engine;
pub(crate) use engine::*;

/// How the pseudo-observation is formed from the weighted outcome, `ipcw.method`
/// of `eventglm`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum IpcwMethod {
    /// The mean of the weighted outcomes, `"binder"`.
    #[default]
    Binder,
    /// The ratio of the sums of the weighted outcome and of the weights,
    /// `"hajek"`.
    Hajek,
}

impl PseudoIpcwOptions {
    /// Options for a target with `eventglm`'s Binder form and `survival`'s tie
    /// rule.
    #[must_use]
    pub fn new(target: Target) -> Self {
        Self {
            target,
            method: IpcwMethod::default(),
            timefix: TimeFix::default(),
        }
    }
}

/// The outcome of a subject that a target weights: the targets with a
/// cumulative hazard have none.
#[derive(Clone, Copy)]
enum Outcome {
    EventFree,
    Incidence,
    RestrictedMean,
    TimeLost,
}
