//! Restricted mean survival time and restricted mean time lost in two groups,
//! with their difference and ratios, as `survRM2::rmst2` gives them without
//! covariates.
//!
//! # Algorithm
//!
//! Each group has a Kaplan-Meier curve $\hat S$. The estimand is its restricted
//! mean survival time up to the horizon $\tau$, the area under the curve, and
//! the restricted mean time lost is the area above it,
//!
//! $$
//! \mathrm{RMST} = \int_{t_0}^{\tau} \hat S(t) \thinspace dt, \qquad \mathrm{RMTL} = \int_{t_0}^{\tau} \bigl(1 - \hat S(t)\bigr) \thinspace dt = \tau - t_0 - \mathrm{RMST},
//! $$
//!
//! with $t_0$ the origin of the curve, which is 0 for times that are not
//! negative.
//!
//! The variance of the area is the one of [`GroupCurve::rmean`] \[1\]\[2\],
//!
//! $$
//! v = \sum_i A_i^2 \frac{d_i}{Y_i (Y_i - d_i)},
//! $$
//!
//! where $A_i$ is the area under the curve from the $i$-th event time to $\tau$,
//! $d_i$ the events and $Y_i$ the number at risk at that time. It is
//! the same for the time lost, whose confidence limits are $\tau - t_0$ less
//! those of the mean. The two groups are independent, so for group 1 against
//! group 0, with the variances $v_1$ and $v_0$,
//!
//! $$
//! \begin{aligned}
//! \text{difference} &= \mathrm{RMST}_ 1 - \mathrm{RMST}_ 0, & \mathrm{se} &= \sqrt{v_1 + v_0} \cr
//! \text{ratio} &= \mathrm{RMST}_ 1 / \mathrm{RMST}_ 0, & \mathrm{se}(\log) &= \sqrt{v_1 / \mathrm{RMST}_ 1^2 + v_0 / \mathrm{RMST}_ 0^2} \cr
//! \text{loss ratio} &= \mathrm{RMTL}_ 1 / \mathrm{RMTL}_ 0, & \mathrm{se}(\log) &= \sqrt{v_1 / \mathrm{RMTL}_ 1^2 + v_0 / \mathrm{RMTL}_ 0^2}
//! \end{aligned}
//! $$
//!
//! The limits of the difference are $\text{est} \pm z \thinspace \mathrm{se}$, those of a ratio are
//! $\exp(\log \text{est} \pm z \thinspace \mathrm{se})$, and the p-value of each is the two-sided normal one
//! for the estimate over its standard error, on the log scale for a ratio \[3\].
//! An undefined value is `None`: a ratio with a restricted mean or time lost of
//! zero in either group, and a p-value of $0 / 0$.
//!
//! # The horizon
//!
//! The horizon has no default. [`RmstHorizon::At`] is a horizon the caller
//! chooses, which is the question the analysis asks. [`RmstHorizon::Largest`] is the
//! rule of `rmst2` when it is given no `tau`: the largest horizon up to which
//! both curves are determined by the data. A curve is determined to its last
//! time, and beyond it only when every row at the last time has the event, so
//! that the curve is zero from there on. With $U$ that limit of each group and
//! $L$ the last time of each, the largest horizon is the smaller of the $U$ of the
//! two groups, and at most the larger of the two $L$. A horizon above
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
//!   that are not negative. With negative times the restricted means differ
//!   from those of `rmst2` and the times lost are the same.
//! - `rmst2` with `covariates` is [`Rmst::fit_adjusted`], see below. It takes the
//!   arm as an argument and the covariates as a matrix, and refuses
//!   case weights and delayed entry, which `rmst2` does not take.
//!
//! # Covariates
//!
//! [`Rmst::fit_adjusted`] fits the regression of the restricted mean on the arm
//! and covariates by inverse probability of censoring weighting \[4\]. With
//! $Y = \min(T, \tau)$, $D = 1$ for an event or when $Y = \tau$ and $0$ otherwise,
//! and $G$ the Kaplan-Meier estimate of the censoring distribution of the
//! subject's own arm, with the censorings at a time counted as if they came
//! after the events at it, so that $G(Y)$ includes them, the coefficients
//! solve
//!
//! $$
//! \sum_i \frac{D_i}{G(Y_i)} x_i \bigl( Y_i - g^{-1}(x_i^\top \beta) \bigr) = 0,
//! $$
//!
//! the sum running over subjects, with $x$ the intercept, the arm and the covariates. The link $g$ is the identity
//! for a difference, the log for a ratio of restricted means, where the
//! equation is that of the quasi-Poisson model, and the log again for a ratio of
//! restricted times lost, with $\tau - Y$ for $Y$. The covariance is $A^{-1} S A^{-1}$,
//! with $A$ the sum of $x_i x_i^\top$ over all subjects, times $\exp(x_i^\top \beta)$ for a log
//! link, and $S$ the sum over subjects of the products $\kappa_i \kappa_i^\top$ of
//!
//! $$
//! \begin{aligned}
//! \kappa_i &= s_i + (1 - D_i) \frac{q(Y_i)}{R(Y_i)} - \sum_{k : Y_k \le Y_i} (1 - D_k) \frac{q(Y_k)}{R(Y_k)^2}, \cr
//! s_i &= \frac{D_i}{G(Y_i)} x_i e_i, \qquad q(u) = \sum_{j : Y_j \ge u} s_j,
//! \end{aligned}
//! $$
//!
//! with $e_i$ the residual and $R(u)$ the number of subjects of the arm with
//! $Y \ge u$, and $q$ and the sum over $k$ taken within the arm of subject $i$. The third term is the effect of estimating $G$. The limits and the
//! p-value are Wald, $\exp$ of the limits for a ratio, and the p-value is the
//! normal one, $2 \Phi(-\lvert z \rvert)$, where `rmst2` forms $1 - \text{pchisq}(z^2, 1)$, which
//! is 0 below about $10^{-16}$ and cannot show a smaller one.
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

use core::fmt;

use epistat_core::role::Role;
use epistat_core::{
    CodeOrder, Contrast, Covariance, Estimate, Horizon, InputError, Interval, Level, Missing,
    Scale, Table,
};
use epistat_glm::{Family, Glm, Link};
use epistat_inference::sandwich::sandwich;
use epistat_linalg::design::{Design, Intercept, Terms};
use epistat_linalg::{Attempt, Mat, MatRef, weighted_gram};

use crate::bind::{self, Kept, Roles};
use crate::check::refuse_non_finite_matrix;
use crate::covariance;
use crate::error::{Error, Result};
use crate::metrics::censoring::CensoringKm;
use crate::surv::{Surv, SurvData};
use crate::survfit::{ConfType, GroupCurve, Survfit, by_strata};
use crate::timefix::TimeFix;

pub(crate) mod engine;
pub(crate) use engine::*;
use epistat_kernels::math;

/// The horizon $\tau$ of the restricted means, `tau` of `rmst2`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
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

epistat_core::spec! {
    /// Restricted mean survival time in two arms, R's
    /// `survRM2::rmst2(time, status, arm, tau, covariates)`: the outcome and
    /// the arm by column name, the horizon and the level.
    ///
    /// [`fit`](Self::fit) gives an [`Rmst2`]: the restricted mean and time
    /// lost of each arm and their [`Contrast`].
    /// [`fit_adjusted`](Self::fit_adjusted) gives the three regressions on
    /// the arm and [`terms`](Self::terms). The `_data` forms take bound
    /// data.
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_survival::{Rmst, Surv};
    ///
    /// let data = Table::builder()
    ///     .col("time", [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
    ///     .col("status", [1, 0, 1, 1, 0, 1, 1, 1])
    ///     .col("arm", ["a", "b", "a", "b", "a", "b", "a", "b"])
    ///     .build()?;
    /// let rmst = Rmst::new(Surv::right("time", "status"))
    ///     .treatment("arm")
    ///     .horizon(6.0)
    ///     .fit(&data)?;
    /// assert_eq!(rmst.tau(), 6.0);
    /// let _difference = rmst.contrast().difference;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct Rmst {
        required {
            /// The outcome: the exit time and the event status, right
            /// censored.
            surv / get_surv: Surv, r "time, status";
        }
        optional {
            /// The horizon: a time, or the largest the data determine, see
            /// [`RmstHorizon::Largest`].
            horizon / get_horizon: RmstHorizon as into = RmstHorizon::Largest, r "tau";
            /// The rule that makes times equal when they differ by rounding
            /// error; `survival::aeqSurv`'s by default.
            timefix / get_timefix: TimeFix = TimeFix::default(), r _;
            /// The level of the limits, `1 - alpha`.
            level / get_level: Level = Level::P95, r "alpha";
            /// What a null in a column a role reads does.
            missing / get_missing: Missing = Missing::Error, r _;
            /// The order in which the arms are numbered: the first is arm 0,
            /// the reference.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the arm, two levels. Required.
            treatment / get_treatment: String as into, r "arm";
            /// The event code to model, the rows with another code censored.
            /// Required when the event column has several codes.
            cause / get_cause: u32, r _;
            /// The covariates of [`fit_adjusted`](Self::fit_adjusted), built
            /// without an intercept.
            terms / get_terms: Terms as into, r "covariates";
        }
    }
}

impl Rmst {
    fn roles(&self) -> Roles<'_> {
        Roles {
            surv: Some(self.get_surv()),
            cause: self.get_cause().copied(),
            order: *self.get_code_order(),
            ..Roles::default()
        }
    }

    /// The restricted mean survival time and time lost of the two arms of
    /// `data`, and their difference and ratios, as `survRM2::rmst2` without
    /// covariates. See the [module documentation](self) for the formulas,
    /// the arms and the horizon.
    ///
    /// # Errors
    ///
    /// An input error for a role that is not set, a column that is
    /// missing, of the wrong kind or null, an arm of other than two levels,
    /// an arm with no row used, a status with several codes and no cause, a
    /// tie rule that fails, or a horizon that is not finite, is before the
    /// origin of the curves or is above the largest the data determine.
    pub fn fit(&self, data: &Table<'_>) -> Result<Rmst2> {
        let treatment = self
            .get_treatment()
            .ok_or(InputError::RoleNotSet { role: "treatment" })?;
        let roles = self.roles();
        let mut columns = roles.columns();
        columns.push(treatment);
        let kept = Kept::rows(data, &columns, *self.get_missing(), None)?;
        let table = kept.table(data);
        let bound = bind::bind(&roles, table, None)?;
        let arm = Role::new("treatment", treatment).code(table, *self.get_code_order())?;
        let label = |code: u32| {
            arm.label(code)
                .map_or_else(|| code.to_string(), |l| l.to_string())
        };
        estimate(&bound.data()?, arm.codes().values(), self, &label)
    }

    /// The restricted means on bound data, the engine of [`fit`](Self::fit):
    /// `arm` holds one code per row of `data`, two levels, the smaller code
    /// being arm 0. The specification's column names are not read.
    ///
    /// # Errors
    ///
    /// As [`fit`](Self::fit), and when `data` has a stratum column or `arm`
    /// another length than `data`.
    pub fn fit_data(&self, data: &SurvData<'_>, arm: &[u32]) -> Result<Rmst2> {
        estimate(data, arm, self, &|code: u32| code.to_string())
    }

    /// The three regressions of `rmst2` with covariates: the difference, the
    /// ratio of restricted means and the ratio of times lost, on the arm and
    /// the [`terms`](Self::terms), by inverse probability of censoring
    /// weighting. See [`fit_adjusted_data`](Self::fit_adjusted_data).
    ///
    /// # Errors
    ///
    /// As [`fit`](Self::fit), and as
    /// [`fit_adjusted_data`](Self::fit_adjusted_data).
    pub fn fit_adjusted(&self, data: &Table<'_>) -> Result<AdjustedRmst> {
        let treatment = self
            .get_treatment()
            .ok_or(InputError::RoleNotSet { role: "treatment" })?;
        let roles = self.roles();
        let mut columns = roles.columns();
        columns.push(treatment);
        if let Some(terms) = self.get_terms() {
            columns.extend(terms.columns());
        }
        let kept = Kept::rows(data, &columns, *self.get_missing(), None)?;
        let table = kept.table(data);
        let bound = bind::bind(&roles, table, None)?;
        let arm = Role::new("treatment", treatment).code(table, *self.get_code_order())?;
        let design = self
            .get_terms()
            .map(|terms| Design::build(terms, table, Intercept::Absorbed))
            .transpose()?;
        rmst2_adjusted(
            &bound.data()?,
            arm.codes().values(),
            design.as_ref().map(Design::x),
            self,
        )
    }

    /// The three regressions on bound data, the engine of
    /// [`fit_adjusted`](Self::fit_adjusted): `covariates` has one row per
    /// row of `data` and no intercept. The weighted fit uses
    /// `glm.control`'s defaults, $10^{-8}$ and 25 iterations, as `rmst2` does.
    ///
    /// # Errors
    ///
    /// As [`fit_data`](Self::fit_data), and when the data have case weights
    /// or delayed entry, `covariates` has the wrong number of rows or a value
    /// that is not finite, the design is rank deficient, or the fit does not
    /// converge.
    pub fn fit_adjusted_data(
        &self,
        data: &SurvData<'_>,
        arm: &[u32],
        covariates: Option<MatRef<'_, f64>>,
    ) -> Result<AdjustedRmst> {
        rmst2_adjusted(data, arm, covariates, self)
    }
}

/// The restricted mean survival time and time lost of one group.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct GroupRmst {
    pub(crate) group: String,
    pub(crate) n: usize,
    pub(crate) rmst: f64,
    pub(crate) se: Option<f64>,
    pub(crate) rmst_lower: Option<f64>,
    pub(crate) rmst_upper: Option<f64>,
    pub(crate) rmtl: f64,
    pub(crate) rmtl_lower: Option<f64>,
    pub(crate) rmtl_upper: Option<f64>,
    pub(crate) last_time: f64,
    pub(crate) ends_in_event: bool,
}

impl GroupRmst {
    /// The label of the arm.
    #[must_use]
    pub fn group(&self) -> &str {
        &self.group
    }

    /// The number of rows used in the group.
    #[must_use]
    pub const fn n(&self) -> usize {
        self.n
    }

    /// The restricted mean survival time.
    #[must_use]
    pub const fn rmst(&self) -> f64 {
        self.rmst
    }

    /// Its standard error, which is also that of the time lost, `None` where
    /// it is undefined.
    #[must_use]
    pub const fn se(&self) -> Option<f64> {
        self.se
    }

    /// The lower confidence limit of the restricted mean survival time.
    #[must_use]
    pub const fn rmst_lower(&self) -> Option<f64> {
        self.rmst_lower
    }

    /// The upper confidence limit of the restricted mean survival time.
    #[must_use]
    pub const fn rmst_upper(&self) -> Option<f64> {
        self.rmst_upper
    }

    /// The restricted mean time lost, the area above the curve from its
    /// origin to the horizon: `tau - rmst` when no time is negative.
    #[must_use]
    pub const fn rmtl(&self) -> f64 {
        self.rmtl
    }

    /// The lower confidence limit of the time lost.
    #[must_use]
    pub const fn rmtl_lower(&self) -> Option<f64> {
        self.rmtl_lower
    }

    /// The upper confidence limit of the time lost.
    #[must_use]
    pub const fn rmtl_upper(&self) -> Option<f64> {
        self.rmtl_upper
    }

    /// The last time of the group's curve.
    #[must_use]
    pub const fn last_time(&self) -> f64 {
        self.last_time
    }

    /// Whether every row at the last time has the event, so that the curve is
    /// determined beyond it.
    #[must_use]
    pub const fn ends_in_event(&self) -> bool {
        self.ends_in_event
    }
}

/// The restricted means of two arms and their contrast, as `rmst2` reports
/// them.
#[derive(Debug, Clone, PartialEq)]
pub struct Rmst2 {
    tau: f64,
    tau_largest: f64,
    group0: GroupRmst,
    group1: GroupRmst,
    contrast: Contrast,
    loss_ratio: Option<Estimate>,
    level: Level,
    n_rows: usize,
    n_used: usize,
}

impl Rmst2 {
    /// The horizon used.
    #[must_use]
    pub const fn tau(&self) -> f64 {
        self.tau
    }

    /// The largest horizon the data determine, see
    /// [`RmstHorizon::Largest`].
    #[must_use]
    pub const fn tau_largest(&self) -> f64 {
        self.tau_largest
    }

    /// The reference arm, the one numbered first.
    #[must_use]
    pub const fn group0(&self) -> &GroupRmst {
        &self.group0
    }

    /// The other arm.
    #[must_use]
    pub const fn group1(&self) -> &GroupRmst {
        &self.group1
    }

    /// The restricted means of arm 1 (`mean1`) and arm 0 (`mean0`), their
    /// difference `RMST1 - RMST0` and their ratio `RMST1 / RMST0` on the
    /// log scale, `None` where a mean is not positive.
    #[must_use]
    pub const fn contrast(&self) -> &Contrast {
        &self.contrast
    }

    /// The ratio of restricted mean times lost, `RMTL1 / RMTL0`, on the log
    /// scale, `None` where a time lost is not positive.
    #[must_use]
    pub const fn loss_ratio(&self) -> Option<&Estimate> {
        self.loss_ratio.as_ref()
    }

    /// The level of the limits.
    #[must_use]
    pub const fn level(&self) -> Level {
        self.level
    }

    /// The number of rows given.
    #[must_use]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// The number of rows of positive weight, which are the rows used.
    #[must_use]
    pub const fn n_used(&self) -> usize {
        self.n_used
    }
}

impl fmt::Display for Rmst2 {
    /// The horizon, then the contrast and the ratio of times lost.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "Restricted mean survival time up to {}, {} against {}",
            self.tau, self.group1.group, self.group0.group
        )?;
        match f.precision() {
            Some(d) => write!(f, "{:.d$}", self.contrast)?,
            None => write!(f, "{}", self.contrast)?,
        }
        match &self.loss_ratio {
            Some(ratio) => write!(f, "\nloss ratio: {ratio}"),
            None => write!(f, "\nloss ratio: undefined"),
        }
    }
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
fn horizon(data: &SurvData<'_>, opts: &Rmst) -> Result<(GroupCurve, GroupCurve, f64, f64)> {
    let fit = by_strata(
        data,
        &Survfit::engine()
            .timefix(*opts.get_timefix())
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
    let tau = match *opts.get_horizon() {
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

fn group_rmst(
    curve: &GroupCurve,
    tau: f64,
    z: f64,
    label: &dyn Fn(u32) -> String,
) -> Result<GroupRmst> {
    let r = crate::survfit::restricted_mean(curve, tau)?;
    let half = r.se.map(|se| z * se);
    // The time lost is counted from the origin of the curve, as the mean is.
    let span = tau - curve.origin;
    let rmtl = span - r.mean;
    Ok(GroupRmst {
        group: label(curve.group),
        n: curve.n,
        rmst: r.mean,
        se: r.se,
        rmst_lower: half.map(|half| r.mean - half),
        rmst_upper: half.map(|half| r.mean + half),
        rmtl,
        rmtl_lower: half.map(|half| span - (r.mean + half)),
        rmtl_upper: half.map(|half| span - (r.mean - half)),
        last_time: curve.time[curve.time.len() - 1],
        ends_in_event: ends_in_event(curve),
    })
}

/// The estimate of `centre`, on the scale the limits are formed on, with
/// standard error `se`: `exp(centre)` on the log scale when `exponentiate`
/// is set, with the standard error of the logarithm. `None` when the centre
/// is undefined; an undefined standard error leaves the limits and p-value
/// undefined.
pub(crate) fn contrast(
    centre: f64,
    se: f64,
    z: f64,
    exponentiate: bool,
    level: Level,
) -> Option<Estimate> {
    let map = |v: f64| if exponentiate { math::exp(v) } else { v };
    let defined = |v: f64| Some(v).filter(|v| !v.is_nan());
    let estimate = defined(map(centre))?;
    let statistic = centre / se;
    let p_value = if statistic.is_nan() {
        None
    } else {
        Some(epistat_stats::dist::normal::two_sided_p(statistic))
    };
    let interval = Interval::new(
        defined(map(centre - z * se)),
        defined(map(centre + z * se)),
        level,
    );
    Some(
        Estimate::point(estimate)
            .with_se(defined(se))
            .with_interval(Some(interval))
            .with_p_value(p_value)
            .with_scale(if exponentiate {
                Scale::Log
            } else {
                Scale::Identity
            }),
    )
}

/// The restricted mean of an arm as an estimate with its limits.
fn mean_estimate(group: &GroupRmst, level: Level) -> Estimate {
    Estimate::point(group.rmst)
        .with_se(group.se)
        .with_interval(Some(Interval::new(
            group.rmst_lower,
            group.rmst_upper,
            level,
        )))
}

/// The restricted mean survival time and time lost of two arms, and their
/// contrast, the engine of [`Rmst::fit`].
fn estimate(
    data: &SurvData<'_>,
    arm: &[u32],
    opts: &Rmst,
    label: &dyn Fn(u32) -> String,
) -> Result<Rmst2> {
    let data = &with_arm(data, arm)?;
    let (curve0, curve1, tau, tau_largest) = horizon(data, opts)?;
    let (curve0, curve1) = (&curve0, &curve1);
    let level = *opts.get_level();
    let z = epistat_stats::dist::normal::quantile(level.upper_probability());
    let group0 = group_rmst(curve0, tau, z, label)?;
    let group1 = group_rmst(curve1, tau, z, label)?;
    // An undefined standard error enters as NaN, which leaves every part of
    // a contrast that depends on it undefined.
    let square = |se: Option<f64>| se.map_or(f64::NAN, |se| se * se);
    let (v0, v1) = (square(group0.se), square(group1.se));

    let difference = {
        let estimate = group1.rmst - group0.rmst;
        let se = (v1 + v0).sqrt();
        contrast(estimate, se, z, false, level).unwrap_or_else(|| Estimate::point(estimate))
    };
    let log_ratio = |a: f64, b: f64| {
        if a > 0.0 && b > 0.0 {
            let se = (v1 / (a * a) + v0 / (b * b)).sqrt();
            contrast(math::ln(a / b), se, z, true, level)
        } else {
            None
        }
    };
    let ratio = log_ratio(group1.rmst, group0.rmst);
    let loss_ratio = log_ratio(group1.rmtl, group0.rmtl);
    Ok(Rmst2 {
        tau,
        tau_largest,
        contrast: Contrast::new(
            mean_estimate(&group1, level),
            mean_estimate(&group0, level),
            difference,
            ratio,
        ),
        group0,
        group1,
        loss_ratio,
        level,
        n_rows: data.n_rows(),
        n_used: data.n_used(),
    })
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
    pub(crate) effect: RmstEffect,
    pub(crate) tau: f64,
    pub(crate) tau_largest: f64,
    pub(crate) coefficients: Vec<f64>,
    pub(crate) se: Vec<Option<f64>>,
    pub(crate) covariance: Covariance,
    pub(crate) z: Vec<Option<f64>>,
    pub(crate) p_value: Vec<Option<f64>>,
    pub(crate) ratio: Option<Vec<f64>>,
    pub(crate) lower: Vec<Option<f64>>,
    pub(crate) upper: Vec<Option<f64>>,
    pub(crate) level: Level,
    pub(crate) n_used: usize,
    pub(crate) n_rows: usize,
    /// The convergence of the weighted fit, which a fit that did not
    /// converge never reaches.
    pub(crate) diagnostics: epistat_core::Diagnostics,
}

impl RmstRegression {
    /// The estimated coefficients, on the scale of the linear predictor.
    #[must_use]
    pub fn estimates(&self) -> &[f64] {
        &self.coefficients
    }

    /// `exp(coefficient)` for a ratio, `None` for a difference.
    #[must_use]
    pub fn ratios(&self) -> Option<&[f64]> {
        self.ratio.as_deref()
    }

    /// The effect modelled.
    #[must_use]
    pub const fn effect(&self) -> RmstEffect {
        self.effect
    }

    /// The horizon used.
    #[must_use]
    pub const fn tau(&self) -> f64 {
        self.tau
    }

    /// The largest horizon the data determine, see [`RmstHorizon::Largest`].
    #[must_use]
    pub const fn tau_largest(&self) -> f64 {
        self.tau_largest
    }

    /// Their standard errors.
    #[must_use]
    pub fn se(&self) -> &[Option<f64>] {
        &self.se
    }

    /// The covariance matrix, $p$ by $p$.
    #[must_use]
    pub const fn covariance(&self) -> &Covariance {
        &self.covariance
    }

    /// `coefficient / se`.
    #[must_use]
    pub fn z(&self) -> &[Option<f64>] {
        &self.z
    }

    /// The two-sided normal p-value of each coefficient.
    #[must_use]
    pub fn p_value(&self) -> &[Option<f64>] {
        &self.p_value
    }

    /// The lower limit, on the scale of the ratio for a ratio and of the
    /// coefficient for a difference.
    #[must_use]
    pub fn lower(&self) -> &[Option<f64>] {
        &self.lower
    }

    /// The upper limit, on the same scale.
    #[must_use]
    pub fn upper(&self) -> &[Option<f64>] {
        &self.upper
    }

    /// The number of rows used.
    #[must_use]
    pub const fn n_used(&self) -> usize {
        self.n_used
    }

    /// The number of rows given.
    #[must_use]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }
}

/// The three effects of `rmst2` with covariates.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct AdjustedRmst {
    pub(crate) difference: RmstRegression,
    pub(crate) ratio: RmstRegression,
    pub(crate) loss_ratio: RmstRegression,
}

impl AdjustedRmst {
    /// The difference of restricted mean survival times.
    #[must_use]
    pub const fn difference(&self) -> &RmstRegression {
        &self.difference
    }

    /// The ratio of restricted mean survival times.
    #[must_use]
    pub const fn ratio(&self) -> &RmstRegression {
        &self.ratio
    }

    /// The ratio of restricted mean times lost.
    #[must_use]
    pub const fn loss_ratio(&self) -> &RmstRegression {
        &self.loss_ratio
    }
}
