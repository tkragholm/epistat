//! Flexible parametric survival models of Royston and Parmar: a model for the
//! survivor function whose baseline is a restricted cubic spline in log time on
//! the scale of the log cumulative hazard, the log cumulative odds or the
//! probit, as `flexsurv::flexsurvspline` and `rstpm2::stpm2`.
//!
//! # The model
//!
//! With $u = \log t$, a spline $s(u)$ and a linear predictor $x^\top\beta$, the model
//! is $g(S(t \mid x)) = \eta(t \mid x)$ with
//!
//! $$
//! \begin{aligned}
//! \eta(t \mid x) &= s(u) + x^\top\beta + \sum_j x_j s_j(u), \cr
//! s(u) &= \gamma_0 + \gamma_1 u + \sum_{m=1}^{k-2} \gamma_{m+1} v_m(u),
//! \end{aligned}
//! $$
//!
//! and one of three links, with the first giving proportional hazards, the
//! second proportional odds and the third a probit scale:
//!
//! $$
//! \begin{aligned}
//! \text{Hazard} &: S = \exp(-\exp(\eta)), \qquad g(S) = \log(-\log S) \cr
//! \text{Odds} &: S = \frac{1}{1 + \exp(\eta)}, \qquad g(S) = \log\frac{1 - S}{S} \cr
//! \text{Probit} &: S = \Phi(-\eta), \qquad g(S) = -\Phi^{-1}(S)
//! \end{aligned}
//! $$
//!
//! for `FlexparScale::Hazard`, `FlexparScale::Odds` and `FlexparScale::Probit`.
//! The estimand is the survivor function $S(t \mid x)$ and the coefficients
//! $\beta$, and the hazard ratio $\exp(\beta_j + s_j(u))$ on the hazard scale.
//! The $v_m$ are the nonlinear functions of Harrell's restricted cubic spline on $k$
//! knots, so $s$ is linear beyond the boundary knots. The baseline has
//! $\text{df} = k - 1$ degrees of freedom besides its intercept. The knots are, as in
//! `stpm2` and `flexsurvspline`, the smallest and largest log event time and the
//! $\text{df} - 1$ type 7 quantiles of the log event times between them, at
//! $j / \text{df}$. Time-varying effects are the terms $x_j s_j(u)$, where $s_j$ is a
//! spline without an intercept of its own degrees of freedom, with knots placed
//! in the same way, so that $\beta_j + s_j(u)$ is the effect of $x_j$ at time $t$.
//! Under `FlexparScale::Hazard` the ratio of hazards for a unit change of $x_j$ is
//! $\exp(\beta_j + s_j(u))$. The functions of the baseline and of the
//! time-varying splines differ between packages, and so do their coefficients.
//! The spaces they span are the same for the same knots, so the coefficients
//! of the covariates, the curves and the log likelihood do not depend on the
//! basis.
//!
//! # Likelihood
//!
//! The hazard is $h(t \mid x) = m(\eta)\thinspace \eta^{\prime}(u) / t$, where $\eta^{\prime}(u) = w^\top\theta$ is
//! the derivative of the linear predictor in $u$ and $m = H^{\prime}$ for the
//! cumulative hazard $H(\eta) = -\log S$ (see the table in the private module
//! `link`): $e^\eta$, $1 / (1 + e^{-\eta})$ and the inverse Mills ratio
//! $\phi(\eta) / \Phi(-\eta)$. The coefficients are fitted by maximum likelihood. A row with entry $t_0$, exit $t$, status $d$ and
//! weight $c$ contributes
//!
//! $$
//! c \Bigl[ d \bigl( \log m(\eta) + \log \eta^{\prime}(u) - \log t \bigr) - H(\eta) + H(\eta_0) \Bigr],
//! $$
//!
//! with the last term only for $t_0 > 0$, where $\eta_0$ is the linear predictor
//! at $t_0$. The term $-\log t$ is the Jacobian of the log time, so this is the
//! likelihood of the density of $t$, as `survreg`, `flexsurv` and `stpm2` give
//! it. For $\text{df} = 1$ the three scales are the Weibull, the log-logistic and the
//! log-normal distributions with $\gamma_1 = 1 / \sigma$, and the fit is `survreg`'s. Without delayed entry
//! each term is concave in $\theta$ where $\eta^{\prime}(u) > 0$. Delayed entry adds the
//! convex term $H(\eta_0)$, so the information may fail to be positive definite
//! away from the maximum. A row of weight 0 contributes nothing and does not
//! count.
//!
//! The model is defined where $\eta^{\prime}(u) > 0$ at every event time. The fit never
//! leaves that set, but the fitted curve may still decrease between event
//! times or beyond the data. [`FlexParFit::monotone_on_data`] says whether
//! $\eta^{\prime}(u) > 0$ at every event time and on a grid in time of 101 points
//! between the boundary knots for up to 200 rows spread through the data, and
//! [`predict`](crate::engine::flexpar::predict) refuses to give survival curves of a fit where it is false
//! unless [`FlexparPredictOptions::allow_non_monotone`](crate::engine::flexpar::FlexparPredictOptions::allow_non_monotone) is set.
//!
//! # Excess hazard
//!
//! With an expected hazard [`bhazard`](Flexpar::bhazard) the model is for the excess hazard of
//! Nelson et al. (2007): the observed hazard is $h^\ast(t) + h_E(t \mid x)$, with $h^\ast$
//! the expected hazard of the reference population, given for each row at its
//! exit time, and $h_E = e^\eta \eta^{\prime}(u) / t$ the hazard of the model on the
//! hazard scale. The expected survival does not depend on the parameters, so
//! a row contributes
//!
//! $$
//! c \Bigl[ d \log\bigl( h^\ast(t) + h_E(t) \bigr) - H_E(t) + H_E(t_0) \Bigr],
//! $$
//!
//! with $H_E = e^\eta$. The score of the event term is $r$ times that of
//! $\log h_E$, with $r = h_E / (h^\ast + h_E)$, and its information is
//!
//! $$
//! -r\thinspace (\log h_E)^{\prime\prime} - r (1 - r)\thinspace (\log h_E)^{\prime} \bigl((\log h_E)^{\prime}\bigr)^\top,
//! $$
//!
//! which has a cross term
//! between the two parts of the gradient. It is not positive definite
//! everywhere, and the Newton step handles that as in the ordinary model. The
//! fitted $S(t \mid x) = \exp(-H_E)$ is the net survival, and [`predict`](crate::engine::flexpar::predict) gives it
//! with its limits. With $h^\ast = 0$ the likelihood is the ordinary one.
//!
//! # Algorithm
//!
//! Newton's method with the analytic score and observed information
//! ([`Flexpar::fit`]), starting from the baseline spline fitted by weighted least squares
//! to the transformed Nelson-Aalen estimate (a straight line in $\log t$
//! where that fit has $\eta^{\prime}(u) \le 0$ at an event). A step that does not raise the
//! log likelihood or leaves the set where $\eta^{\prime}(u) > 0$ at every event is
//! halved up to 40 times. Where the information is not positive definite the
//! step solves the information plus a ridge from the ladder $10^{-8}, 10^{-7}, \dots$
//! times its largest diagonal element, and a fit that has not converged in
//! `max_iterations` goes to BFGS of [`epistat_optim`] from its last point and
//! then to Newton again. Convergence is declared when the Newton decrement
//! $s^\top I^{-1} s$, with $s$ the score and $I$ the information, is at most
//! $\text{tolerance}\cdot(1 + \lvert \ell \rvert)$ for the log likelihood $\ell$, with no ridge, and the
//! decrement is twice the distance of the log likelihood from its maximum to
//! second order. The covariance is the inverse of the observed information at the
//! estimate. With a cluster in the data the robust covariance is $V M V$ with
//! $V$ the model-based covariance and the meat $M$ the sum over clusters of the outer product of the cluster's
//! summed scores, without a small-sample factor.
//!
//! A covariate that is constant or a linear combination of the columns before
//! it is aliased: its coefficient is `None`, and it is left out of the fit.
//! The aliased columns are found from the weighted correlation matrix of the
//! varying columns by the $L D L^\top$ factorisation with a tolerance of $10^{-10}$.
//!
//! # Predictions
//!
//! [`predict`](crate::engine::flexpar::predict) gives, for each row of covariates and each time, the survivor
//! function, the cumulative hazard or the hazard, and [`contrast`](crate::engine::flexpar::contrast) gives the
//! hazard ratio and the difference of two rows of the survivor function or of the
//! hazard. Variances are by the delta method from the model-based or
//! the robust covariance. Limits are normal on the log scale for the cumulative
//! hazard, the hazard and the hazard ratio, and on the scale $\log(-\log S)$ for the
//! survivor function, which keeps them in $[0, 1]$ and is the interval of
//! `rstpm2`. On the hazard scale $\log H$ is the linear predictor itself. The limits
//! of a difference are normal on its own scale. Times are those of the follow-up, so that a time below the
//! first knot or above the last is extrapolated linearly in $\log t$ on the
//! scale of $\eta$. The covariates of a prediction have the columns of `x`
//! of the fit. An offset is not part of a prediction.
//!
//! # Scale
//!
//! Each iteration is one pass over the rows in fixed blocks of 1024, each
//! block summed on its own and the blocks added in order, so that the result does
//! not depend on the number of threads. The work is $O(n q^2)$ with $q$ the
//! number of parameters, and the design rows are recomputed in every pass, so
//! the memory is $O(q^2)$ besides the data.
//!
//! # References
//!
//! 1. Royston P, Parmar MKB. Flexible parametric proportional-hazards and
//!    proportional-odds models for censored survival data, with application to
//!    prognostic modelling and estimation of treatment effects. Stat Med.
//!    2002;21(15):2175-97.
//! 2. Royston P, Lambert PC. Flexible Parametric Survival Analysis Using Stata:
//!    Beyond the Cox Model. College Station: Stata Press; 2011.
//! 3. Lambert PC, Royston P. Further development of flexible parametric models
//!    for survival analysis. Stata J. 2009;9(2):265-90.
//! 4. Jackson CH. flexsurv: a platform for parametric survival modeling in R.
//!    J Stat Softw. 2016;70(8):1-33.
//! 5. Harrell FE Jr. Regression Modeling Strategies. 2nd ed. Cham: Springer;
//!    2015. Section 2.4.4.
//! 6. Nelson CP, Lambert PC, Squire IB, Jones DR. Flexible parametric models
//!    for relative survival, with application in coronary heart disease. Stat
//!    Med. 2007;26(30):5486-98.

mod design;
mod link;
mod model;
pub(crate) mod predict;
mod start;

use std::collections::HashSet;

use epistat_core::role::{Role, Weights};
use epistat_core::{
    CodeOrder, Covariance, Diagnostics, Estimator, FitError, FitPolicy, InputError, Level, Missing,
    Table, WeightKind, check,
};
use epistat_inference::sandwich::sandwich_with_inverse;
use epistat_linalg::design::Terms;
use epistat_linalg::{Mat, MatRef, row_scaled_gram};

use self::design::{Design, Spline, TvcTerm};
use self::model::{Block, Model, maximise};
use crate::bind::{self, Roles};
use crate::check::refuse_non_finite_matrix;
use crate::covariance;
use crate::error::{Error, Result};
use crate::fitted::{Naming, TableBasis};
use crate::ldl;
use crate::surv::{Surv, SurvData};

pub use self::predict::{FlexparContrast, FlexparPredictType, FlexparPrediction};
use epistat_kernels::math;

/// The scale on which the survivor function is linear in the covariates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum FlexparScale {
    /// The log cumulative hazard $\log(-\log S)$: proportional hazards.
    Hazard,
    /// The log cumulative odds $\log\bigl((1 - S) / S\bigr)$: proportional odds.
    Odds,
    /// The probit $-\Phi^{-1}(S)$.
    Probit,
}

/// A covariate whose effect changes with time: the coefficient named
/// `coefficient` times a spline in $\log t$ of `df` degrees of freedom without
/// an intercept.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct TimeVarying {
    /// The name of the coefficient, as the design names it (`age`,
    /// `sex[M]`), or `x0, x1, ..` for a design given to
    /// [`Flexpar::fit_data`].
    pub coefficient: String,
    /// The degrees of freedom of the spline, at least 1. One is a linear
    /// function of $\log t$.
    pub df: usize,
}

impl TimeVarying {
    /// The coefficient named `coefficient` with a spline of `df` degrees of
    /// freedom.
    #[must_use]
    pub fn new(coefficient: impl Into<String>, df: usize) -> Self {
        Self {
            coefficient: coefficient.into(),
            df,
        }
    }
}

epistat_core::spec! {
    /// A flexible parametric survival model of Royston and Parmar,
    /// `rstpm2::stpm2` and `flexsurv::flexsurvspline`: the outcome, the
    /// terms, the clusters, weights, offset and expected hazard by column
    /// name, the scale, the spline and the controls of the fit.
    ///
    /// [`fit`](Self::fit) reads the roles from a [`Table`] and builds the
    /// design from [`terms`](Self::terms) without an intercept, which the
    /// baseline spline has. A fit that did not converge is refused with the
    /// fit inside the error, and one that diverges, a coefficient above 30
    /// in absolute value, as separation, unless [`policy`](Self::policy)
    /// accepts them.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Flexpar {
        required {
            /// The outcome: the exit time, the entry time for left
            /// truncation, and the event status, one code.
            surv / get_surv: Surv, r "formula";
        }
        optional {
            /// The covariates, built into the design without an intercept.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// The scale of the model.
            scale / get_scale: FlexparScale = FlexparScale::Hazard, r "scale";
            /// The degrees of freedom of the baseline spline besides its
            /// intercept, at least 1.
            df / get_df: usize = 3, r "df";
            /// The time-varying effects.
            tvc / get_tvc: Vec<TimeVarying> as list = Vec::new(), r "tvc";
            /// Convergence is declared when the Newton decrement is at most
            /// `tolerance (1 + |log likelihood|)`.
            tolerance / get_tolerance: f64 = 1e-12, r _;
            /// The most Newton iterations in one run of the method.
            max_iterations / get_max_iterations: usize = 50, r _;
            /// What the fit accepts of a result it flags.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The level of every interval the fit reports.
            level / get_level: Level = Level::P95, r _;
            /// What a null in a column a role or term reads does.
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// The order in which the cluster and id roles number their
            /// labels.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The knots of the baseline on the $\log t$ scale, boundary knots
            /// included and `df + 1` in all. Unset, the smallest and largest
            /// log event time and the quantiles between them.
            knots / get_knots: Vec<f64> as into, r "knots";
            /// The column of the clusters of the robust variance, which it
            /// makes the default of the coefficient table.
            cluster / get_cluster: String as into, r "cluster";
            /// The column of the person of each row, which a scale other
            /// than the hazard needs to refuse split follow-up.
            id / get_id: String as into, r _;
            /// The column of the case weights and what they mean. Sampling
            /// weights need a cluster role.
            weights / get_weights: Weights as into, r "weights";
            /// The column of the offset, added to the linear predictor.
            offset / get_offset: String as into, r "offset";
            /// The column of the expected hazard of the reference population
            /// at each row's exit time, for an excess hazard model on the
            /// hazard scale.
            bhazard / get_bhazard: String as into, r "bhazard";
            /// The event code to model, the rows with another code censored,
            /// as R's `Surv(time, status == cause)`. Required when the event
            /// column has several codes; with one code it may be left unset.
            cause / get_cause: u32, r _;
        }
    }
}

impl Flexpar {
    fn roles(&self) -> Roles<'_> {
        Roles {
            surv: Some(self.get_surv()),
            cause: self.get_cause().copied(),
            weights: self.get_weights(),
            offset: self.get_offset().map(String::as_str),
            cluster: self.get_cluster().map(String::as_str),
            id: self.get_id().map(String::as_str),
            order: *self.get_code_order(),
            terms: Some(self.get_terms()),
            ..Roles::default()
        }
    }

    /// Fits the model to `data`, with the coefficients named by the design.
    /// See the [module documentation](self) for the method.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when it did not converge or
    /// diverges, unless the [`policy`](Self::policy) accepts it.
    /// [`FitError::Failed`] for a role that is not set, a column that is
    /// missing, of the wrong kind or null, a design that cannot be built, a
    /// time-varying effect of a coefficient the design does not have, and
    /// the errors of [`fit_data`](Self::fit_data).
    pub fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<FlexParFit, FitError<FlexParFit, Error>> {
        self.fit_counted(data, None)
    }

    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> core::result::Result<FlexParFit, FitError<FlexParFit, Error>> {
        let roles = self.roles();
        let bhazard = self.get_bhazard().map(String::as_str);
        let mut columns = roles.columns();
        columns.extend(bhazard);
        let kept = bind::Kept::rows(data, &columns, *self.get_missing(), counts)?;
        let table = kept.table(data);
        let expected = bhazard
            .map(|name| Role::new("bhazard", name).numeric(table))
            .transpose()
            .map_err(Error::from)?;
        let bound = bind::bind(&roles, table, kept.counts(counts))?;
        let design = bound
            .design()
            .ok_or_else(|| Error::internal("a flexpar specification has terms"))?;
        let surv = bound.data()?;
        if bound.weight_kind() == WeightKind::Sampling && surv.cluster().is_none() {
            return Err(sampling_without_cluster().into());
        }
        let result = self.fit_named(
            &surv,
            design.x(),
            expected.as_ref().map(epistat_core::Col::values),
            Naming::of(design),
        );
        bind::finish(result, |mut fit| {
            fit.basis = Some(Box::new(TableBasis {
                coding: design.coding().clone(),
                offset: self.get_offset().cloned(),
                strata: None,
                unit: self.get_surv().get_unit(),
            }));
            kept.record(&mut fit.diagnostics);
            Ok(fit)
        })
    }

    /// Fits the model to the design `x` on `data`, the engine of
    /// [`fit`](Self::fit). `x` has one column for each covariate and no
    /// intercept, since the baseline has its own; the coefficients are
    /// named `x0, x1, ..`. `bhazard` is the expected hazard of the
    /// reference population at the exit time of each row, for an excess
    /// hazard model, or `None` for an ordinary model. The specification's
    /// roles, terms and cause are not read: `data` holds one event code.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] as for [`fit`](Self::fit). [`FitError::Failed`]
    /// with an input error for inputs of other lengths, a covariate that is
    /// not finite, an event code above 1, a time of a used row that is not
    /// positive, a time-varying effect of a coefficient that is not there
    /// or is aliased, knots that are not increasing (which is what ties among
    /// the event times do to the quantiles), no events or fewer events than
    /// parameters, a start value that makes the model undefined, a subject
    /// with several rows under a scale other than the hazard, and sampling
    /// weights without clusters.
    pub fn fit_data(
        &self,
        data: &SurvData<'_>,
        x: MatRef<'_, f64>,
        bhazard: Option<&[f64]>,
    ) -> core::result::Result<FlexParFit, FitError<FlexParFit, Error>> {
        if data.weight_kind() == WeightKind::Sampling && data.cluster().is_none() {
            return Err(sampling_without_cluster().into());
        }
        self.fit_named(data, x, bhazard, Naming::default())
    }

    fn fit_named(
        &self,
        data: &SurvData<'_>,
        x: MatRef<'_, f64>,
        bhazard: Option<&[f64]>,
        naming: Naming,
    ) -> core::result::Result<FlexParFit, FitError<FlexParFit, Error>> {
        let names = naming.names(x.ncols());
        let mut fit = fit(data, x, bhazard, self, &names)?;
        fit.sampling = data.weight_kind() == WeightKind::Sampling;
        fit.naming = naming;
        fit.level = *self.get_level();
        bind::settle(fit, |fit| &mut fit.diagnostics, *self.get_policy())
    }
}

fn sampling_without_cluster() -> Error {
    Error::missing(
        "cluster: sampling weights have no model-based variance, so the robust one needs a \
         cluster column, one code per person for one row per person",
    )
}

impl Estimator for Flexpar {
    type Fit = FlexParFit;
    type Error = Error;

    fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<FlexParFit, FitError<FlexParFit, Error>> {
        Self::fit(self, data)
    }

    /// The fit with the resample counts as frequency weights.
    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> core::result::Result<FlexParFit, FitError<FlexParFit, Error>> {
        self.fit_counted(data, Some(counts))
    }
}

/// A time-varying term of a fit with the knots of its spline.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct TimeVaryingFit {
    pub(crate) column: usize,
    pub(crate) knots: Vec<f64>,
    pub(crate) coefficients: Vec<f64>,
}

impl TimeVaryingFit {
    /// The column of the covariate matrix.
    #[must_use]
    pub const fn column(&self) -> usize {
        self.column
    }

    /// The knots of the spline on the $\log t$ scale, boundary knots included.
    #[must_use]
    pub fn knots(&self) -> &[f64] {
        &self.knots
    }

    /// The coefficients of the spline functions.
    #[must_use]
    pub fn estimates(&self) -> &[f64] {
        &self.coefficients
    }
}

/// A fitted model.
///
/// The parameters are ordered as `gamma` (the intercept and the `df` baseline
/// coefficients), then `beta`, then the coefficients of each time-varying term
/// in turn. The covariances are square matrices of that dimension, with
/// `None` in the rows and columns of aliased covariates.
#[derive(Clone, Debug)]
#[non_exhaustive]
#[expect(
    clippy::struct_excessive_bools,
    reason = "four independent diagnostics of the fit, each a yes or no"
)]
pub struct FlexParFit {
    pub(crate) gamma: Vec<f64>,
    pub(crate) beta: Vec<Option<f64>>,
    pub(crate) tvc_coefficients: Vec<Vec<f64>>,
    pub(crate) tvc: Vec<TimeVaryingFit>,
    pub(crate) covariance: Option<Covariance>,
    pub(crate) robust_covariance: Option<Covariance>,
    pub(crate) log_likelihood: f64,
    pub(crate) null_log_likelihood: Option<f64>,
    pub(crate) knots: Vec<f64>,
    pub(crate) scale: FlexparScale,
    pub(crate) after_bfgs: bool,
    pub(crate) diverging: bool,
    pub(crate) monotone_on_data: bool,
    pub(crate) n_rows: usize,
    pub(crate) n_events: f64,
    design: Design,
    theta: Vec<f64>,
    pub(crate) sampling: bool,
    pub(crate) naming: Naming,
    pub(crate) level: Level,
    /// The convergence of the Newton iterations, with those after a BFGS
    /// run, and a diverging fit as separation.
    pub(crate) diagnostics: Diagnostics,
    /// What a fit made from a table keeps to predict for new rows.
    pub(crate) basis: Option<Box<TableBasis>>,
}

impl FlexParFit {
    /// The intercept and the baseline spline coefficients, `df + 1` values.
    #[must_use]
    pub fn gamma(&self) -> &[f64] {
        &self.gamma
    }

    /// The coefficient of each column of `x`, `None` for an aliased column.
    #[must_use]
    pub fn beta(&self) -> &[Option<f64>] {
        &self.beta
    }

    /// The coefficients of each time-varying term.
    #[must_use]
    pub fn tvc_coefficients(&self) -> &[Vec<f64>] {
        &self.tvc_coefficients
    }

    /// The time-varying terms with their knots.
    #[must_use]
    pub fn tvc(&self) -> &[TimeVaryingFit] {
        &self.tvc
    }

    /// The inverse of the observed information, or `None` where it is not
    /// positive definite.
    #[must_use]
    pub const fn covariance(&self) -> Option<&Covariance> {
        self.covariance.as_ref()
    }

    /// The cluster-robust covariance, with clusters in the data and a
    /// positive definite information.
    #[must_use]
    pub const fn robust_covariance(&self) -> Option<&Covariance> {
        self.robust_covariance.as_ref()
    }

    /// The log likelihood at the estimate.
    #[must_use]
    pub const fn log_likelihood(&self) -> f64 {
        self.log_likelihood
    }

    /// The log likelihood of the model without covariates and time-varying
    /// terms, `None` with an offset or when that model does not converge.
    #[must_use]
    pub const fn null_log_likelihood(&self) -> Option<f64> {
        self.null_log_likelihood
    }

    /// The knots of the baseline spline on the $\log t$ scale.
    #[must_use]
    pub fn knots(&self) -> &[f64] {
        &self.knots
    }

    /// The scale of the model.
    #[must_use]
    pub const fn scale(&self) -> FlexparScale {
        self.scale
    }

    /// Whether Newton's method stopped without converging and the estimate
    /// is that of Newton's method again from the minimum BFGS found.
    #[must_use]
    pub const fn after_bfgs(&self) -> bool {
        self.after_bfgs
    }

    /// Not converged with a coefficient above 30 in absolute value, which is
    /// what a covariate that separates the outcomes does to a fit.
    #[must_use]
    pub const fn diverging(&self) -> bool {
        self.diverging
    }

    /// Whether the derivative of the linear predictor in log time is positive
    /// at every event time and on the grid described in the module
    /// documentation.
    #[must_use]
    pub const fn monotone_on_data(&self) -> bool {
        self.monotone_on_data
    }

    /// The number of rows of positive weight.
    #[must_use]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// The sum of the weights of the events.
    #[must_use]
    pub const fn n_events(&self) -> f64 {
        self.n_events
    }
}

impl FlexParFit {
    /// The number of columns of the covariate matrix.
    #[must_use]
    pub fn n_covariates(&self) -> usize {
        self.design.n_columns
    }

    /// The side of the covariance matrices.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.gamma.len()
            + self.design.n_columns
            + self.tvc_coefficients.iter().map(Vec::len).sum::<usize>()
    }

    /// The position in the full parameter vector, aliased ones included, of
    /// the estimated parameter `k`.
    /// The position of the coefficient of covariate `column` in the covariance
    /// matrices, `None` if it is aliased.
    ///
    /// # Errors
    ///
    /// An input error for a `column` not below [`Self::n_covariates`].
    pub fn beta_index(&self, column: usize) -> Result<Option<usize>> {
        let Some(beta) = self.beta.get(column).copied() else {
            return Err(Error::out_of_range(format!(
                "column {column} is not below the {} covariates of the fit",
                self.beta.len()
            )));
        };
        Ok(beta.map(|_| self.gamma.len() + column))
    }

    fn full_index(&self, k: usize) -> usize {
        let xs = self.design.x_start();
        let kept = self.design.kept.len();
        if k < xs {
            k
        } else if k < xs + kept {
            xs + self.design.kept[k - xs]
        } else {
            xs + self.design.n_columns + (k - xs - kept)
        }
    }
}

fn check_inputs(
    data: &SurvData<'_>,
    x: MatRef<'_, f64>,
    bhazard: Option<&[f64]>,
    opts: &Flexpar,
) -> Result<()> {
    let n = data.n_rows();
    if x.nrows() != n {
        if x.nrows() == 0 {
            return Err(Error::from(InputError::Empty { what: "x" }));
        }
        return Err(Error::from(InputError::Length {
            what: "x",
            expected: n,
            found: x.nrows(),
        }));
    }
    if *opts.get_df() == 0 {
        return Err(Error::options(
            "the baseline needs at least one degree of freedom",
        ));
    }
    let tolerance = *opts.get_tolerance();
    if tolerance.is_nan() || tolerance <= 0.0 || *opts.get_max_iterations() == 0 {
        return Err(Error::options(
            "tolerance and max_iterations must be positive",
        ));
    }
    if let Some(h) = bhazard {
        if *opts.get_scale() != FlexparScale::Hazard {
            return Err(Error::options(
                "an expected hazard needs the hazard scale: the excess hazard is additive on the hazard",
            ));
        }
        check::same_length("bhazard", n, h.len())?;
        check::weights("bhazard", h)?;
    }
    if data.n_strata() > 0 {
        return Err(Error::unsupported(
            "stratum",
            "strata are not supported by flexpar",
        ));
    }
    refuse_non_finite_matrix(x, "x")
}

/// Fits the model by maximum likelihood with no refusal, the engine of
/// [`Flexpar::fit_data`]. `names` names the columns of `x` for the
/// time-varying effects.
///
/// `x` has one column for each covariate and no intercept, since the baseline
/// has its own. Entry times (the start of a counting-process row) give left
/// truncation. For a scale other than [`FlexparScale::Hazard`] a subject must have one
/// row, because the survivor function of the other scales is not
/// additive over the pieces of follow-up.
///
/// `bhazard` is the expected hazard of the reference population at the exit
/// time of each row, `bhazard` of `rstpm2::stpm2`, for an excess hazard model
/// (Nelson et al. 2007), or `None` for an ordinary model. It needs
/// [`FlexparScale::Hazard`]; the model is then for the excess hazard, and its
/// survivor function is the net survival.
///
/// # Errors
///
/// An input error for inputs of other lengths, a covariate that is not
/// finite, an event code above 1, a time of a used row that is not positive, a
/// tvc column out of range or aliased, knots that are not increasing (which
/// is what ties among the event times do to the quantiles), no events or fewer
/// events than parameters, a start value that makes the model undefined, and a
/// subject with several rows under a scale other than the hazard.
///
/// # Panics
///
/// Does not panic on valid input.
pub(crate) fn fit(
    data: &SurvData<'_>,
    x: MatRef<'_, f64>,
    bhazard: Option<&[f64]>,
    opts: &Flexpar,
    names: &[String],
) -> Result<FlexParFit> {
    let df = *opts.get_df();
    let scale = *opts.get_scale();
    let tolerance = *opts.get_tolerance();
    let max_iterations = *opts.get_max_iterations();
    let tvc_terms = opts
        .get_tvc()
        .iter()
        .map(|t| {
            let column = names
                .iter()
                .position(|name| *name == t.coefficient)
                .ok_or_else(|| {
                    Error::out_of_range(format!(
                        "tvc: the design has no coefficient {}",
                        t.coefficient
                    ))
                })?;
            Ok((column, t.df))
        })
        .collect::<Result<Vec<(usize, usize)>>>()?;
    check_inputs(data, x, bhazard, opts)?;
    let surv = data.followup();
    if surv.n_codes() != 1 {
        return Err(Error::not_applicable(
            "flexpar takes one event code: set cause for one code, the others censored",
        ));
    }
    let (stop, event) = (surv.stop(), surv.status());
    let start = surv.start();
    let weight = data.weight();
    let n = stop.len();
    let used = |i: usize| weight.is_none_or(|w| w[i] > 0.0);
    for i in (0..n).filter(|&i| used(i)) {
        if stop[i] <= 0.0 {
            return Err(Error::value(format!(
                "row {i} has a time that is not positive, and ln t is needed"
            )));
        }
        if start.is_some_and(|s| s[i] < 0.0) {
            return Err(Error::value(format!("row {i} has a negative entry time")));
        }
    }
    if scale != FlexparScale::Hazard
        && let Some(id) = data.id()
    {
        let mut seen = HashSet::new();
        if (0..n).filter(|&i| used(i)).any(|i| !seen.insert(id[i])) {
            return Err(Error::inconsistent(
                "a subject has several rows: only the hazard scale accepts split follow-up",
            ));
        }
    }
    let mut events: Vec<f64> = (0..n)
        .filter(|&i| used(i) && event[i] != 0)
        .map(|i| math::ln(stop[i]))
        .collect();
    if events.is_empty() {
        return Err(Error::no_information(
            "there are no events with positive weight",
        ));
    }
    events.sort_by(f64::total_cmp);

    let baseline_knots = match opts.get_knots().map(Vec::as_slice) {
        Some(k) => {
            if k.len() != df + 1 {
                return Err(Error::options(format!(
                    "df = {} needs {} knots, boundary knots included, and {} were given",
                    df,
                    df + 1,
                    k.len()
                )));
            }
            k.to_vec()
        }
        None => start::quantile_knots(&events, df)?,
    };
    let p = x.ncols();
    let aliased = start::aliased_columns(x, weight);
    let kept: Vec<usize> = (0..p).filter(|&j| !aliased[j]).collect();
    let mut tvc = Vec::with_capacity(tvc_terms.len());
    for (j, &(column, tvc_df)) in tvc_terms.iter().enumerate() {
        if column >= p {
            return Err(Error::out_of_range(format!(
                "the time-varying column {column} is out of range"
            )));
        }
        if tvc_df == 0 {
            return Err(Error::options(
                "a time-varying effect needs at least one degree of freedom",
            ));
        }
        if aliased[column] {
            return Err(Error::no_information(format!(
                "the time-varying coefficient {} is aliased with the intercept or another column",
                names[column]
            )));
        }
        if tvc_terms[..j].iter().any(|u| u.0 == column) {
            return Err(Error::inconsistent(format!(
                "coefficient {} has two time-varying terms",
                names[column]
            )));
        }
        tvc.push(TvcTerm {
            column,
            spline: Spline::new(&start::quantile_knots(&events, tvc_df)?)?,
        });
    }
    let design = Design {
        baseline: Spline::new(&baseline_knots)?,
        kept,
        tvc,
        n_columns: p,
    };
    let q = design.dim();
    let n_used = (0..n).filter(|&i| used(i)).count();
    let n_event_rows = (0..n).filter(|&i| used(i) && event[i] != 0).count();
    if n_event_rows < q {
        return Err(Error::no_information(format!(
            "{n_event_rows} events cannot fit {q} parameters"
        )));
    }
    let model = Model {
        design: &design,
        scale,
        x,
        stop,
        start,
        event,
        weight,
        offset: data.offset(),
        bhazard,
    };
    let theta0 = start::starting_values(&design, scale, stop, start, event, weight);
    let best = maximise(&model, &theta0, tolerance, max_iterations).ok_or_else(|| {
        Error::undefined("starting values", "the model is undefined at the starting values: the derivative of the spline is not positive at every event")
    })?;

    let null_log_likelihood = if data.offset().is_some() {
        None
    } else if design.kept.is_empty() && design.tvc.is_empty() {
        Some(best.totals.ll)
    } else {
        let null_design = Design {
            baseline: design.baseline.clone(),
            kept: Vec::new(),
            tvc: Vec::new(),
            n_columns: p,
        };
        let null_model = Model {
            design: &null_design,
            ..Model {
                design: &design,
                scale,
                x,
                stop,
                start,
                event,
                weight,
                offset: None,
                bhazard,
            }
        };
        let s0 = start::starting_values(&null_design, scale, stop, start, event, weight);
        maximise(&null_model, &s0, tolerance, max_iterations)
            .filter(|m| m.converged)
            .map(|m| m.totals.ll)
    };

    let theta = best.theta.clone();
    let mut info = best.totals.info.clone();
    let pivots = ldl::factorise(&mut info, q, 1e-13);
    let inverse = (pivots.clean && pivots.rank == q).then(|| ldl::inverse(&info, q));

    let robust = match (&inverse, data.cluster()) {
        (Some(v), Some(cluster)) => Some(robust_variance(
            &model,
            &theta,
            cluster,
            data.n_clusters(),
            v,
        )),
        _ => None,
    };

    let gamma = theta[..=df].to_vec();
    let xs = design.x_start();
    let mut beta: Vec<Option<f64>> = vec![None; p];
    for (slot, &col) in design.kept.iter().enumerate() {
        beta[col] = Some(theta[xs + slot]);
    }
    let mut tvc_fit = Vec::new();
    let mut tvc_coefficients = Vec::new();
    for (j, t) in design.tvc.iter().enumerate() {
        let at = design.tvc_start(j);
        let c = theta[at..at + t.spline.len()].to_vec();
        tvc_coefficients.push(c.clone());
        tvc_fit.push(TimeVaryingFit {
            column: t.column,
            knots: t.spline.knots().to_vec(),
            coefficients: c,
        });
    }
    let monotone = monotone_on_data(&design, &theta, x, stop, event, weight);
    let diverging = !best.converged && theta.iter().any(|v| v.abs() > 30.0);
    let mut diagnostics = Diagnostics::default().with_convergence(best.converged, best.iterations);
    if diverging {
        let separated = beta
            .iter()
            .enumerate()
            .filter(|(_, b)| b.is_some_and(|v| v.abs() > 30.0))
            .map(|(j, _)| names[j].clone())
            .collect();
        diagnostics = diagnostics.with_separation(separated);
    }
    let n_events = (0..n)
        .filter(|&i| event[i] != 0)
        .map(|i| weight.map_or(1.0, |w| w[i]))
        .sum();
    let mut result = FlexParFit {
        gamma,
        beta,
        tvc_coefficients,
        tvc: tvc_fit,
        covariance: None,
        robust_covariance: None,
        log_likelihood: best.totals.ll,
        null_log_likelihood,
        knots: baseline_knots,
        scale,
        after_bfgs: best.after_bfgs,
        diverging,
        monotone_on_data: monotone,
        n_rows: n_used,
        n_events,
        design,
        theta,
        sampling: false,
        naming: Naming::default(),
        level: Level::P95,
        diagnostics,
        basis: None,
    };
    let d = result.dimension();
    result.covariance = inverse
        .map(|v| covariance::from_options(d, expand(&result, &v)))
        .transpose()?;
    result.robust_covariance = robust
        .map(|v| covariance::from_options(d, expand(&result, &v)))
        .transpose()?;
    Ok(result)
}

/// A matrix over the estimated parameters as one over all of them, with
/// `None` in the rows and columns of aliased covariates.
fn expand(fit: &FlexParFit, v: &[f64]) -> Vec<Option<f64>> {
    let q = fit.design.dim();
    let d = fit.dimension();
    let mut out = vec![None; d * d];
    for a in 0..q {
        for b in 0..q {
            out[fit.full_index(a) * d + fit.full_index(b)] = Some(v[a * q + b]);
        }
    }
    out
}

/// The rows whose terms are formed together for the robust variance.
const ROBUST_BLOCK: usize = 1024;

fn robust_variance(
    model: &Model<'_>,
    theta: &[f64],
    cluster: &[u32],
    n_clusters: usize,
    v: &[f64],
) -> Vec<f64> {
    let q = theta.len();
    let mut sums = Mat::<f64>::zeros(n_clusters, q);
    let mut block = Block::default();
    for start in (0..cluster.len()).step_by(ROBUST_BLOCK) {
        let range = start..(start + ROBUST_BLOCK).min(cluster.len());
        model.block(range.clone(), theta, &mut block);
        for (k, i) in range.enumerate() {
            if let Ok(Some(r)) = &block.terms[k] {
                let g = cluster[i] as usize;
                let (z, w, z0) = block.rows(k);
                for j in 0..q {
                    sums[(g, j)] +=
                        r.sz * z[j] + r.sw * w[j] + if r.has_entry { r.s0 * z0[j] } else { 0.0 };
                }
            }
        }
    }
    let meat = row_scaled_gram(sums.as_ref(), |_| 1.0);
    let inverse = Mat::from_fn(q, q, |i, j| v[i * q + j]);
    let s = sandwich_with_inverse(inverse.as_ref(), meat.as_ref());
    (0..q * q).map(|k| s[(k / q, k % q)]).collect()
}

/// Whether $\eta^{\prime}(u) > 0$ at every event time and on a grid of times for rows
/// spread through the data.
fn monotone_on_data(
    design: &Design,
    theta: &[f64],
    x: MatRef<'_, f64>,
    stop: &[f64],
    event: &[i32],
    weight: Option<&[f64]>,
) -> bool {
    let q = theta.len();
    let (mut z, mut w) = (vec![0.0; q], vec![0.0; q]);
    let mut positive = |row: usize, u: f64| {
        design.fill(x, row, u, &mut z, Some(&mut w));
        epistat_stats::sum::compensated(w.iter().zip(theta).map(|(a, b)| a * b)) > 0.0
    };
    let n = stop.len();
    let used = |i: usize| weight.is_none_or(|c| c[i] > 0.0);
    if !(0..n)
        .filter(|&i| used(i) && event[i] != 0)
        .all(|i| positive(i, math::ln(stop[i])))
    {
        return false;
    }
    let knots = design.baseline.knots();
    let (lo, hi) = (knots[0], knots[knots.len() - 1]);
    let rows: Vec<usize> = (0..n).filter(|&i| used(i)).collect();
    let stride = rows.len().div_ceil(200).max(1);
    rows.iter().step_by(stride).all(|&i| {
        (0..=100).all(|g| {
            let u = lo + (hi - lo) * f64::from(g) / 100.0;
            positive(i, u)
        })
    })
}
