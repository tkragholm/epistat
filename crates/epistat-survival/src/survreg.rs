//! Accelerated failure time models, as R's `survival::survreg`: a
//! location-scale model for the log of a survival time, fitted by maximum
//! likelihood to exact, right-, left- and interval-censored times, with
//! case weights, offsets, a scale for each stratum or a fixed scale, the
//! model-based and the robust variance, and predictions and residuals.
//!
//! # The model
//!
//! The estimand is the vector $\beta$ of the location, and the scale $\sigma$ of
//! each stratum. For a time $T$, possibly transformed to $Y = \log T$, row $i$
//! has
//!
//! $$
//! Y_i = x_i^\top \beta + \sigma_{s(i)} W_i,
//! $$
//!
//! where $W$ has a standard distribution, $x_i$ is the row of the design
//! matrix the caller passes (an intercept column is the caller's to include)
//! and $\sigma_{s(i)}$ is the scale of the stratum $s(i)$ of the row. The distributions are
//!
//! | [`Distribution`] | $W$ | transformed |
//! |---|---|---|
//! | `Weibull` | minimum extreme value | $\log T$ |
//! | `Exponential` | minimum extreme value, $\sigma = 1$ | $\log T$ |
//! | `Rayleigh` | minimum extreme value, $\sigma = 1/2$ | $\log T$ |
//! | `ExtremeValue` | minimum extreme value | no |
//! | `LogNormal` | normal | $\log T$ |
//! | `Gaussian` | normal | no |
//! | `LogLogistic` | logistic | $\log T$ |
//! | `StudentT` | Student t with `df` degrees of freedom | no |
//! | `Logistic` | logistic | no |
//!
//! With density $f$, distribution function $F$ and $S = 1 - F$ of $W$, and
//! $z = (y - x^\top\beta) / \sigma$, a row contributes
//!
//! | Observation | Contribution |
//! |---|---|
//! | exact | $\log f(z) - \log\sigma$ |
//! | right-censored | $\log S(z)$ |
//! | left-censored | $\log F(z)$ |
//! | interval $(a, b]$ | $\log\bigl[S(z_a) - S(z_b)\bigr]$ |
//!
//! multiplied by its case weight, with $z_a$ and $z_b$ the values of $z$ at $a$
//! and $b$. For a transformed distribution the density
//! is that of $T$, so the log likelihood of an exact time carries the Jacobian
//! $-\log t$, as `survreg`'s does and as a likelihood for `T` must, which makes
//! log likelihoods comparable between a Weibull and a Gaussian fit to the
//! same times. The derivatives of a row in $\eta = x^\top\beta$ and $\log\sigma$ are
//! in the `dist` module's documentation for the code and in Lawless \[1\] for the
//! formulas.
//!
//! # Rows and outcomes
//!
//! [`Survreg::fit`] reads a [`SurvData`] holding either follow-up data with a binary
//! status and no entry time (right-censored times, status 1 an event) or an
//! [`IntervalSurv`](crate::engine::IntervalSurv) outcome. Left-censored data are
//! interval data with a $-\infty$ lower bound. Rows of weight 0 are left out, and
//! `n_rows` of the result counts every row of the data. The strata of the data
//! are the strata of the scale, one $\log\sigma$ each, labelled by their dense
//! code; [`SurvData::stratum_levels`] gives the caller's codes. Delayed entry
//! (start times) and several event codes are refused.
//!
//! The tie policy of `aeqSurv` is not applied, and the options have no field
//! for it: `survreg` has no `timefix` argument and never merges near-ties, and
//! a likelihood in the densities of exact times has no use for it. A caller
//! who wants the rule applies [`SurvData::with_timefix`] to follow-up data
//! before the fit. Interval-censored data have no tie rule.
//!
//! For a transformed distribution every time that enters must be positive.
//! An interval whose lower bound is 0 has no lower bound once logged and is
//! fitted as a left-censored time at its upper bound, as `survreg` does for the
//! Weibull, exponential, Rayleigh and log-normal distributions. `survreg` does
//! not do it for the log-logistic distribution, where its list of names has a
//! typing mistake, and stops with an error. Here the conversion applies to all
//! the transformed distributions. A time at or below 0 elsewhere is an error.
//!
//! # Maximum likelihood
//!
//! The parameters are $\beta$ and, unless the scale is fixed, $\log\sigma_s$ for
//! each stratum. The iteration is `survreg`'s own, so that the iterations and
//! not only the limit can be compared with R's:
//!
//! 1. The covariates are centred at their mean and divided by their standard
//!    deviation when the first column is an intercept and there is another
//!    column, except columns that hold only 0 and 1. The coefficients and
//!    their variance are put back on the scale of the columns given at the end.
//! 2. Starting values come from the mean and variance of the times (the
//!    midpoint of an interval): a location and a scale by moments,
//!    refined for the intercept alone by Newton iteration with at most 20
//!    trial points, and for $\beta$ by one weighted least-squares step on the
//!    working response $\eta - g_\eta / g_{\eta\eta}$ at the times.
//! 3. Newton-Raphson on the log likelihood $l$, with the score
//!    $u = \partial l / \partial\theta$ and the observed information
//!    $I = -\partial^2 l / \partial\theta\partial\theta^\top$ over the parameters
//!    $\theta$. A trial point is the last accepted point
//!    plus $I^{-1} u$. The fit has converged when, at a trial point that was not
//!    a halving, $\lvert 1 - l_\text{last} / l \rvert \le 10^{-9}$ or
//!    $\lvert l_\text{last} - l \rvert \le 10^{-9}$
//!    (`rel.tolerance`). When $l$ falls, or a value is not finite, the trial
//!    moves a third of the way back, and the first time any log scale that has
//!    fallen by more than 1.1 is put back to 1.1 below the accepted value.
//!    After 30 trial points (`maxiter`) the fit stops unconverged.
//! 4. $I$ is factorised as $LDL^\top$. A pivot below `1e-10` (`toler.chol`) of the
//!    largest diagonal element is zero, and its column is aliased: its
//!    coefficient and its row and column of the variance are `None`. When
//!    a pivot is clearly negative the step is taken from the outer product of
//!    the row scores, which cannot be negative, and the step is counted in
//!    `outer_product_steps`.
//!
//! `survreg` factorises with an absolute threshold of `1e-10` when every
//! diagonal element is positive, and relative to the most negative one
//! otherwise. The threshold here is relative to the largest diagonal element
//! as in the Cox fit of this crate, so that a change of the units of the
//! times does not change which columns are aliased.
//!
//! The estimates are `None`-free except for aliased coefficients. A fit that
//! does not converge in the iteration limit is refused with the last
//! accepted point and the variance of that point inside the error, unless
//! the [`policy`](Survreg::policy) accepts it.
//!
//! The variance is the inverse $I^{-1}$ of the observed information at the
//! estimate, over the coefficients and then the log scales. It is `None` entirely when
//! the information is not positive semi-definite there.
//!
//! # Offsets
//!
//! The offset of the data gives each row a term added to its linear
//! predictor, $\eta = x^\top\beta + o$, on the scale of the model, as `offset()` in
//! a `survreg` formula does. The null model, the starting values, the
//! iteration, the linear predictors of the fit and with them every residual
//! use it. A prediction for new rows takes its offsets from
//! [`SurvregPredictOptions::offset`](crate::engine::survreg::SurvregPredictOptions::offset) and is zero without them.
//!
//! # The t distribution
//!
//! [`Distribution::StudentT`] is a Student t error on `T` itself, with the
//! degrees of freedom of [`Survreg::df`], which must exceed 2 so that
//! the variance of the error exists (the starting scale divides the variance
//! of the times by $\nu / (\nu - 2)$). `survreg` has the default 4; here there is
//! none. The distribution function is a regularised incomplete beta function by
//! its continued fraction, and the quantile its root.
//!
//! # The robust variance
//!
//! [`SurvregFit::robust_covariance`] is
//!
//! $$
//! \hat V_R = \sum_g s_g s_g^\top, \qquad s_g = \sum_{i \in g} w_i V u_i,
//! $$
//!
//! where $g$ runs over the clusters, $u_i$ is the
//! score of row $i$ for the coefficients and log scales, $w_i$ its case weight
//! and $V$ the model-based variance. Without clusters each row is its own. These are the
//! weighted dfbeta residuals summed by cluster, `crossprod(dfbeta)` of
//! `survreg`, with no small-sample factor. `epistat-inference`'s clustered
//! covariance multiplies by $G / (G - 1)$ and divides by $n^2$, and its
//! sandwich solves with the information, which `survreg` does not, so neither
//! is used. It is the default variance of [`Tidy::tidy`](epistat_core::Tidy::tidy) with a cluster role,
//! as `survreg` with `cluster()` reports it, and is asked for without one by
//! [`VarianceKind::Robust`](epistat_core::VarianceKind::Robust), as `robust = TRUE`.
//! [`SurvregFit::covariance`] stays the model-based variance, which the
//! residuals use, as they use `naive.var` in `survreg`.
//!
//! # Residuals and terms
//!
//! [`SurvregFit::dfbeta`] gives the dfbeta and dfbetas residuals, weighted and
//! summed by group as `residuals.survreg` does. [`SurvregPredictType::Terms`] gives
//! the part of the linear predictor of each group of columns with its standard
//! error. Both are described with their types.
//!
//! # Where this differs from `survival`
//!
//! Results of `survival` 3.8-12 that do not follow from their definitions and
//! are not copied. Each is shown in `tests/data/survreg_extra.R` and the tests
//! compare with the value computed from R's own pieces.
//!
//! - `residuals.survreg` has the wrong sign for the derivative in the log scale
//!   of an interval-censored row. Besides the displacements it reaches the
//!   dfbeta residuals, and so the robust variance and the standard errors from
//!   it, when the scale is estimated.
//! - `predict.survreg` takes the offset of new data as 0 for a linear
//!   predictor and a response, and leaves it out of a quantile, where for the
//!   fitted data it is part of all three. Here an offset given is used in all
//!   of them.
//! - The standard error of a term from `predict.survreg` is
//!   $(x \odot \beta) V (x \odot \beta)^\top$, with the coefficients inside, which
//!   depends on the units of the covariate. The delta method gives
//!   $x V x^\top$, which is used here.
//! - The deviance function of the t distribution is wrong for an
//!   interval-censored row: the log of a negative number as the saturated log
//!   likelihood, and a centre that averages the status column in. The
//!   saturated log likelihood is $\log\bigl(2 F(\text{width} / 2) - 1\bigr)$ and the centre the
//!   midpoint here.
//! - The aliased columns of the dfbeta residuals are 0 in `survreg` and `None`
//!   here.
//!
//! # Results that are errors
//!
//! A design with other than one row per data row, without columns, or with a
//! value that is not finite; degrees of freedom missing or not above 2 for the t
//! distribution, or given for another; no row of positive weight; a fixed scale that is
//! not positive, or given with a distribution that has its own, or with more
//! than one stratum; a time that does not suit a transformed distribution;
//! a stratum without a row of positive weight; and a log likelihood or
//! derivative that is not finite at the starting values.
//!
//! # Threads
//!
//! The sums over rows run in row order on one thread, so the result is the
//! same however many threads the caller has.
//!
//! # References
//!
//! 1. Lawless JF. Statistical Models and Methods for Lifetime Data. 2nd ed.
//!    Wiley; 2003. Chapter 6.
//! 2. Therneau TM, Grambsch PM. Modeling Survival Data: Extending the Cox
//!    Model. Springer; 2000.
//! 3. Kalbfleisch JD, Prentice RL. The Statistical Analysis of Failure Time
//!    Data. 2nd ed. Wiley; 2002. Chapter 2.

#![expect(
    clippy::float_cmp,
    reason = "a column of exactly 0 and 1 or of exactly 1 is the case tested"
)]
#![expect(
    clippy::manual_midpoint,
    reason = "the midpoint is (a + b) / 2 as in survreg, and the times are far from overflow"
)]
#![expect(
    clippy::needless_range_loop,
    reason = "rows index several parallel columns and matrices in the order of the sums"
)]

mod dist;
mod newton;
pub(crate) mod predict;
mod robust;
mod tdist;

use dist::Base;
use epistat_core::role::Weights;
use epistat_core::{
    CodeOrder, Covariance, Diagnostics, Estimator, FitError, FitPolicy, InputError, Level, Missing,
    Table, WeightKind, check,
};
use epistat_linalg::MatRef;
use epistat_linalg::design::{Intercept, Terms};
use newton::{Control, Problem, factorise, newton};

pub use predict::{
    Dfbeta, SurvregPredictType, SurvregPrediction, SurvregResidualKind, TermsReference,
};

use crate::bind::{self, Kept, Roles};
use crate::covariance;
use crate::error::{Error, Result};
use crate::fitted::{Naming, StrataLabels, TableBasis};
use crate::ldl;
use crate::surv::{Followup, IntervalCensored, IntervalKind, Outcome, OutcomeKind, Surv, SurvData};
use epistat_kernels::math;

/// The distribution of the error term, and with it the transformation of the
/// times. See the [module documentation](self) for the list.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum Distribution {
    /// Weibull: minimum extreme value on $\log T$. The default.
    #[default]
    Weibull,
    /// Exponential: the Weibull with the scale fixed at 1.
    Exponential,
    /// Rayleigh: the Weibull with the scale fixed at $1/2$.
    Rayleigh,
    /// Minimum extreme value on $T$ itself.
    ExtremeValue,
    /// Normal on $T$ itself.
    Gaussian,
    /// Logistic on $T$ itself.
    Logistic,
    /// Normal on $\log T$.
    LogNormal,
    /// Logistic on $\log T$.
    LogLogistic,
    /// Student t on $T$ itself, with the degrees of freedom of
    /// [`Survreg::df`], which must exceed 2.
    StudentT,
}

impl Distribution {
    fn base(self, df: Option<f64>) -> Base {
        match self {
            Self::StudentT => Base::StudentT(df.expect("checked with the options")),
            Self::Weibull | Self::Exponential | Self::Rayleigh | Self::ExtremeValue => {
                Base::ExtremeValue
            }
            Self::Gaussian | Self::LogNormal => Base::Gaussian,
            Self::Logistic | Self::LogLogistic => Base::Logistic,
        }
    }

    /// Whether the model is for $\log T$.
    #[must_use]
    pub fn is_log(self) -> bool {
        !matches!(
            self,
            Self::ExtremeValue | Self::Gaussian | Self::Logistic | Self::StudentT
        )
    }

    /// The scale that the distribution fixes, if it does.
    #[must_use]
    pub fn fixed_scale(self) -> Option<f64> {
        match self {
            Self::Exponential => Some(1.0),
            Self::Rayleigh => Some(0.5),
            _ => None,
        }
    }
}

/// The outcome of [`Survreg`]: right-censored times, or left- and
/// interval-censored ones.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum SurvregOutcome {
    /// Right-censored times, [`Surv::right`]. Delayed entry is refused.
    Right(Surv<Followup>),
    /// Left- and interval-censored times, [`Surv::interval`].
    Interval(Surv<IntervalCensored>),
}

impl From<Surv<Followup>> for SurvregOutcome {
    fn from(surv: Surv<Followup>) -> Self {
        Self::Right(surv)
    }
}

impl From<Surv<IntervalCensored>> for SurvregOutcome {
    fn from(surv: Surv<IntervalCensored>) -> Self {
        Self::Interval(surv)
    }
}

epistat_core::spec! {
    /// An accelerated failure time model, R's `survreg`: the outcome, the
    /// terms, the strata of the scale, clusters, weights and offset by
    /// column name, the distribution and the controls of the fit.
    ///
    /// [`fit`](Self::fit) reads the roles from a [`Table`] and builds the
    /// design from [`terms`](Self::terms) with an intercept. A fit that did
    /// not converge is refused with the fit inside the error unless
    /// [`policy`](Self::policy) accepts it. [`fit_data`](Self::fit_data)
    /// fits a design built by the caller, the engine path.
    ///
    /// ```
    /// use epistat_core::{Table, Tidy};
    /// use epistat_linalg::design::Terms;
    /// use epistat_survival::Surv;
    /// use epistat_survival::survreg::{Distribution, Survreg};
    ///
    /// let time = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0];
    /// let status = [1, 0, 1, 1, 1, 0, 1, 0, 1, 1];
    /// let arm = ["a", "b", "a", "b", "a", "b", "a", "b", "b", "a"];
    /// let data = Table::builder()
    ///     .col("time", &time)
    ///     .col("status", &status)
    ///     .col("arm", &arm)
    ///     .build()?;
    /// let fit = Survreg::new(Surv::right("time", "status"))
    ///     .terms(Terms::new().factor("arm"))
    ///     .distribution(Distribution::Weibull)
    ///     .fit(&data)?;
    /// let time_ratio = fit.ratio("arm[b]")?;
    /// assert!(time_ratio.estimate > 0.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct Survreg {
        required {
            /// The outcome: right-censored or interval-censored times.
            surv / get_surv: SurvregOutcome as into, r "formula";
        }
        optional {
            /// The covariates, built into the design after an intercept.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// The distribution of the error term.
            distribution / get_distribution: Distribution = Distribution::Weibull, r "dist";
            /// The largest number of trial points.
            max_iterations / get_max_iterations: usize = 30, r "maxiter";
            /// The change of the log likelihood at which the iteration
            /// stops; positive and finite.
            tolerance / get_tolerance: f64 = 1e-9, r "rel.tolerance";
            /// The size relative to the largest diagonal element below which
            /// a pivot of the information matrix is zero; positive and
            /// finite.
            cholesky_tolerance / get_cholesky_tolerance: f64 = 1e-10, r "toler.chol";
            /// What the fit accepts of a result it flags: non-convergence is
            /// refused unless accepted here.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The level of every interval the fit reports.
            level / get_level: Level = Level::P95, r _;
            /// What a null in a column a role or term reads does. A null end
            /// of an interval-censored outcome is an open end, not missing.
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// The order in which the strata and cluster roles number their
            /// labels.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The degrees of freedom of the t distribution, greater than 2.
            /// Required for [`Distribution::StudentT`] and refused with
            /// another distribution; `survreg`'s default of 4 has no more
            /// reason than another value, so there is none.
            df / get_df: f64, r "parms";
            /// A fixed scale. Unset, one scale is estimated for each
            /// stratum. Refused with the exponential and Rayleigh
            /// distributions, which fix their own, and with strata.
            scale / get_scale: f64, r "scale";
            /// The event code to model, the rows with another code censored,
            /// as R's `Surv(time, status == cause)`. Required when the event
            /// column has several codes; with one code it may be left unset.
            /// Refused with an interval-censored outcome, which has no event
            /// codes.
            cause / get_cause: u32, r _;
            /// The column of the strata, each with its own scale, R's
            /// `strata()` term.
            strata / get_strata: String as into, r "strata";
            /// The column of the clusters of the robust variance, which it
            /// makes the default of [`Tidy::tidy`](epistat_core::Tidy::tidy), R's `cluster`.
            cluster / get_cluster: String as into, r "cluster";
            /// The column of the case weights and what they mean. Sampling
            /// weights have no model-based variance and need a cluster role.
            weights / get_weights: Weights as into, r "weights";
            /// The column of the offset, added to the linear predictor.
            offset / get_offset: String as into, r "offset";
        }
    }
}

impl Survreg {
    /// The roles of the specification other than the outcome.
    fn roles(&self) -> Roles<'_> {
        Roles {
            surv: match self.get_surv() {
                SurvregOutcome::Right(surv) => Some(surv),
                SurvregOutcome::Interval(_) => None,
            },
            cause: self.get_cause().copied(),
            weights: self.get_weights(),
            offset: self.get_offset().map(String::as_str),
            strata: self.get_strata().map(String::as_str),
            cluster: self.get_cluster().map(String::as_str),
            order: *self.get_code_order(),
            terms: Some(self.get_terms()),
            intercept: Intercept::Included,
            ..Roles::default()
        }
    }

    /// Fits the model to `data`: the outcome, strata, clusters, weights and
    /// offset read from the columns the specification names, and the design
    /// built from its terms after an intercept.
    ///
    /// The coefficients are named by the design (`(Intercept)`, `age`,
    /// `sex[M]`). See the [module documentation](self) for the method.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when it did not converge, unless
    /// the [`policy`](Self::policy) accepts it. [`FitError::Failed`] with
    /// [`Error::Input`] for a role that is not set, a column that is
    /// missing, of the wrong kind or null; [`Error::Linalg`] when the
    /// design cannot be built; and the errors of
    /// [`fit_data`](Self::fit_data).
    pub fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<SurvregFit, FitError<SurvregFit, Error>> {
        self.fit_counted(data, None)
    }

    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> core::result::Result<SurvregFit, FitError<SurvregFit, Error>> {
        let roles = self.roles();
        // The ends of an interval-censored outcome are not among the
        // columns: a null end is an open one, not a missing value.
        let kept = Kept::rows(data, &roles.columns(), *self.get_missing(), counts)?;
        let table = kept.table(data);
        let counts = kept.counts(counts);
        let strata = |coded: Option<&epistat_core::Coded<'_>>| {
            self.get_strata()
                .zip(coded)
                .map(|(name, coded)| StrataLabels::of(name, *self.get_code_order(), coded))
        };
        let (result, basis) = match self.get_surv() {
            SurvregOutcome::Right(surv) => {
                let bound = bind::bind(&roles, table, counts)?;
                let design = bound
                    .design()
                    .ok_or_else(|| Error::internal("a survreg specification has terms"))?;
                let basis = TableBasis {
                    coding: design.coding().clone(),
                    offset: self.get_offset().cloned(),
                    strata: strata(bound.strata()),
                    unit: surv.get_unit(),
                };
                let naming = Naming::of(design);
                let surv = bound.data()?;
                let result = self.fit_named(&surv, design.x(), naming, bound.weight_kind());
                (result, basis)
            }
            SurvregOutcome::Interval(surv) => {
                if self.get_cause().is_some() {
                    return Err(Error::options(
                        "cause: an interval-censored outcome has no event codes",
                    )
                    .into());
                }
                let bound = bind::bind_interval(surv, &roles, table, counts)?;
                let design = bound
                    .design()
                    .ok_or_else(|| Error::internal("a survreg specification has terms"))?;
                let basis = TableBasis {
                    coding: design.coding().clone(),
                    offset: self.get_offset().cloned(),
                    strata: strata(bound.strata()),
                    unit: surv.get_unit(),
                };
                let naming = Naming::of(design);
                let data = bound.data()?;
                let result = self.fit_named(&data, design.x(), naming, bound.weight_kind());
                (result, basis)
            }
        };
        bind::finish(result, |mut fit| {
            fit.basis = Some(Box::new(basis));
            kept.record(&mut fit.diagnostics);
            Ok(fit)
        })
    }

    /// Fits the model to the design `x` on `data`, the engine of
    /// [`fit`](Self::fit) for a caller that has bound the data and built the
    /// design itself, with an intercept column first if the model has one.
    /// The specification's roles, terms and cause are not read: a follow-up
    /// `data` holds one event code. The coefficients are named `x0, x1, ..`
    /// by position.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] as for [`fit`](Self::fit). [`FitError::Failed`]
    /// with an input error as listed in the
    /// [module documentation](self).
    pub fn fit_data<K: OutcomeKind>(
        &self,
        data: &SurvData<'_, K>,
        x: MatRef<'_, f64>,
    ) -> core::result::Result<SurvregFit, FitError<SurvregFit, Error>> {
        self.fit_named(data, x, Naming::default(), data.weight_kind())
    }

    fn fit_named<K: OutcomeKind>(
        &self,
        data: &SurvData<'_, K>,
        x: MatRef<'_, f64>,
        naming: Naming,
        weight_kind: WeightKind,
    ) -> core::result::Result<SurvregFit, FitError<SurvregFit, Error>> {
        if weight_kind == WeightKind::Sampling && data.cluster().is_none() {
            return Err(Error::missing(
                "cluster: sampling weights have no model-based variance, so the robust one needs \
                 a cluster column, one code per person for one row per person",
            )
            .into());
        }
        let mut fit = fit(data, x, self)?;
        fit.naming = naming;
        fit.level = *self.get_level();
        fit.sampling = weight_kind == WeightKind::Sampling;
        bind::settle(fit, |fit| &mut fit.diagnostics, *self.get_policy())
    }
}

impl Estimator for Survreg {
    type Fit = SurvregFit;
    type Error = Error;

    fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<SurvregFit, FitError<SurvregFit, Error>> {
        Self::fit(self, data)
    }

    /// The fit with the resample counts as frequency weights, multiplying
    /// the case weights when the specification has them.
    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> core::result::Result<SurvregFit, FitError<SurvregFit, Error>> {
        self.fit_counted(data, Some(counts))
    }
}

/// An accelerated failure time model.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SurvregFit {
    pub(crate) coefficients: Vec<Option<f64>>,
    pub(crate) log_scale: Vec<f64>,
    pub(crate) scale_estimated: bool,
    pub(crate) covariance: Covariance,
    pub(crate) robust_covariance: Covariance,
    pub(crate) n_clusters: usize,
    pub(crate) log_likelihood: f64,
    pub(crate) null_log_likelihood: f64,
    pub(crate) outer_product_steps: u32,
    pub(crate) rank: usize,
    pub(crate) linear_predictors: Vec<f64>,
    pub(crate) column_means: Vec<f64>,
    pub(crate) t_df: Option<f64>,
    pub(crate) n_rows: usize,
    pub(crate) n_used: usize,
    pub(crate) distribution: Distribution,
    pub(crate) n_strata: usize,
    /// Whether the data had a cluster column, which makes the robust
    /// variance the default.
    pub(crate) clustered: bool,
    /// Whether the case weights were sampling weights, which have no
    /// model-based variance.
    pub(crate) sampling: bool,
    pub(crate) naming: Naming,
    pub(crate) level: Level,
    pub(crate) diagnostics: Diagnostics,
    /// What a fit made from a table keeps to predict for new rows.
    pub(crate) basis: Option<Box<TableBasis>>,
}

impl SurvregFit {
    /// The estimated coefficients, on the scale of the linear predictor,
    /// `None` for an aliased column.
    #[must_use]
    pub fn estimates(&self) -> &[Option<f64>] {
        &self.coefficients
    }

    /// The log of the scale of each stratum, one entry when there are no
    /// strata. All equal to the log of the fixed scale when it is fixed.
    #[must_use]
    pub fn log_scale(&self) -> &[f64] {
        &self.log_scale
    }

    /// Whether the scale was estimated. False for a fixed scale, where the
    /// variance has no rows for it.
    #[must_use]
    pub const fn scale_estimated(&self) -> bool {
        self.scale_estimated
    }

    /// The variance matrix over the coefficients and, when the scale is
    /// estimated, the log scales, $q \times q$ with $q$ the number of
    /// coefficients plus the number of estimated log scales. `None` in the row
    /// and column of an aliased coefficient, and in every entry when the
    /// information matrix at the estimate is not positive semi-definite.
    #[must_use]
    pub const fn covariance(&self) -> &Covariance {
        &self.covariance
    }

    /// The robust (sandwich) variance, laid out as `covariance`: the sum over
    /// the clusters of the products of the cluster totals of the weighted
    /// dfbeta residuals, which is `var` of `survreg(robust = TRUE)`, each row
    /// its own cluster without a cluster column. `covariance` stays the
    /// model-based one, `naive.var` of `survreg`, and is the one the
    /// residuals use. All entries are `None` when the model-based variance is
    /// not defined.
    #[must_use]
    pub const fn robust_covariance(&self) -> &Covariance {
        &self.robust_covariance
    }

    /// The number of clusters of the robust variance: those of the data, or
    /// the rows used when there are none.
    #[must_use]
    pub const fn n_clusters(&self) -> usize {
        self.n_clusters
    }

    /// The log likelihood at the estimate, in the density of the times.
    #[must_use]
    pub const fn log_likelihood(&self) -> f64 {
        self.log_likelihood
    }

    /// The log likelihood of the model with an intercept only and the same
    /// distribution and scale structure.
    #[must_use]
    pub const fn null_log_likelihood(&self) -> f64 {
        self.null_log_likelihood
    }

    /// The Newton steps taken from the outer product of the row scores.
    #[must_use]
    pub const fn outer_product_steps(&self) -> u32 {
        self.outer_product_steps
    }

    /// The columns that are not aliased.
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// The linear predictor $x^\top\hat\beta$ plus the offset of every row of the
    /// data, rows of weight 0 included. Aliased columns are left out.
    #[must_use]
    pub fn linear_predictors(&self) -> &[f64] {
        &self.linear_predictors
    }

    /// The unweighted mean of each design column over every row of the data,
    /// `means` of `survreg`, which `type = "terms"` centres on.
    #[must_use]
    pub fn column_means(&self) -> &[f64] {
        &self.column_means
    }

    /// The degrees of freedom of the t distribution, when that is the
    /// distribution.
    #[must_use]
    pub const fn t_df(&self) -> Option<f64> {
        self.t_df
    }

    /// The rows of the data.
    #[must_use]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// The rows fitted: those with a weight above zero.
    #[must_use]
    pub const fn n_used(&self) -> usize {
        self.n_used
    }

    /// The distribution fitted.
    #[must_use]
    pub const fn distribution(&self) -> Distribution {
        self.distribution
    }

    /// The number of strata of the scale, 1 when the data have none.
    #[must_use]
    pub const fn n_strata(&self) -> usize {
        self.n_strata
    }
}

impl SurvregFit {
    /// The scale of each stratum, $\exp(\log\sigma)$ of its log scale.
    #[must_use]
    pub fn scale(&self) -> Vec<f64> {
        self.log_scale.iter().map(|ls| math::exp(*ls)).collect()
    }

    /// The degrees of freedom of the model: the coefficients that are not
    /// aliased and the scales estimated. `survreg` counts aliased
    /// coefficients too.
    #[must_use]
    pub fn df(&self) -> usize {
        self.rank
            + if self.scale_estimated {
                self.n_strata
            } else {
                0
            }
    }

    fn n_coef(&self) -> usize {
        self.coefficients.len()
    }

    fn n_params(&self) -> usize {
        self.n_coef()
            + if self.scale_estimated {
                self.n_strata
            } else {
                0
            }
    }
}

/// The times of every row on the scale of the model.
pub(super) struct Times {
    pub y1: Vec<f64>,
    pub y2: Vec<f64>,
    pub status: Vec<u8>,
}

/// Read the outcome of `data` as times on the scale of the model, one entry
/// per row, with status 0 right, 1 exact, 2 left and 3 interval censored.
///
/// A time that a transformed distribution cannot take is NaN in `y1`, so that
/// the caller can refuse it when the row is used.
pub(super) fn times_of<K: OutcomeKind>(
    data: &SurvData<'_, K>,
    distribution: Distribution,
) -> Result<Times> {
    let n = data.n_rows();
    let mut times = match data.outcome() {
        Outcome::Followup(surv) => {
            if surv.start().is_some() {
                return Err(Error::unsupported(
                    "start",
                    "survreg takes times from the origin; delayed entry is not supported"
                        .to_owned(),
                ));
            }
            if surv.n_codes() != 1 {
                return Err(Error::not_applicable(format!(
                    "survreg takes one event code and the data has {}; set cause for one \
                     code, the others censored",
                    surv.n_codes()
                )));
            }
            Times {
                y1: surv.stop().to_vec(),
                y2: vec![0.0; n],
                status: surv
                    .status()
                    .iter()
                    .map(|&s| u8::try_from(s).expect("status is 0 or 1 here"))
                    .collect(),
            }
        }
        Outcome::Interval(surv) => {
            let mut times = Times {
                y1: Vec::with_capacity(n),
                y2: vec![0.0; n],
                status: Vec::with_capacity(n),
            };
            for row in 0..n {
                let (lower, upper) = (surv.lower()[row], surv.upper()[row]);
                let (kind, y1) = match surv.kind()[row] {
                    IntervalKind::Right => (0, lower),
                    IntervalKind::Exact => (1, lower),
                    IntervalKind::Left => (2, upper),
                    IntervalKind::Interval if distribution.is_log() && lower == 0.0 => (2, upper),
                    IntervalKind::Interval => {
                        times.y2[row] = upper;
                        (3, lower)
                    }
                };
                times.y1.push(y1);
                times.status.push(kind);
            }
            times
        }
    };
    if distribution.is_log() {
        for row in 0..n {
            let positive = times.y1[row] > 0.0 && (times.status[row] != 3 || times.y2[row] > 0.0);
            if positive {
                times.y1[row] = math::ln(times.y1[row]);
                times.y2[row] = if times.status[row] == 3 {
                    math::ln(times.y2[row])
                } else {
                    0.0
                };
            } else {
                times.y1[row] = f64::NAN;
            }
        }
    }
    Ok(times)
}

/// The design of the rows used, row-major, and how its columns were scaled.
struct Design {
    x: Vec<f64>,
    p: usize,
    /// Centre and divisor of each column when the covariates were scaled.
    scaling: Option<(Vec<f64>, Vec<f64>)>,
}

fn design_of(x: MatRef<'_, f64>, used: &[usize]) -> Design {
    let p = x.ncols();
    let mut flat = Vec::with_capacity(used.len() * p);
    for &row in used {
        for col in 0..p {
            flat.push(x[(row, col)]);
        }
    }
    let n = used.len();
    let first_is_intercept = (0..n).all(|i| flat[i * p] == 1.0);
    if !(first_is_intercept && p > 1) {
        return Design {
            x: flat,
            p,
            scaling: None,
        };
    }
    let mut centre = vec![0.0_f64; p];
    let mut divisor = vec![1.0_f64; p];
    for col in 0..p {
        let binary = (0..n).all(|i| flat[i * p + col] == 0.0 || flat[i * p + col] == 1.0);
        if binary {
            continue;
        }
        let mut sum = 0.0;
        for i in 0..n {
            sum += flat[i * p + col];
        }
        let mean = sum / n as f64;
        let mut squares = 0.0;
        for i in 0..n {
            let d = flat[i * p + col] - mean;
            squares += d * d;
        }
        let sd = (squares / (n as f64 - 1.0)).sqrt();
        // A constant column is aliased with the intercept and stays as it is.
        if sd > 0.0 {
            centre[col] = mean;
            divisor[col] = sd;
        }
    }
    for i in 0..n {
        for col in 0..p {
            flat[i * p + col] = (flat[i * p + col] - centre[col]) / divisor[col];
        }
    }
    Design {
        x: flat,
        p,
        scaling: Some((centre, divisor)),
    }
}

/// Fit an accelerated failure time model by maximum likelihood, with no
/// refusal: the engine of [`Survreg::fit_data`].
///
/// `x` has one row per row of `data` and one column per coefficient, with an
/// intercept column if the model has one. See the [module documentation](self)
/// for the model, the outcomes it reads and the iteration.
///
/// # Errors
///
/// An input error as listed in the module documentation.
///
/// # Panics
///
/// Never on valid data; the unwraps are on values the checks just made.
#[expect(
    clippy::too_many_lines,
    reason = "the steps of the fit read in order, each its own paragraph"
)]
pub(crate) fn fit<K: OutcomeKind>(
    data: &SurvData<'_, K>,
    x: MatRef<'_, f64>,
    options: &Survreg,
) -> Result<SurvregFit> {
    let dist = *options.get_distribution();
    match (dist, options.get_df().copied()) {
        (Distribution::StudentT, None) => {
            return Err(Error::options(
                "the t distribution needs its degrees of freedom (df)".to_owned(),
            ));
        }
        (Distribution::StudentT, Some(df)) if !(df.is_finite() && df > 2.0) => {
            return Err(Error::options(
                "the degrees of freedom of the t distribution must be greater than 2".to_owned(),
            ));
        }
        (Distribution::StudentT, Some(_)) => {}
        (_, Some(_)) => {
            return Err(Error::options(
                "df applies to the t distribution only".to_owned(),
            ));
        }
        _ => {}
    }
    let base = dist.base(options.get_df().copied());
    let n_all = data.n_rows();
    let p = x.ncols();
    check::same_length("x", n_all, x.nrows())?;
    if p == 0 {
        return Err(Error::no_information(
            "the design has no columns".to_owned(),
        ));
    }
    for col in 0..p {
        if let Some(row) = (0..n_all).find(|&row| !x[(row, col)].is_finite()) {
            return Err(InputError::NotFinite {
                what: "x",
                row,
                column: Some(col),
            }
            .into());
        }
    }
    if *options.get_max_iterations() == 0 {
        return Err(Error::options("max_iterations is 0".to_owned()));
    }
    for (name, value) in [
        ("tolerance", *options.get_tolerance()),
        ("cholesky_tolerance", *options.get_cholesky_tolerance()),
    ] {
        if !(value.is_finite() && value > 0.0) {
            return Err(Error::options(format!(
                "{name} must be positive and finite"
            )));
        }
    }
    let n_strata = data.n_strata().max(1);
    let fixed_scale = match (dist.fixed_scale(), options.get_scale().copied()) {
        (Some(_), Some(_)) => {
            return Err(Error::options(
                "this distribution has a fixed scale; the scale option does not apply".to_owned(),
            ));
        }
        (Some(fixed), None) => Some(fixed),
        (None, scale) => scale,
    };
    if let Some(scale) = fixed_scale {
        if !(scale.is_finite() && scale > 0.0) {
            return Err(Error::options("a fixed scale must be positive".to_owned()));
        }
        if n_strata > 1 {
            return Err(Error::options(
                "a fixed scale cannot be combined with strata on the scale".to_owned(),
            ));
        }
    }
    let fixed_ls = fixed_scale.map(math::ln);
    let n_scale = if fixed_ls.is_some() { 0 } else { n_strata };

    let times = times_of(data, dist)?;
    let used: Vec<usize> = data.used_rows().map(|row| row as usize).collect();
    if used.is_empty() {
        return Err(Error::no_information(
            "no row has a positive weight".to_owned(),
        ));
    }
    let bad_times = used.iter().filter(|&&row| times.y1[row].is_nan()).count();
    if bad_times > 0 {
        let first = used.iter().find(|&&row| times.y1[row].is_nan()).unwrap();
        return Err(Error::value(format!(
            "{bad_times} times are not positive, which this distribution needs, first at row {first}"
        )));
    }
    let y1: Vec<f64> = used.iter().map(|&row| times.y1[row]).collect();
    let y2: Vec<f64> = used.iter().map(|&row| times.y2[row]).collect();
    let status: Vec<u8> = used.iter().map(|&row| times.status[row]).collect();
    let offset: Option<Vec<f64>> = data
        .offset()
        .map(|o| used.iter().map(|&row| o[row]).collect());
    let weight: Vec<f64> = match data.weight() {
        Some(w) => used.iter().map(|&row| w[row]).collect(),
        None => vec![1.0; used.len()],
    };
    let stratum: Option<Vec<u32>> = data
        .stratum()
        .map(|codes| used.iter().map(|&row| codes[row]).collect());
    if let Some(codes) = &stratum {
        let mut seen = vec![false; n_strata];
        for &c in codes {
            seen[c as usize] = true;
        }
        if let Some(empty) = seen.iter().position(|&s| !s) {
            return Err(Error::no_information(format!(
                "stratum {empty} has no row with a positive weight"
            )));
        }
    }
    let n = used.len();
    // The Jacobian of the log transformation: an exact time t has the density
    // of ln t divided by t.
    let mut log_correction = 0.0;
    if dist.is_log() {
        for i in 0..n {
            if status[i] == 1 {
                log_correction -= weight[i] * y1[i];
            }
        }
    }

    let design = design_of(x, &used);
    let control = Control {
        max_iterations: *options.get_max_iterations(),
        tolerance: *options.get_tolerance(),
        toler_chol: *options.get_cholesky_tolerance(),
    };
    let ones = vec![1.0_f64; n];
    let meanonly = design.x.iter().all(|&v| v == 1.0) && p == 1;
    let intercept_problem = Problem {
        base,
        y1: &y1,
        y2: &y2,
        status: &status,
        weight: &weight,
        stratum: stratum.as_deref(),
        x: &ones,
        p: 1,
        offset: offset.as_deref(),
        n_scale,
        fixed_ls,
    };

    // Starting values: moments of the times, then a Newton fit of the
    // intercept alone when the model has more than that.
    let total_weight: f64 = weight.iter().sum();
    let centre_of_row = |i: usize| {
        if status[i] == 3 {
            0.5 * (y1[i] + y2[i])
        } else {
            y1[i]
        }
    };
    let mut mean = 0.0;
    for i in 0..n {
        mean += weight[i] * centre_of_row(i);
    }
    mean /= total_weight;
    let mut variance = 0.0;
    for i in 0..n {
        let d = centre_of_row(i) - mean;
        variance += weight[i] * d * d;
    }
    variance /= total_weight;
    let (_, scale_start) = base.start(mean, variance);
    let start_ls = fixed_ls.unwrap_or_else(|| math::ln(4.0 * scale_start) / 2.0);
    // One weighted least squares step on the working response, at the times.
    let working_step = |x_rows: &[f64], pp: usize, ls: &[f64]| -> Result<Vec<f64>> {
        let mut a = vec![0.0_f64; pp * pp];
        let mut b = vec![0.0_f64; pp];
        for i in 0..n {
            let s = stratum.as_ref().map_or(0, |c| c[i] as usize);
            let d = dist::row_derivs(
                base,
                status[i],
                y1[i],
                y2[i],
                centre_of_row(i),
                ls[if ls.len() == 1 { 0 } else { s }],
            );
            let wt = -d.g_ee * weight[i];
            let eta_i = centre_of_row(i) - offset.as_ref().map_or(0.0, |o| o[i]);
            let target = wt * eta_i + weight[i] * d.g_eta;
            if !(wt.is_finite() && target.is_finite()) {
                return Err(Error::value(
                    "the starting values are not finite; check the times against the \
                     distribution"
                        .to_owned(),
                ));
            }
            let row = &x_rows[i * pp..(i + 1) * pp];
            for c in 0..pp {
                b[c] += target * row[c];
                for e in 0..=c {
                    a[c * pp + e] += wt * row[c] * row[e];
                }
            }
        }
        for c in 0..pp {
            for e in 0..c {
                a[e * pp + c] = a[c * pp + e];
            }
        }
        // The matrix is not necessarily positive definite away from the
        // maximum, so a column with no usable pivot is left at zero.
        factorise(&mut a, pp, *options.get_cholesky_tolerance());
        ldl::solve(&a, pp, &mut b);
        Ok(b)
    };
    let (null_fit, start) = if meanonly {
        let intercept = working_step(&ones, 1, &[start_ls])?;
        let mut beta = intercept;
        beta.extend(std::iter::repeat_n(start_ls, n_scale));
        (None, beta)
    } else {
        let mut beta0 = working_step(&ones, 1, &[start_ls])?;
        beta0.extend(std::iter::repeat_n(start_ls, n_scale));
        let null_fit = newton(
            &intercept_problem,
            beta0,
            Control {
                max_iterations: 20,
                ..control
            },
        )?;
        let ls: Vec<f64> = if n_scale == 0 {
            vec![start_ls]
        } else {
            null_fit.beta[1..].to_vec()
        };
        let mut beta = working_step(&design.x, design.p, &ls)?;
        beta.extend(ls.iter().take(n_scale));
        (Some(null_fit), beta)
    };

    let problem = Problem {
        base,
        y1: &y1,
        y2: &y2,
        status: &status,
        weight: &weight,
        stratum: stratum.as_deref(),
        x: &design.x,
        p: design.p,
        offset: offset.as_deref(),
        n_scale,
        fixed_ls,
    };
    let fitted = newton(&problem, start, control)?;
    let q = p + n_scale;

    // The information on the scale of the iteration and its inverse.
    let mut factor = fitted.imat.clone();
    let nonneg = factorise(&mut factor, q, *options.get_cholesky_tolerance());
    let aliased: Vec<bool> = (0..p).map(|j| factor[j * q + j] == 0.0).collect();
    let scaled_variance = nonneg.then(|| ldl::inverse(&factor, q));

    // Back to the scale of the columns given.
    let mut coefficient: Vec<f64> = fitted.beta[..p].to_vec();
    let mut back = vec![0.0_f64; q * q];
    for a in 0..q {
        back[a * q + a] = 1.0;
    }
    if let Some((centre, divisor)) = &design.scaling {
        for j in 1..p {
            back[j * q + j] = 1.0 / divisor[j];
            back[j] = -centre[j] / divisor[j];
        }
        let mut original = vec![0.0_f64; p];
        for (a, value) in original.iter_mut().enumerate() {
            let mut sum = 0.0;
            for c in 0..p {
                sum += back[a * q + c] * coefficient[c];
            }
            *value = sum;
        }
        coefficient = original;
    }
    let variance_out: Vec<Option<f64>> = match &scaled_variance {
        None => vec![None; q * q],
        Some(v) => {
            let mut left = vec![0.0_f64; q * q];
            for a in 0..q {
                for d in 0..q {
                    let mut sum = 0.0;
                    for c in 0..q {
                        sum += back[a * q + c] * v[c * q + d];
                    }
                    left[a * q + d] = sum;
                }
            }
            let mut out = vec![0.0_f64; q * q];
            for a in 0..q {
                for b in 0..q {
                    let mut sum = 0.0;
                    for d in 0..q {
                        sum += left[a * q + d] * back[b * q + d];
                    }
                    out[a * q + b] = sum;
                }
            }
            let dead = |i: usize| i < p && aliased[i];
            (0..q * q)
                .map(|k| {
                    let (a, b) = (k / q, k % q);
                    (!dead(a) && !dead(b)).then(|| 0.5 * (out[a * q + b] + out[b * q + a]))
                })
                .collect()
        }
    };

    // The linear predictor of every row, from the scaled covariates as the
    // iteration saw them.
    let linear_predictors: Vec<f64> = (0..n_all)
        .map(|row| {
            let mut eta = 0.0;
            for j in 0..p {
                let value = match &design.scaling {
                    Some((centre, divisor)) => (x[(row, j)] - centre[j]) / divisor[j],
                    None => x[(row, j)],
                };
                eta += fitted.beta[j] * value;
            }
            if let Some(offset) = data.offset() {
                eta += offset[row];
            }
            eta
        })
        .collect();

    let log_scale = match fixed_ls {
        Some(ls) => vec![ls; n_strata],
        None => fitted.beta[p..].to_vec(),
    };
    let null_loglik = null_fit.map_or(fitted.loglik, |f| f.loglik) + log_correction;
    let rank = aliased.iter().filter(|&&a| !a).count();

    // The robust variance: the cluster totals of the weighted dfbeta rows,
    // `score' V` with `V` the model-based variance, and their cross-products.
    let clusters: Option<Vec<usize>> = data
        .cluster()
        .map(|codes| used.iter().map(|&row| codes[row] as usize).collect());
    let robust_variance = {
        let sums_of = scaled_variance.as_ref().and_then(|_| {
            let v: Vec<f64> = variance_out.iter().map(|e| e.unwrap_or(0.0)).collect();
            let groups = clusters.as_ref().map_or(0, |_| data.n_clusters());
            let mut totals = vec![0.0_f64; groups * q];
            let mut cross = vec![0.0_f64; q * q];
            let mut x_row = vec![0.0_f64; p];
            let mut dfbeta = vec![0.0_f64; q];
            for k in 0..n {
                let row = used[k];
                for (j, value) in x_row.iter_mut().enumerate() {
                    *value = x[(row, j)];
                }
                let stratum_k = stratum.as_ref().map_or(0, |c| c[k] as usize);
                robust::dfbeta_row(
                    &robust::RowInput {
                        base,
                        status: status[k],
                        y1: y1[k],
                        y2: y2[k],
                        eta: linear_predictors[row],
                        ls: log_scale[stratum_k],
                        stratum: stratum_k,
                        x: &x_row,
                        n_scale,
                    },
                    &v,
                    &mut dfbeta,
                );
                for d in &mut dfbeta {
                    *d *= weight[k];
                }
                if dfbeta.iter().any(|d| !d.is_finite()) {
                    return None;
                }
                match &clusters {
                    Some(c) => {
                        for (t, d) in totals[c[k] * q..(c[k] + 1) * q].iter_mut().zip(&dfbeta) {
                            *t += d;
                        }
                    }
                    None => {
                        for a in 0..q {
                            for b in 0..=a {
                                cross[a * q + b] += dfbeta[a] * dfbeta[b];
                            }
                        }
                    }
                }
            }
            for total in totals.chunks_exact(q) {
                for a in 0..q {
                    for b in 0..=a {
                        cross[a * q + b] += total[a] * total[b];
                    }
                }
            }
            for a in 0..q {
                for b in 0..a {
                    cross[b * q + a] = cross[a * q + b];
                }
            }
            Some(cross)
        });
        let dead = |i: usize| i < p && aliased[i];
        (0..q * q)
            .map(|k| {
                let (a, b) = (k / q, k % q);
                sums_of
                    .as_ref()
                    .filter(|_| !dead(a) && !dead(b))
                    .map(|m| m[k])
            })
            .collect::<Vec<Option<f64>>>()
    };
    let n_clusters = clusters.as_ref().map_or(n, |_| data.n_clusters());
    let column_means: Vec<f64> = (0..p)
        .map(|j| {
            let mut sum = 0.0;
            for row in 0..n_all {
                sum += x[(row, j)];
            }
            sum / n_all as f64
        })
        .collect();
    Ok(SurvregFit {
        coefficients: coefficient
            .iter()
            .zip(&aliased)
            .map(|(&c, &dead)| (!dead).then_some(c))
            .collect(),
        log_scale,
        scale_estimated: n_scale > 0,
        covariance: covariance::from_options(q, variance_out)?,
        robust_covariance: covariance::from_options(q, robust_variance)?,
        n_clusters,
        log_likelihood: fitted.loglik + log_correction,
        null_log_likelihood: null_loglik,
        outer_product_steps: fitted.outer_product_steps,
        rank,
        linear_predictors,
        column_means,
        t_df: options.get_df().copied(),
        n_rows: n_all,
        n_used: n,
        distribution: dist,
        n_strata,
        clustered: clusters.is_some(),
        sampling: false,
        naming: Naming::default(),
        level: Level::P95,
        diagnostics: Diagnostics::default().with_convergence(fitted.converged, fitted.iterations),
        basis: None,
    })
}
