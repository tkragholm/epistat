//! Absolute risk, the cumulative incidence of one cause, from cause-specific
//! Cox models, as `CSC` and `predict.CauseSpecificCox` of riskRegression.
//!
//! One Cox model is fitted for every cause, with the other causes as
//! censoring and a design matrix of its own ([`CauseSpecificCox::fit`], which
//! is [`Cox::fit`](crate::cox::Cox::fit) once per cause). The absolute risk of a
//! cause `k` for a subject with covariates `x` is read from the baseline
//! hazards of all the models ([`CauseSpecificCox::predict`]).
//!
//! # The estimate
//!
//! With $\theta_m = \exp(x_m^\top \beta_m)$ the risk score of the subject in
//! model $m$ (each model has its own columns) and $d\Lambda_m(s)$ the increment
//! of the baseline cumulative hazard of model $m$ at the event time $s$, the
//! cause-specific hazard of the subject is $\theta_m \thinspace d\Lambda_m(s)$. The grid
//! of event times $s_1 \lt s_2 \lt \dots$ is the union of the event times of all
//! causes, and a model has increment zero at a time of another cause. The
//! absolute risk of cause $k$ at time $t$ is
//!
//! $$
//! F_k(t \mid x) = \sum_{j:\thinspace s_j \le t} S(s_j^-) \thinspace \theta_k \thinspace d\Lambda_k(s_j),
//! $$
//!
//! the sum of the probability of being event free just before $s_j$, times the
//! hazard of cause $k$ there \[1, 2\]. The estimand is $F_k(t \mid x)$, the
//! probability of failing from cause $k$ by time $t$ with the other causes
//! competing. The baseline increments are those of
//! [`cox::basehaz`](crate::cox::basehaz) for the covariates at zero, with the
//! form that follows the ties of the fit: the Fleming-Harrington form for
//! Efron ties and the Breslow form otherwise, as `predictCox` of riskRegression
//! does. Rows of weight zero are left out of the baselines, and case weights
//! enter them as in `basehaz`.
//!
//! The probability of being event free is, with `product_limit` (the default of
//! `predict.CauseSpecificCox`),
//!
//! $$
//! S(s_j^-) = \prod_{l \lt j} \Bigl( 1 - \sum_m \theta_m \thinspace d\Lambda_m(s_l) \Bigr),
//! $$
//!
//! which is the Aalen-Johansen estimator with the model hazards, and without it
//! $S(s_j^-) = \exp\bigl(-\sum_m \theta_m \Lambda_m(s_{j-1})\bigr)$ with
//! $\Lambda_m$ the cumulative baseline hazard. [`SurvType::Survival`] models the event-free
//! survival directly, as `CSC(surv.type = "survival")`. There are two Cox
//! models, one for the cause (other causes censored) and one for the time to
//! any event, and $S$ is formed from the second alone: $1 - \theta \thinspace d\Lambda$
//! or $\exp(-\theta \Lambda)$ with its baseline.
//!
//! The risk is `None` at a time after the last follow-up time of the stratum
//! of the subject, where the baselines are not defined, as `NA` in R. It is 0
//! before the first event. Where the factor $1 - \sum_m \theta_m \thinspace d\Lambda_m$
//! of the product limit is negative, which a large risk score can make, $S$ is
//! not a probability, and the risk from that time on is `None`.
//!
//! # The standard error
//!
//! With `se` the standard error is the square root of the sum of the
//! squares of the influence function of the estimate over the subjects of the
//! fit, the infinitesimal-jackknife variance
//! $\widehat{\operatorname{Var}}(\hat F_k) = \sum_i \mathrm{IF}_ i(\hat F_k)^2$.
//! Every model contributes the influence function of its coefficients and of
//! its baseline hazard. For the coefficients, the influence function of
//! subject $i$ is $V u_i$, with $V$ the covariance of the fit (the robust one
//! when the fit has clusters) and $u_i$ the score residual of the Breslow
//! partial likelihood at the estimate. For the baseline, with $w_i$ the case
//! weight, $S_0(s)$ and $E(s)$ the sum of $w_i e_i$ and the weighted mean of
//! the covariates with those weights over the risk set at $s$,
//! $e_i = \exp(x_i^\top \beta)$, and $d_i$ the event indicator of the model,
//! the influence function of the increment of the cumulative hazard at $s$ is
//!
//! $$
//! \begin{aligned}
//! \mathrm{IF}_ i(d\Lambda(s)) = {} & -\mathrm{IF}_ i(\beta)^\top E(s) \thinspace d\Lambda(s) \cr
//! & + w_i \thinspace \frac{d_i \thinspace \mathbf{1}(T_i = s) {}-
//!   e_i \thinspace \mathbf{1}(a_i \lt s \le T_i) \thinspace d\Lambda(s)}{S_0(s)},
//! \end{aligned}
//! $$
//!
//! and that of the cumulative hazard is the sum of these over the event times
//! up to it. The risk set of a row with entry time $a_i$ is the times in
//! $(a_i, T_i]$, as in `coxph` with counting-process data, and the influence
//! function of a row is its case weight times the derivative of the estimate
//! with respect to the weight, as in the score residual that
//! $\mathrm{IF}_ i(\beta)$ is made of. The influence function of
//! $F_k(t \mid x)$ follows from $F_k = \sum_j S(s_j^-) \thinspace \theta_k \thinspace d\Lambda_k(s_j)$
//! by the chain rule over the coefficients and the baselines of every model,
//! with the derivative of the event-free survival $S(s_j^-)$ as follows.
//!
//! With the product limit, $S(s_j^-) = \prod_{l \lt j} (1 - h_l)$ with
//! $h_l = \sum_m \theta_m \thinspace d\Lambda_m(s_l)$, and the derivative is
//!
//! $$
//! d \log S(s_j^-) = -\sum_{l \lt j} \frac{d h_l}{1 - h_l},
//! $$
//!
//! so that every hazard increment of the subject enters with the weight
//! $1 / (1 - h_l)$. This is the derivative of the estimate, and it is the
//! default ([`InfluenceForm::Exact`]). Without the product limit
//! $S = \exp(-\sum_m \theta_m \Lambda_m)$, the weights are 1, and that is exact. riskRegression
//! uses the weights 1 for the product limit as well, which is the derivative of
//! the exponential form and a first-order approximation of the exact one
//! ([`InfluenceForm::Exponential`]). The two differ by the order of the total
//! hazard $h_l$: on the test data, the standard errors of the exponential form
//! are off by up to 2 per cent relative to the exact ones at the times tested
//! and by up to 4 per cent on the simulated data of the standardise tests, as
//! the numerical derivative of the estimate with respect to the case weight of
//! each subject shows (`tests/competing/standardise_checks.rs`). The exact derivative
//! is undefined where a factor $1 - h_l$ is 0, and the standard error is
//! then `None` from the time after it.
//!
//! The influence function is evaluated by prefix sums over the event times, in
//! shared sums that [`standardise`](crate::standardise) uses as well: the cost for one new row is $n$ per distinct time
//! of the result plus, for each model, the number of event times of the model
//! per distinct time of the result for the weights above, and the memory is
//! $O(n p + J)$ per model for the training rows and $O(T J)$ for the sums of
//! one row with $T$ times, not the $n$ by $J$ matrices of riskRegression.
//!
//! The standard error is that of case weights as sampling weights: a person of
//! weight $w$ is one unit of the influence function, $w$ times the derivative
//! of the estimate with respect to the weight. Integer weights give the
//! estimates of repeated rows, and a standard error whose square is
//! $\sum_i w_i^2 \delta_i^2$ where the repeated rows give
//! $\sum_i w_i \delta_i^2$, with $\delta_i$ the derivative. The fit of the coefficients with tied times is the Efron one
//! when the options say so, and the influence function is that of the Breslow
//! likelihood, as in riskRegression. An offset enters the risk score of the rows of the fit and
//! of each new row ([`NewRows::offset`]), measured from the mean offset of the
//! fit that the baseline is at.
//!
//! # Confidence limits
//!
//! With `se` the limits are those of `confint.predictCSC`: on the scale
//! given by [`RiskLimits`], by default the log-log scale,
//! $F^{\exp(\pm z \thinspace \mathrm{se} / (F \lvert \log F \rvert))}$ with $z$ the normal
//! quantile of the level. Without a standard
//! error there are no limits.
//!
//! # Where this differs from riskRegression
//!
//! - The influence function of the coefficients of riskRegression
//!   (`iidCox`) counts a time with several tied events once in the sum over
//!   the risk set, where the score residual counts it for each event. It
//!   differs from `dfbeta` of `coxph` with a Breslow fit by more than the size
//!   of `dfbeta` on tied data and agrees with it to `1e-16` without ties (see
//!   `tests/data/absrisk.R`). The score residual is used here, so the
//!   standard errors agree with riskRegression's without tied times and
//!   differ with them.
//! - With the product limit the standard error is that of the exact derivative,
//!   not riskRegression's first-order one. [`InfluenceForm::Exponential`]
//!   gives riskRegression's number, and the tests against R use it.
//! - riskRegression's `predictCox` refuses case weights. Here the baselines
//!   and the standard error take them.
//! - With entry times (counting-process data) riskRegression's standard error
//!   is not the derivative of the estimate: it differs by up to 30 per cent at
//!   early times on the test data (`tests/data/influence_ext.R`), shrinking
//!   later. The standard error here is the derivative, checked against refitted
//!   numerical derivatives, and its risks agree with `predictCox`.
//! - A model with no covariate has no fit here (`cox::fit` needs a column).
//!   riskRegression then extrapolates the risk beyond the last follow-up time
//!   when the last row is an event, and here the risk is `None` there.
//! - The cause-specific models share one stratification, that of the data.
//!   `CSC` lets each model have its own formula and strata.
//! - Confidence bands, `landmark` and the average of the influence function
//!   are not provided.
//!
//! # Agreement with R
//!
//! The tests give the functions the coefficients and the covariance matrices
//! that `coxph` returned, so that the differences are those of the prediction
//! and not of the fit. The tolerances are derived in the test.
//!
//! # References
//!
//! 1. Benichou J, Gail MH. Estimates of absolute cause-specific risk in cohort
//!    studies. Biometrics 1990;46(3):813-26. doi:10.2307/2532100
//! 2. Ozenne B, Sorensen AL, Scheike T, Torp-Pedersen C, Gerds TA.
//!    riskRegression: predicting the risk of an event using Cox regression
//!    models. R Journal 2017;9(2):440-60. doi:10.32614/RJ-2017-062
//! 3. Fleming TR, Harrington DP. Nonparametric estimation of the survival
//!    distribution in censored data. Commun Stat Theory Methods
//!    1984;13(20):2469-86. doi:10.1080/03610928408828837
//! 4. Beyersmann J, Allignol A, Schumacher M. Competing risks and multistate
//!    models with R. New York: Springer; 2012.

use core::fmt;

use epistat_core::StandardErrors;
use epistat_core::{
    CodeOrder, Diagnostics, FitError, FitPolicy, Fitted, Glance, Horizon, InputError, Level,
    Missing, Table,
};
use epistat_linalg::MatRef;
use epistat_linalg::design::Terms;
use epistat_stats::dist::normal;
use rayon::prelude::*;

use crate::bind::{self, Kept, Roles};
use crate::check::{check_lengths, refuse_non_finite};
use crate::cox::{Cox, CoxModelFit, CoxTies};
use crate::error::{Error, Result};
use crate::fitted::StrataLabels;
use crate::surv::Surv;
use crate::surv::{SurvBuf, SurvData};
use crate::timefix::TimeFix;

pub(crate) mod influence;
mod limits;

pub use influence::InfluenceForm;
use influence::{Baselines, Influence, ModelInput, Path, Shape};
pub use limits::RiskLimits;

pub(crate) mod engine;
pub(crate) use engine::*;
use epistat_kernels::math;

/// How the event-free survival is formed from the cause-specific hazards,
/// `product.limit` of `predict.CauseSpecificCox`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum EventFree {
    /// The product limit of one minus the hazard, `product.limit = TRUE`.
    #[default]
    ProductLimit,
    /// The exponential of minus the cumulative hazard,
    /// `product.limit = FALSE`.
    Exponential,
}

epistat_core::spec! {
    /// Cause-specific Cox models and the absolute risk of a cause they
    /// predict, R's `riskRegression::CSC(Hist(time, status) ~ terms, data)`
    /// and `predict(fit, newdata, times, cause)`: the outcome, the terms and
    /// the strata by column name, and the choices of the fit and of the
    /// prediction.
    ///
    /// [`fit`](Self::fit) gives a [`CscFit`], refused with the fit inside
    /// when a model did not converge or its likelihood is monotone and the
    /// policy does not accept it; [`CscFit::predict`] gives the absolute
    /// risk of new rows, given the fitted table again. Every model has the
    /// same terms and strata. See the [module documentation](self).
    ///
    /// ```no_run
    /// use epistat_core::Table;
    /// use epistat_survival::Surv;
    /// use epistat_survival::absrisk::Csc;
    ///
    /// # let data = Table::builder().build()?;
    /// # let new = Table::builder().build()?;
    /// let csc = Csc::new(Surv::right("time", "status"), "age");
    /// let fit = csc.fit(&data)?;
    /// let risk = fit.predict(&data, &new, &[5.0.into()], 1)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct Csc {
        required {
            /// The outcome: the exit time, the entry time for delayed
            /// entry, and the status, 0 censored and one code per cause.
            surv / get_surv: Surv, r "formula";
            /// The covariates of every model, built without an intercept.
            terms / get_terms: Terms as into, r "formula";
        }
        optional {
            /// How tied events enter the partial likelihoods.
            ties / get_ties: CoxTies = CoxTies::Efron, r "ties";
            /// What the second model is.
            surv_type / get_surv_type: SurvType = SurvType::Hazard, r "surv.type";
            /// The rule that makes times equal when they differ by rounding
            /// error; `survival::aeqSurv`'s by default.
            timefix / get_timefix: TimeFix = TimeFix::default(), r _;
            /// What the fit accepts of the models: non-convergence and a
            /// monotone likelihood.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// How the event-free survival is formed in a prediction.
            product_limit / get_product_limit: EventFree = EventFree::ProductLimit, r "product.limit";
            /// Whether a prediction has standard errors.
            se / get_se: StandardErrors = StandardErrors::None, r "se";
            /// How the standard error takes the derivative of the product
            /// limit.
            influence / get_influence: InfluenceForm = InfluenceForm::Exact, r _;
            /// The scale of the confidence limits of a prediction.
            limits / get_limits: RiskLimits = RiskLimits::LogLog, r "absRisk.transform";
            /// The level of the limits.
            level / get_level: Level = Level::P95, r "level";
            /// What a null in a column a role reads does.
            missing / get_missing: Missing = Missing::Error, r _;
            /// The order in which the strata are numbered.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the strata, shared by every model.
            strata / get_strata: String as into, r "formula";
        }
    }
}

impl Csc {
    fn roles(&self) -> Roles<'_> {
        Roles {
            surv: Some(self.get_surv()),
            strata: self.get_strata().map(String::as_str),
            order: *self.get_code_order(),
            terms: Some(self.get_terms()),
            ..Roles::default()
        }
    }

    fn options(&self) -> CscOptions {
        CscOptions {
            ties: *self.get_ties(),
            timefix: *self.get_timefix(),
            surv_type: *self.get_surv_type(),
        }
    }

    const fn n_models(&self, n_codes: u32) -> usize {
        match self.get_surv_type() {
            SurvType::Survival { .. } => 2,
            _ => n_codes as usize,
        }
    }

    /// The cause-specific models of `data`.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when a model did not converge or
    /// its likelihood is monotone and the policy does not accept it.
    /// [`FitError::Failed`] for a column that is missing, of the wrong kind
    /// or null, and the errors of the engine form
    /// [`CauseSpecificCox::fit`](crate::absrisk::CauseSpecificCox::fit).
    pub fn fit(&self, data: &Table<'_>) -> core::result::Result<CscFit, FitError<CscFit, Error>> {
        let roles = self.roles();
        let kept = Kept::rows(data, &roles.columns(), *self.get_missing(), None)?;
        let table = kept.table(data);
        let bound = bind::bind(&roles, table, None)?;
        let surv = bound.data()?;
        let design = bound
            .design()
            .ok_or_else(|| Error::internal("the specification has terms"))?;
        let n_models = self.n_models(surv.followup().n_codes());
        let designs = vec![design.x(); n_models];
        let model = CauseSpecificCox::fit(&surv, &designs, &self.options())?;
        let fits = model.fits().to_vec();
        let converged = fits.iter().all(|f| f.converged);
        let iterations = fits.iter().map(|f| f.iterations).max().unwrap_or(0);
        let separated: Vec<String> = fits
            .iter()
            .enumerate()
            .flat_map(|(m, f)| {
                f.diagnostics
                    .separated()
                    .unwrap_or_default()
                    .iter()
                    .map(move |c| format!("model {}: {c}", m + 1))
            })
            .collect();
        let mut diagnostics = Diagnostics::default().with_convergence(converged, iterations);
        if !separated.is_empty() {
            diagnostics = diagnostics.with_separation(separated);
        }
        let fit = CscFit {
            spec: self.clone(),
            fits,
            strata: bound.strata().map(|coded| {
                StrataLabels::of(
                    self.get_strata().map_or("", String::as_str),
                    *self.get_code_order(),
                    coded,
                )
            }),
            n_rows: data.n_rows(),
            n_used: surv.n_used(),
            diagnostics,
        };
        let result = bind::settle(fit, |f| &mut f.diagnostics, *self.get_policy());
        bind::finish(result, |mut fit| {
            kept.record(&mut fit.diagnostics);
            Ok(fit)
        })
    }
}

/// Cause-specific Cox models fitted by [`Csc`], which predict the absolute
/// risk of a cause given the table they were fitted to.
#[derive(Debug, Clone, PartialEq)]
pub struct CscFit {
    spec: Csc,
    fits: Vec<CoxModelFit>,
    strata: Option<StrataLabels>,
    n_rows: usize,
    n_used: usize,
    diagnostics: Diagnostics,
}

impl CscFit {
    /// The fit of each model: one per cause in the order of the codes, or
    /// the cause and the time to any event.
    #[must_use]
    pub fn fits(&self) -> &[CoxModelFit] {
        &self.fits
    }

    /// The absolute risk of `cause` by each of `horizons` for every row of
    /// `new`, as `predict.CauseSpecificCox(type = "absRisk")`, from the
    /// models fitted to `data`, which must be the table given to
    /// [`Csc::fit`].
    ///
    /// # Errors
    ///
    /// An input error for a column of `new` that is missing, of the wrong
    /// kind or null, a level of a factor or a stratum the fit did not have,
    /// a horizon in a unit the outcome does not state, `data` other than
    /// the fitted table, and the errors of
    /// [`CauseSpecificCox::predict`](crate::absrisk::CauseSpecificCox::predict).
    pub fn predict(
        &self,
        data: &Table<'_>,
        new: &Table<'_>,
        horizons: &[Horizon],
        cause: u32,
    ) -> Result<AbsoluteRisk> {
        let spec = &self.spec;
        let roles = spec.roles();
        let kept = Kept::rows(data, &roles.columns(), *spec.get_missing(), None)?;
        let table = kept.table(data);
        let bound = bind::bind(&roles, table, None)?;
        let surv = bound.data()?;
        let design = bound
            .design()
            .ok_or_else(|| Error::internal("the specification has terms"))?;
        let designs = vec![design.x(); self.fits.len()];
        let model =
            CauseSpecificCox::from_fits(&surv, &designs, self.fits.clone(), &spec.options())?;
        let (x, complete) = design.coding().apply_with_nulls(new)?;
        if let Some(row) = complete.iter().position(|&c| !c) {
            return Err(InputError::Domain {
                what: "new",
                value: f64::NAN,
                domain: "rows with a value in every column of the terms",
                row: Some(row),
            }
            .into());
        }
        let strata = self
            .strata
            .as_ref()
            .map(|labels| {
                labels
                    .codes(new)?
                    .into_iter()
                    .enumerate()
                    .map(|(row, code)| {
                        code.ok_or_else(|| {
                            Error::from(InputError::Domain {
                                what: "strata",
                                value: f64::NAN,
                                domain: "a stratum of the fit",
                                row: Some(row),
                            })
                        })
                    })
                    .collect::<Result<Vec<u32>>>()
            })
            .transpose()?;
        let new_designs = vec![x.as_ref(); self.fits.len()];
        let times = bind::horizon_times(horizons, bound.unit())?;
        model.predict(
            &NewRows {
                designs: &new_designs,
                stratum: strata.as_deref(),
                offset: None,
            },
            &times,
            cause,
            &RiskOptions {
                product_limit: *spec.get_product_limit(),
                se: *spec.get_se(),
                influence: *spec.get_influence(),
                limits: *spec.get_limits(),
                level: *spec.get_level(),
            },
        )
    }
}

impl Fitted for CscFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n_rows, self.n_used)
            .with_iterations(self.diagnostics.convergence().map(|c| c.iterations))
    }

    /// The coefficient tables of the models, one below the other, with a
    /// column `model` counting them from 1.
    fn to_table(&self) -> Table<'static> {
        let mut model = Vec::new();
        let mut term = Vec::new();
        let mut estimate = Vec::new();
        let mut se = Vec::new();
        for (m, fit) in self.fits.iter().enumerate() {
            let names = fit.names.clone().unwrap_or_else(|| {
                epistat_core::Coefficients::positional_names(fit.coefficients.len())
            });
            for (k, name) in names.into_iter().enumerate() {
                model.push((m + 1) as u64);
                term.push(name);
                estimate.push(fit.coefficients.get(k).copied().flatten());
                se.push(fit.se.get(k).copied().flatten());
            }
        }
        Table::builder()
            .col("model", model)
            .col("term", term)
            .col("estimate", epistat_core::Col::from_options(&estimate))
            .col("se", epistat_core::Col::from_options(&se))
            .build()
            .expect("the columns have one length and distinct names")
    }
}

impl fmt::Display for CscFit {
    /// Each model in turn.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Cause-specific Cox models, n = {} ({} used)",
            self.n_rows, self.n_used
        )?;
        for (m, fit) in self.fits.iter().enumerate() {
            write!(f, "\n\nModel {}:\n{fit}", m + 1)?;
        }
        if !self.diagnostics.is_clean() {
            write!(f, "\n{}", self.diagnostics)?;
        }
        Ok(())
    }
}

impl fmt::Display for AbsoluteRisk {
    /// The shape of the prediction.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Absolute risk of {} rows at {} times",
            self.n_rows, self.n_times
        )
    }
}

impl AbsoluteRisk {
    /// One row per new row and time: `row`, `time`, the position of the
    /// time, `risk`, `se`, `lower` and `upper`, null where undefined.
    ///
    /// # Panics
    ///
    /// Never: the columns have one length and distinct names.
    #[must_use]
    pub fn to_table(&self) -> Table<'static> {
        let n = self.risk.len();
        let width = self.n_times.max(1);
        let none = vec![None; n];
        let col = |v: &Option<Vec<Option<f64>>>| {
            epistat_core::Col::from_options(v.as_ref().unwrap_or(&none))
        };
        Table::builder()
            .col(
                "row",
                (0..n).map(|k| (k / width) as u64).collect::<Vec<u64>>(),
            )
            .col(
                "time",
                (0..n).map(|k| (k % width) as u64).collect::<Vec<u64>>(),
            )
            .col("risk", epistat_core::Col::from_options(&self.risk))
            .col("se", col(&self.se))
            .col("lower", col(&self.lower))
            .col("upper", col(&self.upper))
            .build()
            .expect("the columns have one length and distinct names")
    }
}

/// What the second model of `CSC` is, `surv.type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum SurvType {
    /// One model for every cause. The event-free survival is formed from all
    /// the cause-specific hazards.
    #[default]
    Hazard,
    /// Two models: one for the given cause, with the other causes censored,
    /// and one for the time to any event, from which the event-free survival is
    /// formed. Risks can be predicted for this cause only.
    Survival {
        /// The event code of the cause.
        cause: u32,
    },
}

impl Default for CscOptions {
    fn default() -> Self {
        Self {
            ties: CoxTies::Efron,
            timefix: TimeFix::default(),
            surv_type: SurvType::Hazard,
        }
    }
}

/// Cause-specific Cox models with the data and the designs they were fitted
/// on.
///
/// With [`SurvType::Hazard`] there is one model per event code of the data, in
/// the order of the codes. With [`SurvType::Survival`] the first is the model of
/// the cause and the second the model of the time to any event.
#[derive(Debug)]
pub struct CauseSpecificCox<'a> {
    data: SurvData<'a>,
    overall: Option<SurvBuf>,
    designs: Vec<MatRef<'a, f64>>,
    fits: Vec<CoxModelFit>,
    options: Vec<Cox>,
    surv_type: SurvType,
}

/// The new rows to predict for.
#[derive(Debug, Clone, Copy)]
pub struct NewRows<'a> {
    /// The covariates of each model, in the order of the models, one row per
    /// new row. The columns follow the design the model was fitted on.
    pub designs: &'a [MatRef<'a, f64>],
    /// The caller's stratum code of each row, required when the data has
    /// strata and not read otherwise.
    pub stratum: Option<&'a [u32]>,
    /// The offset of each new row, in every model, as `offset()` of the formula
    /// has it for new data. Zero when absent. It is an error for models fitted
    /// without an offset.
    pub offset: Option<&'a [f64]>,
}

impl Default for RiskOptions {
    fn default() -> Self {
        Self {
            product_limit: EventFree::ProductLimit,
            se: StandardErrors::None,
            influence: InfluenceForm::Exact,
            limits: RiskLimits::LogLog,
            level: Level::default(),
        }
    }
}

/// The absolute risks of [`CauseSpecificCox::predict`].
///
/// Every table has `n_rows` rows and `n_times` columns, stored by row. A value
/// is `None` after the last follow-up time of the stratum of the row and where
/// it is undefined.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct AbsoluteRisk {
    pub(crate) n_rows: usize,
    pub(crate) n_times: usize,
    pub(crate) risk: Vec<Option<f64>>,
    pub(crate) se: Option<Vec<Option<f64>>>,
    pub(crate) lower: Option<Vec<Option<f64>>>,
    pub(crate) upper: Option<Vec<Option<f64>>>,
}

impl AbsoluteRisk {
    /// The number of new rows.
    #[must_use]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// The number of times.
    #[must_use]
    pub const fn n_times(&self) -> usize {
        self.n_times
    }

    /// The absolute risk of the cause.
    #[must_use]
    pub fn risk(&self) -> &[Option<f64>] {
        &self.risk
    }

    /// The standard error, with `se`.
    #[must_use]
    pub fn se(&self) -> Option<&[Option<f64>]> {
        self.se.as_deref()
    }

    /// The lower confidence limit, with `se` and limits other than
    /// `RiskLimits::None`.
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

impl<'a> CauseSpecificCox<'a> {
    /// Fit the cause-specific models, as `CSC`.
    ///
    /// `designs` has one matrix per event code of `data` for
    /// [`SurvType::Hazard`], the matrix of code `k` in position `k - 1`, and two
    /// for [`SurvType::Survival`], the cause and then the time to any event.
    /// Each matrix has one row per row of `data` and a column per covariate, and
    /// no column for the stratum, which is that of `data`.
    ///
    /// # Errors
    ///
    /// An input error as for [`Cox::fit`](crate::cox::Cox::fit), for a number of
    /// designs other than the models need, for a data set with a single event
    /// code, and for a cause outside the codes.
    pub fn fit(
        data: &SurvData<'a>,
        designs: &[MatRef<'a, f64>],
        opts: &CscOptions,
    ) -> Result<Self> {
        let plan = Plan::new(data, designs, opts)?;
        let mut fits = Vec::with_capacity(plan.options.len());
        for (m, options) in plan.options.iter().enumerate() {
            let fit = match (&plan.overall, m) {
                (Some(buf), 1) => crate::cox::fit(&buf.as_data(), designs[m], options)?,
                _ => crate::cox::fit(&plan.data, designs[m], options)?,
            };
            fits.push(fit);
        }
        Ok(plan.into_model(designs, fits))
    }

    /// The models from fits made elsewhere, for example from
    /// [`Cox::fit`](crate::cox::Cox::fit), with coefficients and covariances that
    /// are not the ones [`fit`](Self::fit) would give.
    ///
    /// `fits` is in the order of the designs, as for [`fit`](Self::fit), and
    /// each must have been fitted on `data` and its design with `opts`.
    ///
    /// # Errors
    ///
    /// An input error as for [`fit`](Self::fit), and for a number of fits
    /// other than the number of designs.
    pub fn from_fits(
        data: &SurvData<'a>,
        designs: &[MatRef<'a, f64>],
        fits: Vec<CoxModelFit>,
        opts: &CscOptions,
    ) -> Result<Self> {
        let plan = Plan::new(data, designs, opts)?;
        check_lengths(&[("designs", designs.len()), ("fits", fits.len())])?;
        plan.check_fits(data, designs, &fits)?;
        Ok(plan.into_model(designs, fits))
    }

    /// The fit of each model, in the order of the designs.
    #[must_use]
    pub fn fits(&self) -> &[CoxModelFit] {
        &self.fits
    }

    /// Predict the absolute risk of `cause` at `times` for the new rows, as
    /// `predict.CauseSpecificCox` with `type = "absRisk"`.
    ///
    /// `times` need not be sorted and may repeat. The result has one column per
    /// time in the order given. See the module documentation for the estimate,
    /// the standard error and the limits.
    ///
    /// # Errors
    ///
    /// An input error when `cause` is outside the codes of the data or, for
    /// [`SurvType::Survival`], is not the cause of the fit, when a time or a new
    /// covariate is not finite, when the new designs do not match the models in
    /// number or in columns, when a new stratum is not one of the data or is
    /// missing for data with strata, when a model has a coefficient that is
    /// `None` (drop the aliased column), when a risk score is not finite, and with `se` for a covariance
    /// that is not defined.
    pub fn predict(
        &self,
        new: &NewRows<'_>,
        times: &[f64],
        cause: u32,
        opts: &RiskOptions,
    ) -> Result<AbsoluteRisk> {
        let ctx = self.context(new, times, cause, opts)?;
        let n_rows = new.designs[0].nrows();
        let n_times = times.len();
        let influence = if opts.se.computed() {
            Some(Influence::new(&self.inputs(), &ctx.base)?)
        } else {
            None
        };
        let per_row: Vec<Row> = (0..n_rows)
            .into_par_iter()
            .map(|r| ctx.row(r, new, times, influence.as_ref()))
            .collect();
        let mut risk = Vec::with_capacity(n_rows * n_times);
        let mut std_err = opts
            .se
            .computed()
            .then(|| Vec::with_capacity(n_rows * n_times));
        for row in &per_row {
            risk.extend_from_slice(&row.risk);
            if let Some(out) = std_err.as_mut() {
                out.extend_from_slice(&row.se);
            }
        }
        let (lower, upper) = match &std_err {
            Some(se) if opts.limits != RiskLimits::None => {
                let z = normal::quantile(opts.level.upper_probability());
                let (lo, up) = limits::limits(&risk, se, opts.limits, z);
                (Some(lo), Some(up))
            }
            _ => (None, None),
        };
        Ok(AbsoluteRisk {
            n_rows,
            n_times,
            risk,
            se: std_err,
            lower,
            upper,
        })
    }
}

/// The checked inputs of a fit.
struct Plan<'a> {
    data: SurvData<'a>,
    overall: Option<SurvBuf>,
    options: Vec<Cox>,
    surv_type: SurvType,
}

impl<'a> Plan<'a> {
    fn new(data: &SurvData<'a>, designs: &[MatRef<'a, f64>], opts: &CscOptions) -> Result<Self> {
        let fixed = data.clone().with_timefix(opts.timefix)?;
        let n_codes = fixed.followup().n_codes();
        if n_codes < 2 {
            return Err(Error::not_applicable(
                "data: absolute risk needs competing causes, so the status needs at least two codes",
            ));
        }
        let expected = match opts.surv_type {
            SurvType::Hazard => n_codes as usize,
            SurvType::Survival { cause } => {
                if cause == 0 || cause > n_codes {
                    return Err(Error::out_of_range(format!(
                        "cause {cause} is outside 1..={n_codes}"
                    )));
                }
                2
            }
        };
        check_lengths(&[("models", expected), ("designs", designs.len())])?;
        let base = Cox::engine().ties(opts.ties).timefix(opts.timefix);
        let (overall, options) = match opts.surv_type {
            SurvType::Hazard => (
                None,
                (1..=n_codes)
                    .map(|code| (base.clone()).with_cause(Some(code)))
                    .collect(),
            ),
            SurvType::Survival { cause } => {
                let buf = overall_data(&fixed)?;
                // The times of the buffer are fixed already.
                let any = base.clone().with_cause(None).timefix(TimeFix::Exact);
                (Some(buf), vec![(base).with_cause(Some(cause)), any])
            }
        };
        Ok(Self {
            data: fixed,
            overall,
            options,
            surv_type: opts.surv_type,
        })
    }

    /// Check that each fit is the Cox fit of its slot: of its design, on the
    /// data as given or with the tie rule applied, for the cause of the slot
    /// and with the ties of the options.
    fn check_fits(
        &self,
        data: &SurvData<'_>,
        designs: &[MatRef<'a, f64>],
        fits: &[CoxModelFit],
    ) -> Result<()> {
        let overall = self.overall.as_ref().map(SurvBuf::as_data);
        for (k, ((fit, design), options)) in fits.iter().zip(designs).zip(&self.options).enumerate()
        {
            let candidates: Vec<&SurvData<'_>> = match (&overall, k) {
                (Some(overall), 1) => vec![overall],
                _ => vec![data, &self.data],
            };
            fit.check_slot(
                &candidates,
                *design,
                options.get_cause().copied(),
                *options.get_ties(),
                &format!("fit {k}"),
            )?;
        }
        Ok(())
    }

    fn into_model(
        self,
        designs: &[MatRef<'a, f64>],
        fits: Vec<CoxModelFit>,
    ) -> CauseSpecificCox<'a> {
        CauseSpecificCox {
            data: self.data,
            overall: self.overall,
            designs: designs.to_vec(),
            fits,
            options: self.options,
            surv_type: self.surv_type,
        }
    }
}

/// The data with every event as the event, for the model of the time to any
/// event.
pub(crate) fn overall_data(data: &SurvData<'_>) -> Result<SurvBuf> {
    let surv = data.followup();
    let status: Vec<i32> = surv.status().iter().map(|&s| i32::from(s != 0)).collect();
    let mut builder = SurvBuf::builder(surv.stop().to_vec(), status);
    if let Some(start) = surv.start() {
        builder = builder.entry(start.to_vec());
    }
    if let Some(weight) = data.weight() {
        builder = builder.weights(weight.to_vec());
    }
    if let Some(offset) = data.offset() {
        builder = builder.offset(offset.to_vec());
    }
    if let Some(stratum) = data.stratum() {
        builder = builder.strata(stratum.to_vec());
    }
    if let Some(cluster) = data.cluster() {
        builder = builder.cluster(cluster.to_vec());
    }
    builder.build()
}

/// Everything the prediction of the rows reads.
struct Context {
    base: Baselines,
    /// Which model is the cause, and the models that form the survival.
    cause_model: usize,
    survival_models: Vec<usize>,
    /// The dense stratum of each new row.
    row_stratum: Vec<usize>,
    /// The risk score of each new row in each model, row-major.
    theta: Vec<f64>,
    product_limit: bool,
    form: InfluenceForm,
}

/// One new row: the risks and the standard errors at the times given.
struct Row {
    risk: Vec<Option<f64>>,
    se: Vec<Option<f64>>,
}

impl CauseSpecificCox<'_> {
    fn model_data(&self, m: usize) -> SurvData<'_> {
        match (&self.overall, m) {
            (Some(buf), 1) => buf.as_data(),
            _ => self.data.clone(),
        }
    }

    /// The models as the baselines and the influence functions read them.
    fn inputs(&self) -> Vec<ModelInput<'_>> {
        (0..self.fits.len())
            .map(|m| ModelInput {
                data: self.model_data(m),
                x: self.designs[m],
                fit: &self.fits[m],
                options: self.options[m].clone(),
            })
            .collect()
    }

    fn context(
        &self,
        new: &NewRows<'_>,
        times: &[f64],
        cause: u32,
        opts: &RiskOptions,
    ) -> Result<Context> {
        refuse_non_finite(times, "times")?;
        let n_codes = self.data.followup().n_codes();
        if cause == 0 || cause > n_codes {
            return Err(Error::out_of_range(format!(
                "cause {cause} is outside 1..={n_codes}"
            )));
        }
        let (cause_model, survival_models) = match self.surv_type {
            SurvType::Hazard => ((cause - 1) as usize, (0..self.fits.len()).collect()),
            SurvType::Survival { cause: fitted } => {
                if cause != fitted {
                    return Err(Error::out_of_range(format!(
                        "cause {cause}: the models were fitted for cause {fitted}"
                    )));
                }
                (0, vec![1])
            }
        };
        check_lengths(&[
            ("models", self.fits.len()),
            ("new designs", new.designs.len()),
        ])?;
        let rows = new.designs[0].nrows();
        for (m, d) in new.designs.iter().enumerate() {
            if d.nrows() != rows {
                return Err(Error::mismatch(format!(
                    "new designs: model {m} has {} rows against {rows}",
                    d.nrows()
                )));
            }
            if d.ncols() != self.designs[m].ncols() {
                return Err(Error::mismatch(format!(
                    "new designs: model {m} has {} columns, the model has {}",
                    d.ncols(),
                    self.designs[m].ncols()
                )));
            }
            for i in 0..rows {
                for j in 0..d.ncols() {
                    if !d[(i, j)].is_finite() {
                        return Err(InputError::NotFinite {
                            what: "new designs",
                            row: i,
                            column: Some(j),
                        }
                        .into());
                    }
                }
            }
        }
        let levels = self.data.stratum_levels().map(|l| l.to_vec());
        if levels.is_some() {
            match new.stratum {
                Some(codes) => {
                    check_lengths(&[("new designs", rows), ("new stratum", codes.len())])?;
                }
                None => {
                    return Err(Error::missing("new stratum: required, the data has strata"));
                }
            }
        }
        // The baselines at zero covariates, as predictCox(centered = FALSE).
        let base = Baselines::new(&self.inputs())?;
        let row_stratum = match (&levels, new.stratum) {
            (Some(levels), Some(codes)) => codes
                .iter()
                .map(|code| {
                    levels.binary_search(code).map_err(|_| {
                        Error::out_of_range(format!(
                            "new stratum: {code} is not a stratum of the data"
                        ))
                    })
                })
                .collect::<Result<Vec<usize>>>()?,
            _ => vec![0; rows],
        };
        if let Some(offset) = new.offset {
            check_lengths(&[("new designs", rows), ("new offset", offset.len())])?;
            refuse_non_finite(offset, "new offset")?;
            if self.data.offset().is_none() {
                return Err(Error::fit(
                    "new offset: the models were fitted without an offset",
                ));
            }
        }
        let mut theta = Vec::with_capacity(rows * base.models.len());
        for r in 0..rows {
            for (m, model) in base.models.iter().enumerate() {
                let mut eta = 0.0;
                for (a, b) in model.beta.iter().enumerate() {
                    eta += new.designs[m][(r, a)] * b;
                }
                if self.data.offset().is_some() {
                    eta += new.offset.map_or(0.0, |o| o[r]) - model.offset_centre;
                }
                let value = math::exp(eta);
                if !value.is_finite() {
                    return Err(Error::undefined(
                        "risk score",
                        format!(
                            "new designs: the risk score of row {r} in model {m} is not finite"
                        ),
                    ));
                }
                theta.push(value);
            }
        }
        Ok(Context {
            base,
            cause_model,
            survival_models,
            row_stratum,
            theta,
            product_limit: opts.product_limit == EventFree::ProductLimit,
            form: opts.influence,
        })
    }
}

impl Context {
    fn n_models(&self) -> usize {
        self.base.models.len()
    }

    fn theta_of(&self, r: usize) -> &[f64] {
        &self.theta[r * self.n_models()..(r + 1) * self.n_models()]
    }

    fn row(
        &self,
        r: usize,
        new: &NewRows<'_>,
        times: &[f64],
        influence: Option<&Influence>,
    ) -> Row {
        let s = self.row_stratum[r];
        let grid = &self.base.grid;
        let path = self.base.path(
            self.theta_of(r),
            s,
            grid.len(),
            &self.survival_models,
            self.cause_model,
            self.product_limit,
            influence.is_some() && self.form == InfluenceForm::Exact,
        );
        let counts: Vec<Option<usize>> = times
            .iter()
            .map(|&t| (t <= self.base.last_time[s]).then(|| grid.partition_point(|&g| g <= t)))
            .collect();
        let risk: Vec<Option<f64>> = counts
            .iter()
            .map(|c| match *c {
                Some(0) => Some(0.0),
                Some(count) if count <= path.valid => Some(path.cif[count - 1]),
                _ => None,
            })
            .collect();
        let std_err = influence.map_or_else(Vec::new, |inf| {
            let x: Vec<Vec<f64>> = new
                .designs
                .iter()
                .map(|d| (0..d.ncols()).map(|a| d[(r, a)]).collect())
                .collect();
            let mut needed: Vec<usize> = counts
                .iter()
                .flatten()
                .copied()
                .filter(|&c| c > 0 && c <= path.std_valid)
                .collect();
            needed.sort_unstable();
            needed.dedup();
            let values = self.row_std_err(inf, s, self.theta_of(r), &x, &path, &needed);
            counts
                .iter()
                .map(|c| match *c {
                    Some(0) => Some(0.0),
                    Some(count) if count <= path.std_valid => {
                        needed.binary_search(&count).ok().map(|i| values[i])
                    }
                    _ => None,
                })
                .collect()
        });
        Row { risk, se: std_err }
    }

    /// The standard error of the risk of the row at each of the positive
    /// counts `needed` of grid times, sorted: the square root of the sum of the
    /// squares of the influence function over the training rows.
    fn row_std_err(
        &self,
        inf: &Influence,
        s: usize,
        theta: &[f64],
        x: &[Vec<f64>],
        path: &Path,
        needed: &[usize],
    ) -> Vec<f64> {
        if needed.is_empty() {
            return Vec::new();
        }
        let shape = Shape::new(
            &self.base,
            inf,
            self.cause_model,
            &self.survival_models,
            needed,
        );
        let mut acc = shape.new_acc();
        let mut scratch = shape.new_scratch();
        shape.add_row(&mut acc, 1.0, s, path, theta, x, &mut scratch);
        shape.finish(&mut acc);
        (0..needed.len())
            .map(|u| {
                let mut total = 0.0;
                for i in 0..inf.count_le.len() {
                    let value = shape.model_part(&acc, i, u);
                    total += value * value;
                }
                total.sqrt()
            })
            .collect()
    }
}
