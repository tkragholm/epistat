//! Survival and multi-state methods: Cox regression, the Fine-Gray model for
//! competing risks, the Aalen-Johansen estimator, state occupation in a
//! multi-state process and the Titman-Putter test of the Markov property.
//!
//! The estimators of the common analyses are specifications that read a
//! [`Table`](epistat_core::Table) by column name: [`Cox`](cox::Cox),
//! [`FineGray`](fine_gray::FineGray), [`Survfit`](survfit::Survfit),
//! [`AalenJohansen`](aalen_johansen::AalenJohansen),
//! [`Multistate`](multistate::Multistate) and
//! [`Expected`](ratetable::Expected). The outcome is a [`Surv`]: the exit
//! and entry time, the event column and the time unit. A model is refused
//! with the fit inside the error when it did not converge or its likelihood
//! is monotone, unless its policy accepts that, and curves come back as one
//! [`Curve`](epistat_core::Curve). Each specification also fits a
//! [`SurvData`], the checked columns of a follow-up table, through
//! `fit_data`, the path the other estimators of the crate still take with
//! a design matrix.
//!
//! Every estimator gives the same bits on the same input, whatever the
//! number of threads. Where an estimator bootstraps, the caller gives a
//! [`Bootstrap`] with a root seed, and replicate `r` depends on
//! `replicate_seed(seed, r)` only, through [`epistat_rng`]. Invalid input is
//! an [`Error`] of kind input; confidence levels are a [`Level`].
//!
//! A Cox model with its hazard ratio, Kaplan-Meier curves by arm, and the
//! Fine-Gray model and Aalen-Johansen incidence of a cause with a competing
//! event:
//!
//! ```
//! use epistat_survival::prelude::*;
//!
//! // Twelve persons in two arms: the time of the first event or of
//! // censoring, and the status, 1 for the event of interest, 2 for a
//! // competing event and 0 for censoring.
//! let time = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0];
//! let status = [1, 0, 1, 2, 1, 1, 0, 2, 1, 0, 1, 0];
//! let event: Vec<i32> = status.iter().map(|&s| i32::from(s == 1)).collect();
//! let arm = ["a", "b", "a", "b", "a", "b", "a", "b", "a", "b", "b", "a"];
//! let data = Table::builder()
//!     .f64("time", &time)
//!     .i32("status", &status)
//!     .i32("event", &event)
//!     .text("arm", &arm)
//!     .build()?;
//!
//! // The cause-specific hazard of cause 1, the competing event censored.
//! let cox = Cox::new(Surv::right().time("time").event("status"))
//!     .cause(1)
//!     .terms(Terms::new().factor("arm"))
//!     .fit(&data)?;
//! let hazard_ratio = cox.ratio("arm[b]")?;
//! assert!(hazard_ratio.estimate > 0.0);
//!
//! // Kaplan-Meier curves of the event of interest, read at time 5.
//! let km = Survfit::new(Surv::right().time("time").event("event"))
//!     .groups("arm")
//!     .fit(&data)?;
//! assert_eq!(km.at(Horizon::new(5.0)?)?.len(), 2);
//!
//! // Both causes: the subdistribution hazard of cause 1 and the incidence.
//! let both = Surv::right().time("time").event("status");
//! let fine_gray = FineGray::new(both.clone(), 1)
//!     .terms(Terms::new().factor("arm"))
//!     .fit(&data)?;
//! assert!(fine_gray.ratio("arm[b]").is_ok());
//! let incidence = AalenJohansen::new(both).fit(&data)?;
//! assert_eq!(incidence.states(), ["1", "2"]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Contents
//!
//! - [`absrisk`]: the absolute risk of a cause from cause-specific Cox models, with
//!   an influence-function standard error and confidence limits, as riskRegression's
//!   `CSC` and `predict.CauseSpecificCox`.
//! - [`aipw`]: the risk by a time with right censoring under each of two
//!   treatments by augmented inverse probability weighting, as riskRegression's
//!   `ate`, with an influence-function standard error and an optional grid for
//!   the integral of the augmentation.
//! - [`concordance`]: Harrell's C and its relatives for a numeric score, with weights,
//!   strata, delayed entry, time weights and an infinitesimal jackknife variance.
//! - [`cox`]: Cox regression on a design matrix, with Breslow or
//!   Efron or exact ties, delayed entry, strata, case weights, offsets, starting values
//!   and iteration limits, a cluster-robust variance, and the Wald, score and
//!   likelihood-ratio tests of the coefficients, its residuals as `residuals.coxph`,
//!   the test of proportional hazards of `cox.zph`, and time-transform
//!   covariates as `coxph(tt = )` ([`cox::fit_tt`]).
//! - [`casecohort`]: the Cox model of a case-cohort study with the variance of the sampling of the
//!   subcohort, by the five methods of `survival::cch`.
//! - [`clogit`]: conditional logistic regression for matched sets, as `clogit`,
//!   with the exact partial likelihood of [`cox`] by default.
//! - [`informative`]: the matched sets and strata that carry information about
//!   a covariate, and their counts.
//! - [`fine_gray`]: the Fine-Gray model on a design matrix, fitted by a sweep
//!   over the event times with censoring strata, and its weighted rows as
//!   `survival::finegray` writes them.
//! - [`flexpar`]: flexible parametric survival models of Royston and Parmar, a restricted
//!   cubic spline in log time on the log cumulative hazard, log cumulative odds or probit
//!   scale, with time-varying effects, delayed entry, case weights and cluster-robust
//!   variance, and survivor, hazard and cumulative hazard curves and contrasts with
//!   delta-method limits, as `flexsurv::flexsurvspline` and `rstpm2::stpm2`.
//! - [`frailty`]: shared gamma frailty Cox models by penalised partial likelihood, with
//!   theta from the profile marginal likelihood or by `coxph`'s own search, the variance
//!   from the whole information and from its diagonal form, and the EM algorithm as an
//!   alternative fit, as `coxph` with `frailty()`; and in [`frailty::lognormal`]
//!   the shared log-normal frailty by the Laplace approximation of the integrated
//!   partial likelihood, as `coxme` with `(1 | id)`.
//! - [`aalen_johansen`]: cumulative incidence under competing risks with
//!   groups, weights and delayed entry, its infinitesimal jackknife standard
//!   errors, and a clustered bootstrap of the incidence in two arms over many
//!   cells.
//! - [`multistate`]: occupation probabilities of a multi-state process by the
//!   product integral, their infinitesimal jackknife standard errors, and their
//!   clustered bootstrap.
//! - [`ncc`]: nested case-control data with Samuelsen's inverse probability weights, the weighted Cox
//!   fit with a robust variance and the absolute risk, as `multipleNCC`.
//! - [`msreg`]: Cox regression for a multi-state process, a hazard for each transition with
//!   coefficients specific to a transition or shared, as `coxph` with a multi-state outcome,
//!   and the cumulative hazards and transition probabilities of a covariate profile, as
//!   `msfit` and `probtrans` of `mstate`.
//! - [`markov`]: the landmark test of the Markov property.
//! - [`lowlevel`]: steps of the estimators for callers that accumulate the same
//!   sums themselves: one Aalen-Johansen step, the integral of an occupation
//!   curve, codes of a float column. A supported API, with the same bits as
//!   the estimators that use them.
//! - [`metrics`]: redistribute-to-the-right weights, the Brier score, the IPCW
//!   Brier score and index of prediction accuracy, the time-dependent AUC and
//!   calibration by risk group, as `rttright`, `brier`, `riskRegression::Score`
//!   and `timeROC`, with a Cox model for the censoring times, contrasts between
//!   models, and calibration by pseudo-values.
//!   Royston and Sauerbrei's D with the measures of Kent and O'Quigley and of
//!   Gonen and Heller, as `royston`.
//! - [`survfit`]: Kaplan-Meier and Nelson-Aalen curves for single-event data with
//!   standard errors, confidence limits, quantiles and restricted means, read at chosen
//!   times as `summary.survfit(times = )` with the starting point of `survfit0`.
//! - [`pseudo`]: pseudo-observations of survival, cumulative incidence, restricted
//!   means and cumulative hazards from the infinitesimal or the exact jackknife, as
//!   `survival::pseudo` and the `pseudo` package, of a multi-state process (state
//!   occupation, time in state, transition hazards), by inverse probability of
//!   censoring weighting with a Cox model of the censoring, as `eventglm`, and
//!   generalised estimating equations on them.
//! - [`rmst`]: restricted mean survival time and time lost in two groups with their
//!   difference and ratios, and their regression on covariates, as `survRM2::rmst2`.
//! - [`sccs`]: the self-controlled case series, its conditional Poisson likelihood with robust
//!   variance and the cutting of follow-up into pieces of age band, season, calendar period and
//!   the risk windows of several exposures, as `SCCS::standardsccs`; the semiparametric fit, the
//!   fit for event-dependent exposures and the sample size, as `semisccs`, `eventdepenexp` and
//!   `samplesize`.
//! - [`crossover`]: the hazard and referent windows of the case-crossover, case-time-control and
//!   case-case-time-control designs, time-stratified in calendar, fixed or given strata, the
//!   sampling of control persons, and the exposure in each window, for [`clogit`].
//! - [`pyears`]: person-time and event counts in the cells of factors and
//!   time-dependent cut points such as age and calendar period.
//! - [`ratetable`]: a table of reference hazards by age, sex and calendar year, and the
//!   events expected in a cohort that had them, as `survival::ratetable` and
//!   `pyears(expect = "event")`.
//! - [`relsurv`]: net survival by Ederer II and Pohar Perme with variances, by group, exactly or
//!   on a time grid, relative survival by Ederer I and Hakulinen, and the piecewise-constant
//!   excess hazard model, from the reference hazards of a [`ratetable`], as `relsurv::rs.surv`
//!   and `popEpi::relpois`; the expected survival of a cohort, as `survival::survexp`;
//!   age-standardised net survival; the crude probabilities of death, as `relsurv::cmp.rel`; and
//!   the test of equal net survival, as `relsurv::rs.diff`. The flexible parametric excess
//!   hazard model is [`flexpar`] with an expected hazard, as `rstpm2::stpm2(bhazard =)`.
//! - [`cox::predict`](mod@cox::predict): the baseline hazard, linear predictor, risk, expected
//!   number of events, terms and predicted survival curves of a Cox fit, as
//!   `basehaz`, `predict.coxph` and `survfit.coxph`, including the
//!   Kalbfleisch-Prentice curve, `start.time` and curves for covariates that
//!   change over time.
//! - [`cox::anova`](mod@cox::anova): likelihood-ratio tests between nested Cox models, as
//!   `anova.coxph`.
//! - [`SurvData`]: the checked input type that the estimators share, for
//!   follow-up data and for interval-censored times.
//! - [`survreg`]: accelerated failure time models for right, left and interval
//!   censored times, with offsets, the t distribution, robust variance, their
//!   predictions and residuals, as R's `survreg`.
//! - [`survcheck`]: structural checks of follow-up with several rows per subject, as
//!   R's `survcheck`.
//! - [`survdiff`]: the log-rank and G-rho tests of equal hazards, with strata, and
//!   the one-sample test, as R's `survdiff`.
//! - [`split`], [`tmerge`], [`condense`]: the data tools `survSplit`, `tmerge` and
//!   `survcondense`, which return rows and the row of the input each came from.
//! - [`lexis`]: follow-up split on several time scales at once, as `Epi::splitLexis` and
//!   `popEpi::splitMulti`, summing pieces into cells, and Poisson models for rates on them with
//!   `ci.lin` and `ci.exp` limits.
//! - [`apc`]: age-period-cohort models for rates with natural spline effects, the
//!   drift and a named parametrisation, as `Epi::apc.fit`.
//! - [`surv2`]: timeline data (one row per observation) turned into counting-process
//!   intervals, as `Surv2` and `fromtimeline`.
//! - [`weighting`]: inverse probability of treatment and censoring weights, with
//!   the pooled logistic censoring model, and Cox and Kaplan-Meier estimates with a
//!   variance that accounts for the estimated weights of treatment, of censoring
//!   or of both, and the weights and outcome models of target trial emulation
//!   (sequential trials by protocol, clone-censor-weight).
//! - [`standardise`]: standardised risks and average treatment effects of Cox and
//!   cause-specific Cox models by the g-formula, with influence-function standard
//!   errors, as `riskRegression::ate`, and population-averaged predictions and
//!   contrasts of a fitted model, as `survival::yates` ([`standardise::yates`]).
//! - [`timefix`]: the tie policy of `survival::aeqSurv`, which makes times equal
//!   up to rounding error equal.
//!
//! # From R
//!
//! | R | epistat |
//! |---|---|
//! | `Surv(time, status)`, `Surv(start, stop, status)` | [`Surv::right`]`().time("time").event("status")`, with [`entry`](Surv::entry) for delayed entry |
//! | `coxph(Surv(t, d) ~ x + strata(s) + cluster(id), weights = w)` | [`Cox`](cox::Cox)`::new(surv).terms(..).strata("s").cluster("id").weights(..).fit(&data)` |
//! | `summary(fit)$conf.int`, `exp(coef(fit))` | [`Tidy::tidy`], or `fit.ratio("x")` for one coefficient |
//! | `cox.zph(fit)`, `residuals(fit, type = "dfbeta")`, `predict(fit)`, `survfit(fit, newdata)` | [`cox::zph`](fn@cox::zph), [`cox::residuals`](fn@cox::residuals), [`cox::predict`](fn@cox::predict), [`cox::survfit`] |
//! | `survfit(Surv(t, d) ~ arm)` | [`Survfit`](survfit::Survfit)`::new(surv).groups("arm").fit(&data)` |
//! | `survdiff(Surv(t, d) ~ arm)` | [`survdiff::test`] |
//! | `survfit(Surv(t, factor(status)) ~ 1)`, `cmprsk::cuminc` | [`AalenJohansen`](aalen_johansen::AalenJohansen)`::new(surv).fit(&data)` |
//! | `survfit(Surv(t1, t2, state) ~ 1, id = id, istate = s0)` | [`Multistate`](multistate::Multistate)`::new(surv, "id").istate("s0").fit(&data)` |
//! | `cmprsk::crr`, `coxph(Surv(fgstart, fgstop, fgstatus) ~ x, data = finegray(...))` | [`FineGray`](fine_gray::FineGray)`::new(surv, cause).terms(..).fit(&data)` |
//! | `survexp`, `pyears(expect = "event")` with a `ratetable` | [`RateTable::from_long`](ratetable::RateTable::from_long), then [`Expected`](ratetable::Expected) |
//! | `survreg(Surv(t, d) ~ x, dist = "weibull")` | [`Survreg`](survreg::Survreg)`::new(surv).terms(..).distribution(..).fit(&data)` |
//! | `clogit(case ~ x + strata(set))` | [`clogit::fit`] |
//! | `survRM2::rmst2(time, status, arm, tau)` | [`rmst::estimate`] |
//! | `pyears(Surv(t, d) ~ age + year)` | [`pyears::estimate`] |
//! | `survSplit`, `survcondense`, `survcheck` | [`split::expand`], [`condense::apply`], [`survcheck::check`] |
//! | `pseudo(survfit(...), times)`, `eventglm` | [`pseudo::estimate`], [`pseudo::regression`] |
//! | `riskRegression::ate(...)` | [`aipw`], [`standardise::Standardise`], [`standardise::cox`] |
//! | `adjustedCurves::adjusted_rmst(adjustedsurv(...), to)` | [`standardise::cox_rmst`], [`aipw::AipwSurv::rmst`] |
//! | `Epi::apc.fit(data, parm = "ACP")` | [`apc::apc_fit`] |
//! | `coxph(... + frailty(id))` | [`Frailty`](frailty::Frailty)`::new(surv, "id").terms(..).fit(&data)` |
//! | `rstpm2::stpm2`, `flexsurvspline` | [`Flexpar`](flexpar::Flexpar)`::new(surv).terms(..).df(3).fit(&data)` |
//! | `relsurv::rs.surv` | [`relsurv::net_survival`] |
//! | `coxme::coxme(Surv(t, d) ~ x + (1 \| id))` | [`LogNormalFrailty`](frailty::lognormal::LogNormalFrailty)`::new(surv, "id").terms(..).fit(&data)` |
//!
//! # Ties in time
//!
//! Most entry points apply the rule of `survival::aeqSurv` to the times first
//! ([`timefix::TimeFix::default`]), as the R functions they follow do; a
//! few compare times exactly, as theirs do. The rule is the `timefix` option
//! of each specification or options struct.
//!
//! | default | entry points |
//! |---|---|
//! | `aeqSurv` | `cox`, `fine_gray`, `survfit`, `aalen_johansen`, `multistate`, `survdiff`, `concordance`, `frailty`, `msreg`, `rmst`, `absrisk`, `aipw`, `split`, `markov`, `metrics::brier`, `metrics::rttright`, `metrics::royston`, `weighting` |
//! | exact | `metrics::score` and its calibration, as `riskRegression::Score` and `timeROC`; `pyears`, as `survival::pyears` |
//!
//! [`SurvData::with_timefix`] applies a rule once to the data, for a caller
//! who wants one rule across entry points.
//!
//! # Grouping columns
//!
//! The stratum column of [`SurvData`] holds the strata of R's `strata()`
//! term: the baseline strata of [`cox`] and the regressions built on it, and
//! the strata of [`survdiff`] and [`concordance`]. A role other than that is
//! named in the signature: the curves of [`survfit`] and [`aalen_johansen`]
//! are a `groups` role, the arms of [`rmst`] an `arm`, and the censoring
//! strata of [`fine_gray`] its `censoring_strata` role. An entry point
//! that has its own argument for the role refuses data with a stratum column.
//!
//! # Arithmetic
//!
//! The operations and their order are fixed, with no fused multiply-add and no
//! reassociation by thread count. A sum over a column, such as a mean, a
//! total weight or a centring, is [`epistat_stats::sum::compensated`], and
//! the dot products over clusters in a hot loop use the eight-lane sums of
//! [`epistat_stats::sum::lanes`]. The running sums inside a sweep over the
//! times are plain additions in input order, compensated where a reference
//! is. The mean that recentres the log frailties each iteration stays a plain
//! sum: a compensated one changes the number of steps a fixed-theta fit
//! takes. `ln` and `cos`, used for the cluster weights and the normal
//! multipliers, come from the platform's maths library.
#![warn(missing_docs)]

pub mod aalen_johansen;
pub mod absrisk;
pub mod aipw;
pub mod apc;
mod bind;
pub mod casecohort;
mod check;
pub mod clogit;
pub mod concordance;
pub mod condense;
mod covariance;
pub mod cox;
pub mod crossover;
mod error;
mod expanded;
pub mod fine_gray;
mod fitted;
pub mod flexpar;
pub mod frailty;
pub mod informative;
mod ldl;
pub mod lexis;
mod logistic;
pub mod lowlevel;
pub mod markov;
pub mod metrics;
pub mod msreg;
pub mod multistate;
pub mod ncc;
mod order;
mod par;
pub mod pseudo;
pub mod pyears;
pub mod ratetable;
pub mod relsurv;
pub mod rmst;
pub mod sccs;
pub mod split;
pub mod standardise;
mod step;
pub mod surv;
pub mod surv2;
pub mod survcheck;
pub mod survdiff;
pub mod survfit;
pub mod survreg;
mod tidy;
pub mod timefix;
pub mod tmerge;
pub mod weighting;

pub use epistat_core::{
    Bootstrap, Coefficients, Col, Covariance, EffectScale, Glance, Level, Matrix, Seed, Tidy,
    VarianceKind,
};
/// The design matrix type the engine fitters take, column-major, so that a
/// caller needs no other crate for it.
pub use epistat_linalg::{Mat, MatRef};
pub use error::{Error, Result};
pub use surv::{
    AnyOutcome, Cause, Followup, FollowupSurv, IntervalCensored, IntervalDataBuilder, IntervalKind,
    IntervalSurv, Levels, Outcome, OutcomeKind, Surv, SurvBuf, SurvBufBuilder, SurvData,
    SurvDataBuilder, UsedRows,
};

// Types of other crates that the public signatures name, so that a caller
// needs no second dependency, and no second version of one, to use them.
pub use epistat_core::{
    CaseWeights, Classify, Contrast, Day, ErrorKind, Estimand, Estimate, InputError, Interval,
    Panel, WeightKind,
};
pub use epistat_glm::attributable::IntervalScale;
pub use epistat_glm::{Error as GlmError, GlmFit, Link, SandwichType};
pub use epistat_inference::{Error as InferenceError, Influence};
pub use epistat_linalg::Error as LinalgError;
pub use epistat_optim::Error as OptimError;
pub use epistat_stats::Error as StatsError;
pub use epistat_stats::weighted::ProbabilityBounds;

/// The names a first program needs: the table and its roles, the
/// specifications of the common estimators, and the result and policy
/// types their signatures use.
///
/// ```
/// use epistat_survival::prelude::*;
///
/// let data = Table::builder()
///     .f64("time", &[1.0, 2.0, 3.0, 4.0, 5.0])
///     .i32("status", &[1, 0, 1, 1, 0])
///     .build()?;
/// let km = Survfit::new(Surv::right().time("time").event("status")).fit(&data)?;
/// assert_eq!(km.time(), [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub mod prelude {
    pub use crate::aalen_johansen::{self, AalenJohansen};
    pub use crate::cox::{self, Baseline, Cox, CoxModelFit, CoxTies};
    pub use crate::fine_gray::{self, FineGray};
    pub use crate::multistate::{self, Multistate};
    pub use crate::ratetable::{self, Expected, RateTable};
    pub use crate::survfit::{self, Survfit};
    pub use crate::{Bootstrap, Level, Seed, Surv, SurvData, Tidy};
    pub use crate::{clogit, pseudo, pyears, rmst, survdiff, survreg, timefix, weighting};
    pub use epistat_core::role::Weights;
    pub use epistat_core::{
        Curve, Estimator, FitPolicy, Fitted, Horizon, Missing, OffTable, Per, Predict, Prediction,
        Table, TimeUnit,
    };
    pub use epistat_linalg::design::{Factor, Terms};
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
