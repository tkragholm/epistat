//! Causal effect estimators for cohort data.
//!
//! - [`aipw`]: augmented inverse probability weighting for a binary or
//!   continuous outcome, [`aipw::Aipw`]. Its `fit` reads the roles from a
//!   table and fits generalised linear models for the outcome and the
//!   treatment, with the variance that accounts for their estimation;
//!   `fit_predictions` takes the predictions of models fitted elsewhere, with
//!   the variance of the efficient influence function. Either can truncate or
//!   trim by the propensity ([`PropensityRule`]).
//! - [`balancing`]: entropy balancing and the covariate balancing propensity score,
//!   weights that balance the covariates directly, with outcome estimates whose
//!   variance accounts for the estimation of the weights.
//! - [`crossfit`]: cross-fitted predictions of the outcome and propensity
//!   models from any learner, for [`Aipw::fit_predictions`](aipw::Aipw::fit_predictions)
//!   and [`Tmle::fit_predictions`](tmle::Tmle::fit_predictions), and for
//!   cross-validated TMLE ([`Tmle::fit_cross_validated`](tmle::Tmle::fit_cross_validated)).
//! - [`counterfactual`]: a column of a table set by name
//!   ([`counterfactual::Intervention`]) and the mean of any fit's predictions
//!   on the counterfactual table ([`counterfactual::standardise`]).
//! - [`gcomputation`]: g-computation for a treatment given once, an outcome
//!   model's predictions under each treatment averaged over everyone, the
//!   treated or the controls, the treatment set by name, with the variance
//!   that includes the model ([`gcomputation::Gcomputation`]); and the two
//!   regression forms of the doubly robust estimator, the outcome model
//!   fitted with inverse probability weights or with clever covariates, with
//!   the variance of both models
//!   ([`Gcomputation::doubly_robust`](gcomputation::Gcomputation::doubly_robust)).
//! - [`gformula`]: the parametric g-formula for time-varying treatments and
//!   confounders on person-period data. It fits a model for each time-varying
//!   covariate and for the outcome, simulates the natural course and static,
//!   threshold and dynamic strategies, and gives the risk by each period (with
//!   a competing event) or the mean at the end of follow-up, with Monte Carlo
//!   errors and a bootstrap over persons. It also gives natural direct and
//!   indirect effects, the mediator simulated under one strategy while the
//!   outcome sees another ([`gformula::gformula_mediation`]). The
//!   person-period table is read by column names through
//!   [`GFormulaData`](gformula::GFormulaData).
//! - [`gps`]: weights from the generalised propensity score of a treatment with
//!   several levels (a multinomial logistic model) or of a continuous treatment
//!   (a normal linear model, stabilised by the marginal density), for the ATE
//!   or the ATT of a focal level, with outcome models whose variance accounts
//!   for the estimation of the weights and balance diagnostics
//!   ([`Gps`](gps::Gps)).
//! - [`ipw`]: inverse probability of treatment weights from a logistic
//!   propensity model for the ATE, ATT, ATC and overlap population, with the
//!   Hájek means, their difference and ratio, and weighted outcome models,
//!   whose variance includes the propensity model or takes the weights as
//!   known ([`ipw::Ipw`], on `epistat_glm::propensity`).
//! - [`iv`]: instrumental variable estimators: the Wald estimator for a binary
//!   instrument ([`WaldIv`](iv::WaldIv)), two-stage least squares with its model-based,
//!   robust and clustered covariances and the weak-instrument, Wu-Hausman and
//!   Sargan diagnostics ([`TwoSls`](iv::TwoSls)), and two-stage residual inclusion
//!   with the covariance of both stages ([`Tsri`](iv::Tsri)).
//! - [`mediation`]: natural direct and indirect effects and the controlled
//!   direct effect by the regression formulas of Valeri and VanderWeele, for a
//!   linear or logistic mediator and outcome with an exposure-mediator
//!   interaction, with the delta-method (model-based or robust) or bootstrap
//!   variance ([`MediateRegression`](mediation::MediateRegression)); the marginal natural
//!   effects by weighting, with the ratio of mediator probabilities or models
//!   of the exposure ([`MediateWeighting`](mediation::MediateWeighting)); and interventional
//!   effects by g-computation when the exposure affects a confounder of the
//!   mediator and the outcome ([`MediateInterventional`](mediation::MediateInterventional)), both
//!   with the variance of the stacked estimating equations; and the
//!   efficient one-step and targeted estimators of the interventional effects
//!   with a binary such confounder, or of the natural effects without one,
//!   from cross-fitted learners ([`mediation::mediate_efficient`]).
//! - [`missing_data`]: inverse probability weighting for missing covariates, the
//!   complete cases weighted by the inverse of their fitted probability of
//!   being complete, with outcome models whose variance accounts for the
//!   estimation of that probability ([`missing_data::response_weights`]).
//! - [`msm`]: marginal structural models for a treatment over periods:
//!   plain and stabilised weights from a person-period table with a pooled
//!   treatment model or one per period ([`MsmWeights`](msm::MsmWeights)), outcome
//!   models whose variance stacks every treatment model
//!   ([`MsmOutcome`](msm::MsmOutcome)), and the balance of
//!   the covariates by period.
//! - [`positivity`]: diagnostics of positivity, the propensities of each arm
//!   with their quantiles, the persons beyond given bounds and outside the
//!   common support ([`positivity::propensity_overlap`]), and the covariate
//!   cells with no one in an arm ([`positivity::empty_cells`]).
//! - [`snm`]: structural nested mean models by g-estimation, the effect of a
//!   binary treatment at one or more stages modified by the history before
//!   it, on the linear, log or logit scale, with a variance that stacks every
//!   stage and treatment model ([`GEstimation`](snm::GEstimation)).
//! - [`superlearner`]: the super learner of `SuperLearner`, a library of
//!   learners (the mean, generalised linear models with main terms, pairwise
//!   products or natural splines, the elastic net, or the caller's own)
//!   combined by the weights that minimise their cross-validated risk.
//! - [`tmle`]: targeted maximum likelihood estimation for a binary or bounded
//!   continuous outcome, as the R package `tmle` does it, with fitted
//!   generalised linear models or on given predictions ([`tmle::Tmle`]), with
//!   the variance of the efficient influence function;
//!   and [`tmle::survival`], the risk by a time with right censoring in discrete
//!   time ([`TmleSurvival`](tmle::survival::TmleSurvival)).
//! - [`weak_iv`]: inference on the coefficient of one endogenous regressor
//!   that holds with weak instruments: the Anderson-Rubin test and set,
//!   homoskedastic or robust ([`AndersonRubin`](weak_iv::AndersonRubin)), and the
//!   conditional likelihood ratio test of Moreira and its set
//!   ([`Clr`](weak_iv::Clr)).
//!
//! The risk by a time with right censoring is in `epistat_survival::aipw`, which
//! has the Cox and censoring models it needs. The [`prelude`] holds the names
//! a first program needs.
//!
//! An average treatment effect by AIPW and by inverse probability
//! weighting, the roles read from a table by name. Each prints the two
//! means, their difference and their ratio:
//!
//! ```
//! use epistat_causal::prelude::*;
//!
//! let n = 200;
//! let age: Vec<f64> = (0..n).map(|i| (i % 10) as f64 / 10.0).collect();
//! let statin: Vec<bool> = (0..n).map(|i| (i * 7) % 10 < 3 + i % 4).collect();
//! let mace: Vec<bool> = (0..n)
//!     .map(|i| (i * 13) % 10 < 4 + usize::from(statin[i]) * 2)
//!     .collect();
//! let clinic: Vec<i64> = (0..n).map(|i| (i % 20) as i64).collect();
//! let cohort = Table::builder()
//!     .col("age", &age)
//!     .col("statin", &statin)
//!     .col("mace", &mace)
//!     .col("clinic", &clinic)
//!     .build()?;
//!
//! // AIPW with logistic outcome and propensity models of age.
//! let aipw = Aipw::new(Estimand::Ate, Family::Binomial)
//!     .outcome("mace")
//!     .treatment("statin")
//!     .terms(["age"])
//!     .fit(&cohort)?;
//! println!("{aipw}");
//! let contrast = aipw.contrast();
//! assert!(contrast.difference.se.is_some());
//!
//! // Inverse probability weighting, standard errors clustered by clinic.
//! let ipw = Ipw::new(Estimand::Ate)
//!     .outcome("mace")
//!     .treatment("statin")
//!     .terms(["age"])
//!     .cluster("clinic")
//!     .fit(&cohort)?;
//! println!("{ipw}");
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! ## From R
//!
//! | R | epistat |
//! |---|---|
//! | `riskRegression::ate(event = glm(y ~ x), treatment = glm(a ~ x), estimator = "AIPTW")` | [`Aipw::fit`](aipw::Aipw::fit); [`Aipw::fit_predictions`](aipw::Aipw::fit_predictions) on given predictions |
//! | `PSweight::PStrim(data, ps.formula, delta = d)`, then `riskRegression::ate` on the data kept | [`Aipw`](aipw::Aipw) with [`PropensityRule::trim_symmetric`]`(d)` |
//! | `tmle::tmle(Y, A, W, Q.SL.library = "SL.glm", g.SL.library = "SL.glm")` | [`Tmle::fit`](tmle::Tmle::fit); [`Tmle::fit_predictions`](tmle::Tmle::fit_predictions) on given predictions |
//! | `survtmle::survtmle(ftime, ftype, trt, adjustVars, t0)` | [`TmleSurvival`](tmle::survival::TmleSurvival); [`TmleSurvival::fit_predictions`](tmle::survival::TmleSurvival::fit_predictions) on given hazards |
//! | `SuperLearner::SuperLearner(Y, X, SL.library = ..., method = "method.NNLS", cvControl = list(validRows = ...))` | [`SuperLearner::train`](superlearner::SuperLearner::train) with [`FoldAssignment::Given`](superlearner::FoldAssignment::Given); `"method.NNloglik"` is [`Combination::LogLikelihood`](superlearner::Combination::LogLikelihood) |
//! | `tmle3::tmle3(tmle_ATE(1, 0), ...)` with CV-TMLE | [`crossfit::cross_fit`], then [`Tmle::fit_cross_validated`](tmle::Tmle::fit_cross_validated) |
//! | `stdReg::stdGlm(glm(y ~ a * x), data, X = "a")`, `riskRegression::ate(estimator = "GFORMULA")` | [`Gcomputation::fit`](gcomputation::Gcomputation::fit), the treatment set by name; [`counterfactual::standardise`] over any fit that predicts |
//! | `glm(y ~ a * x, weights = 1 / e)` or `glm(y ~ a * x + I(a / e) + I((1 - a) / (1 - e)))`, then the mean of `predict` under each treatment | [`Gcomputation`](gcomputation::Gcomputation) with [`doubly_robust`](gcomputation::Gcomputation::doubly_robust) |
//! | `WeightIt::weightit(a ~ x, method = "glm")`, then `lm_weightit(y ~ 0 + factor(a))`; `PSweight::PSweight(a ~ x, weight = "IPW")` | [`Ipw::fit`](ipw::Ipw::fit), then [`IpwFit::weighted_glm`](ipw::IpwFit::weighted_glm) |
//! | `ipw::ipwtm(exposure, family = "binomial", numerator, denominator, id, timevar, type)` | [`MsmWeights`](msm::MsmWeights) with [`ModelForm::Pooled`](msm::ModelForm::Pooled) |
//! | `WeightIt::weightitMSM(list(a1 ~ x1, a2 ~ x2 + a1), method = "glm", stabilize = TRUE)`, then `glm_weightit(y ~ a1 + a2)` | [`MsmWeights`](msm::MsmWeights) with [`ModelForm::PerPeriod`](msm::ModelForm::PerPeriod), then [`MsmOutcome`](msm::MsmOutcome) |
//! | `cobalt::bal.tab(weightitMSM(...))` | [`PeriodWeights::balance`](msm::PeriodWeights::balance) |
//! | `quantile(e[a == 1])`, `sum(e < l)`, `matchit(a ~ x, distance = e, discard = "both")` | [`positivity::propensity_overlap`] |
//! | `table(interaction(x), a)` | [`positivity::empty_cells`] |
//! | `survey::svyglm(y ~ a, design)` with the weights as known | [`WeightVariance::Fixed`](balancing::WeightVariance::Fixed) in the [`OutcomeOptions`](balancing::OutcomeOptions) |
//! | `WeightIt::weightit(a ~ x, method = "ebal")`, `ebal::ebalance` | [`EntropyBalance`](balancing::EntropyBalance) |
//! | `CBPS::CBPS(a ~ x, method = "exact")` or `"over"` | [`Cbps`](balancing::Cbps) with [`Identification`](balancing::Identification) |
//! | `gfoRmula::gformula(obs_data, outcome_type = "survival", ...)` | [`gformula::gformula`] on [`PersonPeriods`](gformula::PersonPeriods) |
//! | `WeightIt::weightit(a ~ x, method = "glm")` with a factor or numeric `a`, then `glm_weightit(y ~ a)` | [`Gps`](gps::Gps), then [`GpsOutcome`](gps::GpsOutcome); [`GpsWeights::weighted_regression`](gps::GpsWeights::weighted_regression) or [`weighted_glm`](gps::GpsWeights::weighted_glm) on a design given as a matrix |
//! | `AER::ivreg(y ~ a + x \| z + x)`, `summary(fit, diagnostics = TRUE)`, `sandwich::vcovCL` | [`TwoSls`](iv::TwoSls) |
//! | `ivreg(y ~ a \| z)` with a binary `z` | [`WaldIv`](iv::WaldIv), with the Fieller set |
//! | `ivmodel::AR.test(ivmodel(y, a, z, x))`, `ivmodel::CLR` | [`AndersonRubin`](weak_iv::AndersonRubin), [`Clr`](weak_iv::Clr) |
//! | `glm(y ~ a + x + residuals(lm(a ~ z + x)), binomial)` | [`Tsri`](iv::Tsri), with the covariance of both stages |
//! | `regmedint::regmedint(mreg, yreg, interaction = TRUE)` | [`MediateRegression`](mediation::MediateRegression) |
//! | `CMAverse::cmest(model = "wb")`, the weighting estimator of the nested means | [`MediateWeighting`](mediation::MediateWeighting) with [`WeightingForm`](mediation::WeightingForm) |
//! | `CMAverse::cmest(model = "gformula", postc = "l")` with a confounder affected by the exposure | [`MediateInterventional`](mediation::MediateInterventional) for exact g-computation, [`gformula::gformula_mediation`] by simulation |
//! | `medoutcon::medoutcon(W, A, Z, M, Y, estimator = "tmle")`, `Z = NULL` for the natural effects | [`mediation::mediate_efficient`] with [`EfficientLearners`](mediation::EfficientLearners) and [`EfficientOptions`](mediation::EfficientOptions) |
//! | `glm(r ~ z, binomial)`, then `glm(y ~ x, weights = 1 / p, subset = r == 1)` with a stacked sandwich | [`missing_data::response_weights`], then [`weighted_glm`](missing_data::ResponseWeights::weighted_glm) |
//! | `DTRreg::DTRreg(y, blip.mod, treat.mod, tf.mod, method = "gest", dtr = FALSE, var.estim = "sandwich")` | [`GEstimation`](snm::GEstimation), with [`WeightVariance::Fixed`](balancing::WeightVariance::Fixed) for `DTRreg`'s variance |
//! | `gesttools::gestSingle(type = 3 or 4)` for a binary outcome | [`GEstimation`](snm::GEstimation) with [`BlipScale::Log`](snm::BlipScale::Log) and the fitted probabilities times the blip design among the treatment-free columns |
//! | `estimand = "ATT"` in `WeightIt`, `ate`'s `estimand` | [`Estimand::Att`] in the options |
//!
//! # Results
//!
//! The estimators of a contrast report it as a [`Contrast`] of two
//! [`Estimate`]s, the mean (or risk) in arm 1 and in arm 0, with their
//! difference and ratio, at the confidence [`Level`] of their options. The
//! population is an [`Estimand`]: the ATE, ATT or ATC, and for [`ipw`] the
//! overlap population (ATO) as well. They also return the
//! [`Influence`] function of the two means on the per-unit scale, `theta_hat -
//! theta ~ sum(psi_i) / n`, each person a unit coded by its row number, with
//! which the standard errors were computed, so that a caller can form the
//! variance of any other combination of the two means. The [`ClusterRule`]
//! of each estimator is its R reference's and is stored on the influence
//! function: [`aipw`] (`riskRegression::ate`), [`gcomputation`], [`balancing`]
//! and [`ipw`] (`WeightIt`) and [`tmle::survival`] (`survtmle`) have the `n` divisor without clusters,
//! `NoSmallSample`, and the factor `G / (G - 1)` with them, `SmallSample`;
//! [`tmle`] has `tmle`'s `n - 1` divisor, `SmallSample`, with and without
//! clusters.
//!
//! [`aipw::AipwFit`], [`tmle::TmleFit`], [`gcomputation::GcomputationFit`],
//! [`balancing::MeanDifference`] and
//! [`balancing::WeightedRegression`] implement [`Tidy`](epistat_core::Tidy): a
//! table of the two means (`mean1`, `mean0`) or of the regression's
//! coefficients with the influence-function covariance, which is a sandwich
//! and is reported as [`VarianceKind::Robust`](epistat_core::VarianceKind).
//!
//! # Inputs
//!
//! Case weights are [`CaseWeights`]; a person of weight 0 leaves the
//! estimate. Predictions given for a binary outcome, every outcome 0 or 1,
//! are probabilities, and AIPW and TMLE refuse one outside `[0, 1]` unless
//! [`PredictionRange::Clamp`] moves it to the nearer bound. The designs of the fitted nuisance models need a
//! constant column, the intercept.
//!
//! | field | meaning |
//! |---|---|
//! | `contrast` | `mean1`, `mean0`, their difference and ratio, as [`Estimate`]s |
//! | `influence` | the influence functions of the two means, per unit |
//! | `coefficients`, `covariance` | a fitted model's estimates and their covariance |
//! | `se`, `interval` | a standard error and an interval, `None` where undefined |
//! | `n_used`, `n_truncated` | the persons used, and those whose propensity was bounded |
//! | `weight`, `cluster` | the case weights and the cluster codes of the input |
//!
//! Results do not depend on the number of threads.
#![warn(missing_docs)]

pub mod aipw;
pub mod balancing;
mod bind;
mod choices;
pub mod counterfactual;
pub(crate) mod crossfit;
mod dual;
pub mod engine;
mod error;
mod fitted;
pub mod gcomputation;
pub mod gformula;
pub mod gps;
pub mod ipw;
pub mod iv;
pub mod mediation;
pub mod missing_data;
pub mod msm;
pub mod positivity;
mod shared;
pub mod snm;
mod stack;
pub mod superlearner;
pub mod tmle;
pub mod weak_iv;

pub use choices::{PredictionRange, PropensityRule, Support};
pub use epistat_core::{Bootstrap, CaseWeights, Contrast, Estimand, Estimate, Level, Panel, Seed};
pub use epistat_inference::{ClusterRule, Clusters, Influence, KeyedBy};
pub use epistat_stats::weighted::ProbabilityBounds;
pub use error::{Error, Model, Result};
pub use aipw::{Aipw, AipwFit};
pub use balancing::{Cbps, CbpsFit, EntropyBalance, EntropyBalanceFit};
pub use gcomputation::{Gcomputation, GcomputationFit};
pub use gps::{Gps, GpsOutcome};
pub use ipw::{Ipw, IpwFit};
pub use iv::{Tsri, TwoSls, WaldIv};
pub use mediation::{MediateInterventional, MediateRegression, MediateWeighting};
pub use msm::{MsmOutcome, MsmWeights};
pub use snm::GEstimation;
pub use tmle::survival::TmleSurvival;
pub use tmle::{Tmle, TmleFit};
pub use weak_iv::{AndersonRubin, Clr};

// Types of other crates that the public signatures name, so that a caller
// needs no second dependency, and no second version of one, to use them.
pub use epistat_core::{
    Classify, Coefficients, Concept, Covariance, FitError, FitPolicy, Glance, InputError, Interval,
    Matrix, Missing, OpenProbability, Table, VarianceKind, Weights,
};
pub use epistat_glm::Error as GlmError;
pub use epistat_glm::{Family, Link};
pub use epistat_inference::Error as InferenceError;
pub use epistat_linalg::Error as LinalgError;
pub use epistat_linalg::design::{Factor, Knots, Spline, Terms};

/// The names a first program needs: the entry modules with their inputs,
/// options and results, and the `epistat_core` and `epistat_glm` types their
/// signatures use.
///
/// ```
/// use epistat_causal::prelude::*;
///
/// let outcome = [1.0, 0.0, 1.0, 0.0, 1.0, 1.0];
/// let treatment = [true, false, true, false, true, false];
/// let input = AipwInput {
///     outcome: &outcome,
///     treatment: &treatment,
///     predictions: ArmPredictions { treated: &[0.7; 6], control: &[0.4; 6] },
///     propensity: &[0.5; 6],
///     weight: None,
///     cluster: None,
/// };
/// let fit = Aipw::new(Estimand::Ate, Family::Binomial).fit_predictions(&input)?;
/// assert!(fit.contrast().mean1.estimate > fit.contrast().mean0.estimate);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub mod prelude {
    pub use crate::aipw::{self, Aipw, AipwFit, Trimmed};
    pub use crate::balancing::{
        self, Cbps, CbpsFit, EntropyBalance, EntropyBalanceFit, Identification,
    };
    pub use crate::counterfactual::{Intervention, standardise};
    pub use crate::gcomputation::{self, Gcomputation, GcomputationFit, RegressionForm};
    pub use crate::gformula::{self, GFormula};
    pub use crate::ipw::{self, Ipw, IpwFit};
    pub use crate::missing_data::{self, ResponseWeighting};
    pub use crate::positivity::{self, EmptyCells, PropensityOverlap};
    pub use crate::gps::{self, Gps, GpsEstimand, GpsOutcome, GpsWeights};
    pub use crate::iv::{self, Tsri, TwoSls, WaldIv};
    pub use crate::mediation::{
        self, ExposureLevels, MediateInterventional, MediateRegression, MediateWeighting,
        MediationModels,
    };
    pub use crate::msm::{self, MsmOutcome, MsmWeights};
    pub use crate::snm::{self, GEstimation, StageTerms};
    pub use crate::tmle::survival::{SurvivalTmleGlm, TmleSurvival};
    pub use crate::weak_iv::{self, AndersonRubin, Clr};
    pub use crate::tmle::{self, Tmle, TmleFit};
    pub use crate::{
        Bootstrap, CaseWeights, ClusterRule, Clusters, Contrast, Estimand, Estimate, Influence,
        Level, Seed,
    };
    pub use crate::engine::{self, AipwInput, ArmPredictions, GcomputationInput, GlmInput};
    pub use crate::{PredictionRange, PropensityRule, Support, Terms};
    pub use epistat_core::{Estimator, Fitted, Table, Tidy};
    pub use epistat_glm::Family;
    pub use epistat_linalg::{Mat, MatRef};
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
