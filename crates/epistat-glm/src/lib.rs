//! Generalised linear models fitted by iteratively reweighted least squares,
//! as R's `glm.fit` does.
//!
//! [`Glm::fit`] takes a [`GlmData`], a design matrix, a response and optional
//! prior weights, offset and starting coefficients checked once, and returns a
//! [`Fit`]. [`Fit::full_rank`] gives every coefficient of a fit that converged
//! with no aliased column, and [`Glm::linear_predictor`] and [`Glm::predict`]
//! carry a fit to new rows. The families and
//! links, with their formulas, are described in the documentation of [`Family`]
//! and [`Link`]. The fit is checked against R's `glm()`, including the `NA` that
//! R reports for an aliased column, which is `None` here. The [`fit`] module
//! explains the method, with its formulas, edge cases and references. The
//! [`prelude`] holds the names a first program needs.
//!
//! A logistic regression and its table of odds ratios:
//!
//! ```
//! use epistat_glm::prelude::*;
//!
//! let age = [30.0, 41.0, 52.0, 38.0, 60.0, 45.0, 33.0, 58.0];
//! let x = from_columns(&[&age], true)?;
//! let y = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0];
//! let data = GlmData::builder(x.as_ref(), &y).names(&["(Intercept)", "age"]).build()?;
//! let fit = Glm::new(Family::Binomial, Link::Logit).fit(&data)?;
//! let odds_ratios = fit.tidy()?.exp().expect("log odds ratios");
//! assert!(odds_ratios.get("age").is_some());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! [`multinom`] fits the multinomial logit, the model of the generalised
//! propensity score, as `nnet::multinom()` does.
//!
//! [`negbin`] fits the negative binomial model with `θ` estimated by maximum
//! likelihood as `MASS::glm.nb` does. [`robust`] gives sandwich covariances of a
//! fit, its score contributions, bread and influence functions, and risk ratios
//! and differences by modified Poisson regression. [`response`] gives inverse
//! probability of response weights for missing data from a logistic model of
//! being complete, with the influence functions of their parameters.
//!
//! [`logbinomial`] fits the log-binomial model of risk ratios, with its
//! maximum on the boundary of the parameter space found by a log barrier, as
//! `glm(family = binomial(link = "log"))` and `logbin::logbin` do.
//!
//! [`quantreg`] fits linear quantile regression by the Frisch-Newton
//! interior point method, several quantiles in one call, with the standard
//! errors of `quantreg::summary.rq`.
//!
//! [`gee`] fits generalised estimating equations for clustered outcomes as
//! `geepack::geeglm` and `gee::gee` do, and [`ordinal`] fits cumulative link
//! models for ordered outcomes as `MASS::polr` and `ordinal::clm` do, with the
//! Brant test of proportional odds.
//!
//! [`absorb`] removes any number of fixed-effect factors from columns by
//! preconditioned conjugate gradients, and [`feols`] fits linear models on
//! top of it with the covariances of `fixest::feols`. The within-family
//! (sibling) estimator is [`Feols`] with one factor, and [`between_within`]
//! splits columns into family means and deviations. [`within`] fits the same
//! one-factor model from fixed-point sums, which do not depend on the order of
//! the rows, with the pairs cluster bootstrap of its coefficients in one call.
//!
//! [`wild`] gives the wild cluster bootstrap of a linear restriction on
//! the coefficients of [`Feols`] or of least squares, for inference with few
//! clusters, as `boottest` and `fwildclusterboot` do.
//!
//! [`conditional_poisson`] fits the Poisson model with one intercept per
//! group conditioned out, the within-family model of counts, as
//! `gnm(eliminate = )` and `fixest::fepois` do.
//!
//! [`rows`] fits the model of [`Glm::fit`] to rows formed block by block, for
//! designs too large to hold, with the same bits.
//!
//! [`elastic_net`] fits the Gaussian and binomial elastic net by coordinate
//! descent as glmnet does, and [`park`] holds the modified Park test of a fitted
//! variance function and the classic Park test. [`attributable`] gives the
//! attributable fraction of an exposure from a logistic fit with a sandwich
//! standard error, as `AFglm` of the R package AF.
//!
//! [`diagnostics`] gives the residuals, leverages, influence measures and
//! goodness-of-fit tests of a fit, [`prediction`] predictions on new rows
//! with standard errors, [`nested`] the test of two nested fits and `drop1`,
//! [`overdispersion`] the test of a Poisson fit for overdispersion, and
//! [`hypotheses`] joint Wald tests and linear combinations of coefficients
//! by name against a chosen covariance. [`calibration`] gives the
//! Hosmer-Lemeshow test and the calibration intercept and slope of predicted
//! risks of a binary outcome. [`stepwise`] has `add1`, stepwise selection by
//! AIC or BIC and backward elimination by p-value, for prediction and
//! description, and [`selection_bootstrap`] the bootstrap of a whole
//! selection procedure. [`design`] builds a design from numeric columns,
//! factors and interactions, with the column names and term labels these
//! take.
//!
//! [`zeroinfl`] fits hurdle and zero-inflated Poisson and negative binomial
//! models with a logit zero part, as `pscl::hurdle` and `pscl::zeroinfl` do.
//!
//! [`separation`] finds separation of a binomial outcome before any fit, as
//! `detectseparation::detect_separation` does, and names the coefficients
//! that go to infinity; [`OnSeparation::Refuse`] makes [`Glm::fit`] refuse
//! such data. [`profile`] gives the profile likelihood intervals of a fit's
//! coefficients, as `confint()` on a `glm`, with an infinite limit where
//! separation or a group of zero counts lets a coefficient go to infinity.
//! [`firth`] fits Firth's penalised logistic regression, as `logistf`, with
//! Wald and profile penalised likelihood intervals, penalised likelihood
//! ratio tests, and the FLIC and FLAC corrections of the intercept.
//!
//! [`tidy`] describes the coefficient tables every fit gives through
//! [`epistat_core::Tidy`], by the data's column names, and
//! [`Fit::sandwich`], the robust covariance from the fit and its data.
//!
//! # Conventions
//!
//! Each model takes its data as one borrowed view built by a builder that
//! checks it once: [`GlmData`] for [`Glm`], [`NegBin`] and [`ElasticNet`],
//! [`GeeData`], [`OrdinalData`] and [`MultinomData`]. Every covariance is an
//! [`epistat_core::Covariance`], which knows its dimension. Every fallible
//! function returns the one [`Error`], whose kind and stable code
//! [`epistat_core::Classify`] gives; [`GlmError`], [`ElasticNetError`] and
//! [`MultinomError`] are its deprecated names from 0.2. Results are owned and
//! `#[non_exhaustive]`, and [`expit`] is that of `epistat_stats::logistic`.
//!
//! The default feature `parallel` turns on faer's threads through
//! `epistat-linalg`. Without it faer runs on one thread, the results have the
//! same bits and the crate builds for WebAssembly, where rayon, which the
//! crate's own loops use, runs on the calling thread.
//!
//! ## From R
//!
//! | R | epistat |
//! |---|---|
//! | `glm(y ~ x, family = binomial)` | [`Glm::new`]`(`[`Family::Binomial`]`, `[`Link::Logit`]`).fit(&data)` on a [`GlmData`] |
//! | `glm(..., weights = w)` for frequency or sampling weights, `offset = o`, `start = s` | [`GlmDataBuilder::case_weights`] with [`CaseWeights`](epistat_core::CaseWeights), [`GlmDataBuilder::offset`], [`GlmDataBuilder::start`] |
//! | `summary(fit)$coefficients`, `exp(coef(fit))` | [`Tidy::tidy`](epistat_core::Tidy::tidy) on a [`Fit`], then `exp()` on the table |
//! | `sandwich::vcovHC(fit, type = "HC0")`, `"HC1"`, `"HC3"`, `sandwich::vcovCL(fit, cluster = g)` | [`Fit::sandwich`] with [`SandwichType::Unadjusted`], [`SandwichType::Hc1`], [`SandwichType::Hc3`] and clusters |
//! | `glm(..., method = "detect_separation")` of detectseparation | [`separation::check`]`(&data)` |
//! | `confint(fit)` on a `glm` | [`Fit::profile_intervals`]`(&data, &Profile::default())` |
//! | `logistf(y ~ x)` of logistf | [`Firth::fit`](firth::Firth::fit)`(&data)` |
//! | `sandwich::estfun(fit)`, `sandwich::bread(fit)` | [`Fit::scores`], [`Fit::bread`] |
//! | `MASS::glm.nb(y ~ x)` | [`NegBin::new`]`().fit(&data)` |
//! | `glmnet::glmnet(x, y, alpha = 1, lambda = l)` | [`ElasticNet::lasso`]`(family, l).fit(&data)`; `alpha = 0` is [`ElasticNet::ridge`] |
//! | `glmnet(..., standardize = FALSE, penalty.factor = f)` | `ElasticNet { penalty_factor: Some(f), ..ElasticNet::lasso(family, l) }`, with an unpenalised constant column for glmnet's intercept; the response scaling and the rescaling of `f` are glmnet's by default |
//! | the same objective without glmnet's scalings | `scaling: ResponseScaling::None` and `penalty_scaling: PenaltyFactors::AsGiven` |
//! | `fixest::feols(y ~ x \| fe)` | [`Feols`]`::default().fit(x, &y, &fixed_effects)` with [`FixedEffects`] |
//! | `fwildclusterboot::boottest(fit, param = "x", clustid = "g", B = 9999)` | [`FeolsFit::wild_bootstrap`] or [`Fit::wild_bootstrap`] with [`wild::Hypothesis::Coefficient`] and [`wild::WildBootstrap::new`] |
//! | `MASS::polr(y ~ x, method = "logistic")` | [`Ordinal::new`]`(`[`OrdinalLink::Logit`]`).fit(&data)` on an [`OrdinalData`] |
//! | `nnet::multinom(y ~ x)` | [`Multinom::default`]`().fit(&data)` on a [`MultinomData`] |
//! | `residuals(fit, type = "pearson")`, `hatvalues(fit)`, `rstudent(fit)`, `cooks.distance(fit)` | [`Fit::residuals`], [`Fit::leverages`], [`Fit::influence`] |
//! | `predict(fit, newdata, se.fit = TRUE)` | [`Fit::predictions`] |
//! | `anova(m0, m1, test = "Chisq")`, `drop1(fit, test = "F")` | [`compare`], [`Fit::drop1`] with [`GlmDataBuilder::terms`] |
//! | `AER::dispersiontest(fit, trafo = 2)` | [`dispersion_test`] |
//! | `car::linearHypothesis(fit, c("b", "c"), vcov. = vcovHC(fit, "HC3"))` | [`Fit::wald_test`] with [`Variance::Sandwich`] |
//! | `multcomp::glht(fit, linfct = L)` | [`Fit::linear_combinations`] |
//! | `model.matrix(~ age + relevel(f, "b") + age:f)` | [`design::Design::builder`] with `numeric`, `factor` and `interaction` |
//! | `add1(fit, scope, test = "Chisq")`, `step(fit, direction = "both", k = log(n))` | [`Fit::add1`], [`stepwise::step`] with [`stepwise::Step`] |
//! | `ResourceSelection::hoslem.test(y, p, g = 10)`, `rms::val.prob(p, y)` | [`calibration::hosmer_lemeshow`], [`calibration::calibration_line`] |
//! | `pscl::hurdle(y ~ x \| z, dist = "negbin")`, `pscl::zeroinfl(y ~ x \| z)` | [`Hurdle::new`]`(`[`CountDist::NegBin`]`).fit(&count, &zero)`, [`ZeroInfl::new`]`(`[`CountDist::Poisson`]`).fit(&count, &zero)` with a [`GlmData`] for each part |
//! | `glm(y ~ x, family = binomial(link = "log"))`, `logbin::logbin(y ~ x)` | [`LogBinomial::new`]`().fit(&data)` |
//! | `quantreg::rq(y ~ x, tau = c(0.1, 0.5, 0.9))`, `summary(fit, se = "nid")` | [`QuantReg::new`]`().fit_quantiles(&data, &[0.1, 0.5, 0.9])` with [`QrVariance::Nid`] |
//! | `fixest::fepois(y ~ x \| family)`, `gnm(y ~ x, eliminate = family, family = poisson)` | [`ConditionalPoisson::new`]`().fit(&data, &groups)` |
//! | `geepack::geeglm(y ~ x, id = g, corstr = "exchangeable")` | [`Gee::new`]`(family, link, `[`Correlation::Exchangeable`]`).fit(&data)` on a [`GeeData`] |
#![warn(missing_docs)]

pub mod absorb;
pub mod attributable;
mod between;
pub mod calibration;
mod columns;
pub mod conditional_poisson;
mod data;
pub mod design;
pub mod diagnostics;
pub mod elastic_net;
mod error;
mod family;
pub mod feols;
pub mod firth;
pub mod fit;
pub mod gee;
pub mod hypotheses;
pub mod logbinomial;
mod maximise;
pub mod multinom;
pub mod negbin;
pub mod nested;
pub mod ordinal;
pub mod overdispersion;
pub mod park;
pub mod prediction;
pub mod profile;
pub mod quantreg;
pub mod response;
pub mod robust;
pub mod rows;
pub mod selection_bootstrap;
pub mod separation;
pub mod stepwise;
#[cfg(test)]
mod test_support;
pub mod tidy;
pub mod wild;
pub mod within;
mod working;
pub mod zeroinfl;

pub use absorb::{Absorb, AbsorbMethod, Demeaned, FixedEffectValues, FixedEffects, Singletons};
pub use between::between_within;
pub use conditional_poisson::{ConditionalPoisson, ConditionalPoissonFit};
pub use data::{
    GeeData, GeeDataBuilder, GlmData, GlmDataBuilder, MultinomData, MultinomDataBuilder,
    OrdinalData, OrdinalDataBuilder,
};
pub use diagnostics::{GoodnessOfFit, Influence, Residual, ResidualDf};
pub use elastic_net::{ElasticNet, ElasticNetFit, PenaltyFactors, ResponseScaling};
pub use epistat_linalg::design::from_columns;
pub use epistat_linalg::{Mat, MatRef};
pub use epistat_stats::logistic::expit;
pub use error::Error;
pub use family::{Family, Link};
pub use feols::{Feols, FeolsCovariance, FeolsFit, GDf, KFixef, Ssc, Vcov};
pub use fit::{Fit, Glm, OnSeparation};
pub use gee::{Association, Correlation, Gee, GeeFit, RobustVariance};
pub use hypotheses::{RobustReference, Variance, WaldReference};
pub use logbinomial::{LogBinomial, LogBinomialFit};
pub use multinom::{Multinom, MultinomFit};
pub use negbin::{NegBin, NegBinFit, ThetaRule};
pub use nested::{Comparison, Deletion, Drop1, NestedTest, compare};
pub use ordinal::{BrantTest, Ordinal, OrdinalFit, OrdinalLink, brant};
pub use overdispersion::{Alternative, DispersionTest, Trafo, dispersion_test};
pub use prediction::Predictions;
pub use quantreg::{Bandwidth, QrVariance, QuantReg, QuantRegFit};
#[doc(hidden)]
#[expect(deprecated, reason = "the 0.2 path stays reachable for one release")]
pub use robust::robust_covariance;
pub use robust::{CheckedFit, RiskFit, RiskScale, SandwichType, risk_regression};
pub use within::{Centre, Within, WithinFit};
pub use zeroinfl::{CountDist, Hurdle, ZeroCountFit, ZeroCountPrediction, ZeroInfl, ZeroModel};

// Types of other crates that the public signatures name, so that a caller
// needs no second dependency, and no second version of one, to use them.
pub use epistat_core::{Classify, ErrorKind, Estimate, Glance, InputError, Test, WeightKind};
pub use epistat_inference::{Clusters, Error as InferenceError};
pub use epistat_linalg::{Error as LinalgError, MatMut};
pub use epistat_stats::Error as StatsError;

/// The error type of epistat-glm 0.2.
#[doc(hidden)]
#[deprecated(since = "0.3.0", note = "use epistat_glm::Error; removed in 0.4.0")]
pub type GlmError = Error;

/// The error type of the elastic net in epistat-glm 0.2.
#[doc(hidden)]
#[deprecated(since = "0.3.0", note = "use epistat_glm::Error; removed in 0.4.0")]
pub type ElasticNetError = Error;

/// The error type of the multinomial logit in epistat-glm 0.2.
#[doc(hidden)]
#[deprecated(since = "0.3.0", note = "use epistat_glm::Error; removed in 0.4.0")]
pub type MultinomError = Error;

/// The names a first program needs: the data views and their builders, the
/// models and their fits, the families and links, and the
/// `epistat_core` types their signatures use.
///
/// ```
/// use epistat_glm::prelude::*;
///
/// let x = Mat::from_fn(8, 2, |i, j| if j == 0 { 1.0 } else { i as f64 });
/// let y = [0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0];
/// let data = GlmData::builder(x.as_ref(), &y).build()?;
/// let fit = Glm::new(Family::Poisson, Link::Log).fit(&data)?;
/// let table = fit.robust_coefficients(&data, None, SandwichType::Hc1, Level::P95)?;
/// assert!(table.get("x1").is_some());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub mod prelude {
    pub use crate::{
        Absorb, Association, BrantTest, Correlation, ElasticNet, ElasticNetFit, Family, Feols,
        FeolsFit, Fit, FixedEffects, Gee, GeeData, GeeDataBuilder, GeeFit, Glm, GlmData,
        GlmDataBuilder, Link, Mat, MatRef, Multinom, MultinomData, MultinomDataBuilder,
        MultinomFit, NegBin, NegBinFit, OnSeparation, Ordinal, OrdinalData, OrdinalDataBuilder,
        OrdinalFit, OrdinalLink, PenaltyFactors, ResponseScaling, RiskFit, RiskScale, SandwichType,
        ThetaRule, Vcov, between_within, brant, expit, from_columns, risk_regression,
    };
    pub use epistat_core::{CaseWeights, Coefficients, Covariance, Level, Tidy, VarianceKind};
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
