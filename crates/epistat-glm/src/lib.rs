//! Generalised linear models fitted by iteratively reweighted least squares,
//! as R's `glm.fit` does.
//!
//! [`Glm`] is the specification of a model, R's `glm` call: the family and
//! link, the columns of the outcome, weights, offset and clusters by name,
//! the covariates as [`Terms`](epistat_linalg::design::Terms), and the
//! controls. [`Glm::fit`] reads them from a [`Table`](epistat_core::Table),
//! builds the design with an intercept, and returns a [`GlmFit`], whose
//! coefficients are named by the design (`age`, `sex[M]`, `ns(bmi)[2]`). A
//! fit that did not converge, or a binomial outcome the covariates separate,
//! is refused with the fit inside the error unless the specification's
//! policy accepts it. The families and links, with their formulas, are
//! described in the documentation of [`Family`] and [`Link`]. The fit is
//! checked against R's `glm()`, including the `NA` that R reports for an
//! aliased column, which is `None` here. The [`fit`] module explains the
//! method, with its formulas, edge cases and references. The [`prelude`]
//! holds the names a first program needs, and [`engine`] the views a crate
//! that has built its own design fits through.
//!
//! A logistic regression with an odds ratio by its design name, and a
//! Poisson rate model whose exposure is the person-time:
//!
//! ```
//! use epistat_glm::prelude::*;
//!
//! let age = [30.0, 41.0, 52.0, 38.0, 60.0, 45.0, 33.0, 58.0, 49.0, 36.0, 55.0, 42.0];
//! let sex = ["F", "M", "F", "M", "M", "F", "F", "M", "F", "M", "F", "M"];
//! let admitted = [false, true, true, false, true, false, false, true, false, true, true, false];
//! let data = Table::builder()
//!     .col("age", &age)
//!     .col("sex", &sex)
//!     .col("admitted", &admitted)
//!     .build()?;
//! let fit = Glm::binomial(Link::Logit)
//!     .outcome("admitted")
//!     .terms(Terms::new().numeric("age").factor("sex"))
//!     .fit(&data)?;
//! println!("{fit}");
//! let or_male = fit.ratio("sex[M]")?;
//! assert!(or_male.estimate > 1.0);
//!
//! // glm(events ~ treated + offset(log(person_years)), family = poisson)
//! let cohort = Table::builder()
//!     .col("events", &[2.0, 5.0, 1.0, 7.0, 3.0, 4.0])
//!     .col("person_years", &[410.0, 380.0, 290.0, 520.0, 330.0, 450.0])
//!     .col("treated", &[false, true, false, true, true, false])
//!     .build()?;
//! let poisson = Glm::poisson(Link::Log)
//!     .outcome("events")
//!     .terms("treated")
//!     .exposure("person_years")
//!     .fit(&cohort)?;
//! println!("rate ratio {}", poisson.ratio("treated[true]")?);
//!
//! // Rates per 1000 person-years, untreated and treated.
//! let per_1000 = Table::builder()
//!     .col("treated", [false, true])
//!     .col("person_years", [1000.0; 2])
//!     .build()?;
//! let rates = poisson.predict(&per_1000, Prediction::Response)?;
//! assert_eq!(rates.f64("estimate")?.len(), 2);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! [`multinom`] fits the multinomial logit, the model of the generalised
//! propensity score, as `nnet::multinom()` does.
//!
//! [`negbin`] fits the negative binomial model with $\theta$ estimated by maximum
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
//! (sibling) estimator is [`Feols`] with one factor, and
//! [`between_within`](engine::between_within) splits columns into family
//! means and deviations. [`within`] fits the same one-factor model from
//! fixed-point sums, which do not depend on the order of the rows, with the
//! pairs cluster bootstrap of its coefficients in one call.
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
//! selection procedure.
//!
//! [`zeroinfl`] fits hurdle and zero-inflated Poisson and negative binomial
//! models with a logit zero part, as `pscl::hurdle` and `pscl::zeroinfl` do.
//!
//! [`separation`] finds separation of a binomial outcome before any fit, as
//! `detectseparation::detect_separation` does, and names the coefficients
//! that go to infinity; [`Glm::fit`] runs it before a binomial fit unless
//! the policy accepts separation. [`profile`] gives the profile likelihood intervals of a fit's
//! coefficients, as `confint()` on a `glm`, with an infinite limit where
//! separation or a group of zero counts lets a coefficient go to infinity.
//! [`firth`] fits Firth's penalised logistic regression, as `logistf`, with
//! Wald and profile penalised likelihood intervals, penalised likelihood
//! ratio tests, and the FLIC and FLAC corrections of the intercept.
//!
//! [`propensity`] gives inverse probability of treatment weights from a
//! logistic propensity model for the ATE, ATT, ATC, ATO, ATM and an optimal
//! subset, with what the variance of a weighted outcome estimate needs to
//! include the estimation of the model.
//!
//! [`tidy`] describes the coefficient tables every fit gives through
//! [`epistat_core::Tidy`], by the data's column names, and
//! [`GlmFit::sandwich`], the robust covariance from the fit and its data.
//!
//! # Conventions
//!
//! Each model is a specification whose `fit` takes a
//! [`Table`](epistat_core::Table) and reads its roles by column name, and
//! whose `fit_data` takes one borrowed view of a built design from
//! [`engine`], checked once by its builder. A fit that did not converge is
//! refused through [`FitError`](epistat_core::FitError), with the fit inside,
//! unless the specification's [`FitPolicy`](epistat_core::FitPolicy) accepts
//! it. Every covariance is an [`epistat_core::Covariance`], which knows its
//! dimension. Every fallible function returns the one [`Error`], whose
//! concept and origin [`epistat_core::Classify`] gives. Results have private
//! fields or are `#[non_exhaustive]`, and [`expit`] is that of
//! `epistat_stats::logistic`.
//!
//! The default feature `parallel` turns on faer's threads through
//! `epistat-linalg`. Without it faer runs on one thread, the results have the
//! same bits and the crate builds for WebAssembly, where rayon, which the
//! crate's own loops use, runs on the calling thread.
//!
//! A fit of [`Glm`], its sandwich and the test for separation run their loops
//! over rows on the calling thread inside `epistat_linalg::serial::run`, with
//! the same bits, so that a caller that runs many fits in parallel, such as a
//! bootstrap, can keep each fit to its own worker.
//!
//! ## From R
//!
//! | R | epistat |
//! |---|---|
//! | `glm(y ~ age + sex, family = binomial, data)` | [`Glm::binomial`]`(`[`Link::Logit`]`).outcome("y").terms(Terms::new().numeric("age").factor("sex")).fit(&data)` |
//! | `glm(..., weights = w)` for prior, frequency or sampling weights, `offset = o`, `start = s` | [`Glm::weights`] with [`Weights`](epistat_core::Weights), [`Glm::offset`], [`Glm::start`] |
//! | `glm(y ~ 0 + f)` | [`Glm::no_intercept`] |
//! | `sandwich::vcovCL(fit, cluster = ~ family)` as the table's covariance | [`Glm::cluster`] |
//! | `sandwich::vcovHC(fit, type = "HC3")` as the table's covariance | [`Glm::vcov`]`(Vcov::Robust)` with [`Glm::sandwich`]`(`[`SandwichType::Hc3`]`)` |
//! | `predict(fit, newdata, type = "response")` | [`predict`](epistat_core::Predict::predict)`(&new, `[`Prediction::Response`](epistat_core::Prediction::Response)`)` |
//! | `summary(fit)$coefficients`, `exp(coef(fit))` | [`Tidy::tidy`](epistat_core::Tidy::tidy) on a [`GlmFit`], then `exp()` on the table |
//! | `sandwich::vcovHC(fit, type = "HC0")`, `"HC1"`, `"HC3"`, `sandwich::vcovCL(fit, cluster = g)` | [`GlmFit::sandwich`] with `Vcov::Robust` or `Vcov::Cluster`, under [`Glm::sandwich`] with [`SandwichType::Unadjusted`], [`SandwichType::Hc1`] or [`SandwichType::Hc3`] |
//! | `glm(..., method = "detect_separation")` of detectseparation | [`separation::check`]`(&data)` |
//! | `confint(fit)` on a `glm` | [`GlmFit::profile_intervals`]`(&data, &Profile::default())` |
//! | `logistf(y ~ x)` of logistf | [`Firth::fit`](firth::Firth::fit)`(&data)` on a table |
//! | `sandwich::estfun(fit)`, `sandwich::bread(fit)` | [`GlmFit::scores`], [`GlmFit::bread`] |
//! | `MASS::glm.nb(y ~ x)` | [`NegBin::new`]`().fit(&data)` |
//! | `glmnet::glmnet(x, y, alpha = 1, lambda = l)` | [`ElasticNet::lasso`]`(family, l).fit(&data)`; `alpha = 0` is [`ElasticNet::ridge`] |
//! | `glmnet(..., standardize = FALSE, penalty.factor = f)` | [`ElasticNet::lasso`]`(family, l).penalty_factor(f)`, with an unpenalised intercept column; the response scaling and the rescaling of `f` are glmnet's by default |
//! | the same objective without glmnet's scalings | `.scaling(ResponseScaling::None).penalty_scaling(PenaltyFactors::AsGiven)` |
//! | `fixest::feols(y ~ x \| fe, cluster = ~g)` | [`Feols`]`::new().outcome("y").terms(t).fixed_effects(vec!["fe".into()]).cluster("g").fit(&data)` |
//! | `fwildclusterboot::boottest(fit, param = "x", clustid = "g", B = 9999)` | [`FeolsFit::wild_bootstrap`] or [`GlmFit::wild_bootstrap`] with [`wild::Hypothesis::Coefficient`] and [`wild::WildBootstrap::new`] |
//! | `MASS::polr(y ~ x, method = "logistic")` | [`Ordinal::new`]`(`[`OrdinalLink::Logit`]`).outcome("y").terms(t).fit(&data)` |
//! | `nnet::multinom(y ~ x)` | [`Multinom::new`]`().outcome("y").terms(t).fit(&data)` |
//! | `residuals(fit, type = "pearson")`, `hatvalues(fit)`, `rstudent(fit)`, `cooks.distance(fit)` | [`GlmFit::residuals`], [`GlmFit::leverages`], [`GlmFit::influence`] |
//! | `predict(fit, newdata, se.fit = TRUE)` | [`GlmFit::predictions`] |
//! | `anova(m0, m1, test = "Chisq")`, `drop1(fit, test = "F")` | [`Anova::new`]`().compare(&m0, &m1, &data)`, [`GlmFit::drop1`]`(&data, test)` on the fit's table |
//! | `AER::dispersiontest(fit, trafo = 2)` | [`Overdispersion::new`]`().trafo(`[`Trafo::Quadratic`]`).test(&fit, &data)` |
//! | `car::linearHypothesis(fit, c("b", "c"), vcov. = vcovHC(fit, "HC3"))` | [`GlmFit::wald_test`] with `Vcov::Robust`, under [`Glm::sandwich`]`(`[`SandwichType::Hc3`]`)` |
//! | `multcomp::glht(fit, linfct = L)` | [`GlmFit::linear_combinations`] |
//! | `add1(fit, scope, test = "Chisq")`, `step(fit, direction = "both", k = log(n))` | [`GlmFit::add1`], [`stepwise::Step::new`]`(model).criterion(Criterion::Bic).select(&data)` |
//! | `ResourceSelection::hoslem.test(y, p, g = 10)`, `rms::val.prob(p, y)` | [`calibration::hosmer_lemeshow`], [`calibration::calibration_line`] |
//! | `pscl::hurdle(y ~ x \| z, dist = "negbin")`, `pscl::zeroinfl(y ~ x \| z)` | [`Hurdle::new`]`(`[`CountDist::NegBin`]`).outcome("y").terms(x).zero_terms(z).fit(&data)`, and the same with [`ZeroInfl::new`] |
//! | `glm(y ~ x, family = binomial(link = "log"))`, `logbin::logbin(y ~ x)` | [`LogBinomial::new`]`().fit(&data)` |
//! | `quantreg::rq(y ~ x, tau = c(0.1, 0.5, 0.9))`, `summary(fit, se = "nid")` | [`QuantReg::new`]`().outcome("y").terms(t).fit_quantiles(&data, &taus)` with [`QrVariance::Nid`] |
//! | `fixest::fepois(y ~ x \| family)`, `gnm(y ~ x, eliminate = family, family = poisson)` | [`ConditionalPoisson::new`]`().outcome("y").group("family").terms(t).fit(&data)` |
//! | `geepack::geeglm(y ~ x, id = g, corstr = "exchangeable")` | [`Gee::new`]`(family, link, `[`Correlation::Exchangeable`]`).fit(&data)` on a [`GeeData`] |
#![warn(missing_docs)]

pub mod absorb;
pub mod attributable;
mod between;
mod bind;
pub mod calibration;
mod columns;
pub mod conditional_poisson;
mod data;
pub mod diagnostics;
pub mod elastic_net;
pub mod engine;
mod error;
mod family;
pub mod feols;
pub mod firth;
pub mod fit;
mod fitted;
mod from_table;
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
pub mod propensity;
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
pub use between::{BetweenWithin, BetweenWithinSplit};
pub use conditional_poisson::{ConditionalPoisson, ConditionalPoissonFit};
pub(crate) use data::{GeeData, GlmData, MultinomData, OrdinalData};
pub use diagnostics::{GoodnessOfFit, InfluenceMeasures, Residual, ResidualDf};
pub use elastic_net::{ElasticNet, ElasticNetFit, PenaltyFactors, ResponseScaling};
pub use epistat_linalg::{Mat, MatRef};
pub use epistat_stats::logistic::expit;
pub use error::Error;
pub use family::{Family, Link};
pub use feols::{Feols, FeolsCovariance, FeolsFit, FeolsVcov, GDf, KFixef, Ssc};
pub use fit::{ConvergenceRule, Glm, GlmFit, StepHalving};
pub use gee::{Association, Correlation, Gee, GeeFit, GeeScale, RobustVariance};
pub use hypotheses::{RobustReference, WaldReference, WaldVcov};
pub use logbinomial::{LogBinomial, LogBinomialFit};
pub use multinom::{Multinom, MultinomFit};
pub use negbin::{NegBin, NegBinFit, ThetaRule};
pub use nested::{Anova, AnovaTest, Deletion, Drop1, NestedTest};
pub use ordinal::{Brant, BrantTest, Ordinal, OrdinalFit, OrdinalLink};
pub use overdispersion::{Alternative, DispersionTest, Overdispersion, Trafo};
pub use park::{ClassicPark, ClassicParkTest, Park, ParkStart, ParkTest};
pub use prediction::Predictions;
pub use propensity::{Propensity, PropensityWeights};
pub use quantreg::{Bandwidth, QrVariance, QuantReg, QuantRegFit};
pub use robust::{CheckedFit, RiskFit, RiskRegression, RiskScale, SandwichType};
pub use within::{Centre, Within, WithinFit};
pub use zeroinfl::{CountDist, Hurdle, ZeroCountFit, ZeroCountPrediction, ZeroInfl, ZeroModel};

// Types of other crates that the public signatures name, so that a caller
// needs no second dependency, and no second version of one, to use them.
pub use epistat_core::spec::{List, Setter};
pub use epistat_core::{Classify, ErrorKind, Estimate, Glance, InputError, Test, WeightKind};
pub use epistat_inference::{Clusters, Error as InferenceError};
pub use epistat_inference::{Influence, bootstrap::Replicated};
pub use epistat_linalg::design::{Coding, Intercept};
pub use epistat_linalg::{Error as LinalgError, MatMut};
pub use epistat_optim::Error as OptimError;
pub use epistat_stats::Error as StatsError;
pub use epistat_stats::weighted::WeightSummary;

/// The names a first program needs: the core traits and types, the crate's
/// own models, fits, tests and the enums their setters take, and the terms
/// of a design and the sandwich form, which the setters also take.
///
/// ```
/// use epistat_glm::prelude::*;
///
/// let data = Table::builder()
///     .col("y", &[0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0])
///     .col("x", &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
///     .build()?;
/// let fit = Glm::poisson(Link::Log)
///     .outcome("y")
///     .terms("x")
///     .vcov(Vcov::Robust)
///     .fit(&data)?;
/// assert!(fit.tidy()?.get("x").is_some());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub mod prelude {
    pub use crate::{
        Absorb, Anova, AnovaTest, Association, BetweenWithin, BetweenWithinSplit, Brant, BrantTest,
        ClassicPark, ClassicParkTest, ConditionalPoisson, ConditionalPoissonFit, Correlation,
        CountDist, DispersionTest, ElasticNet, ElasticNetFit, Family, Feols, FeolsFit,
        FixedEffects, Gee, GeeFit, GeeScale, Glm, GlmFit, Hurdle, Link, LogBinomial,
        LogBinomialFit, Multinom, MultinomFit, NegBin, NegBinFit, NestedTest, Ordinal, OrdinalFit,
        OrdinalLink, Overdispersion, Park, ParkTest, PenaltyFactors, Propensity, PropensityWeights,
        QuantReg, QuantRegFit, ResponseScaling, RiskFit, RiskRegression, RiskScale, RobustVariance,
        SandwichType, ThetaRule, Trafo, Within, WithinFit, ZeroCountFit, ZeroInfl,
    };
    pub use epistat_core::prelude::*;
    pub use epistat_linalg::design::{Factor, Knots, Spline, Terms};
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
