//! Statistics for register-based epidemiology: survival analysis, regression,
//! epidemiological measures, matching, causal estimators,
//! difference-in-differences and the tools of register data, each checked
//! against the R package it follows and with results that do not depend on
//! the number of threads.
//!
//! The methods live in separate crates, `epistat-survival`, `epistat-glm` and
//! the others. This crate gathers them behind one feature each: the feature
//! `survival` turns on `epistat-survival`, which is then the module
//! [`survival`], and so on. `epistat-core`, the types every crate shares
//! (tables, levels, intervals, estimates, covariances, coefficient tables,
//! weights and errors), is always on as [`core`]. The feature `all` turns on
//! every crate but `epistat-frame`, which reads and writes Parquet files.
//!
//! | feature | module | what it holds | R |
//! |---|---|---|---|
//! | `survival` (default) | `survival` | Cox, Fine-Gray and multi-state regression, Kaplan-Meier, Aalen-Johansen, relative survival, pseudo-observations and prediction metrics | `survival`, `cmprsk`, `mstate`, `relsurv`, `riskRegression` |
//! | `glm` (default) | `glm` | generalised linear models, negative binomial, GEE, ordinal and multinomial models, elastic net, fixed-effects least squares | `glm`, `MASS`, `geepack`, `nnet`, `glmnet`, `fixest` |
//! | `epi` (default) | `epi` | rates, Mantel-Haenszel and standardised estimates, SIRs, E-values, bias analysis, Rosenbaum bounds, balance | `epitools`, `epiR`, `popEpi`, `EValue`, `episensr` |
//! | `matching` | `matching` | treatment-group and risk-set matching, balance and effects after matching | `MatchIt`, `Epi::ccwc`, `optmatch` |
//! | `causal` | `causal` | AIPW, TMLE, weighting, instrumental variables, mediation and the parametric g-formula | `riskRegression::ate`, `tmle`, `WeightIt`, `ivmodel`, `CMAverse`, `gfoRmula` |
//! | `did` | `did` | staggered and two-period difference-in-differences and their relatives | `did`, `DRDID`, `fixest::sunab`, `didimputation` |
//! | `honestdid` | `honestdid` | sensitivity of event studies to parallel trends, power of pre-trend tests | `HonestDiD`, `pretrends` |
//! | `semicontinuous` | `semicontinuous` | two-part, Tweedie and log-normal models for costs | `glm` with `statmod::tweedie` |
//! | `mixed` | `mixed` | linear and generalised linear mixed models with one grouping factor | `lme4` |
//! | `impute` | `impute` | multiple imputation by chained equations | `mice` |
//! | `register` | `register` | person-time, Lexis splits, ages, code sets, comorbidity indices, drug exposure periods | `Epi`, `heaven`, `comorbidity`, `AdhereR` |
//! | `sequences` | `sequences` | distances between state sequences, k-medoids and silhouettes | `TraMineR`, `WeightedCluster` |
//! | `inference` | `inference` | influence functions, sandwich and bootstrap variances, pooling, p-value adjustment | `sandwich`, `boot`, `mice::pool`, `p.adjust` |
//! | `stats` | `stats` | distribution functions, quantiles, sums, weighted moments and tests | `stats` |
//! | `linalg` | `linalg` | dense solves with fallbacks, regression products, designs and spline bases | `solve`, `crossprod`, `model.matrix`, `splines::ns` |
//! | `optim` | `optim` | BFGS, Nelder-Mead, Brent, root finding and simplex methods | `optim`, `optimize`, `uniroot` |
//! | `rng` | `rng` | `SplitMix64` streams, bootstrap draws and folds | none: R's `set.seed` streams are not reproduced |
//! | `arrow` | `arrow` | Arrow record batches as tables, and result tables as batches | `arrow` |
//! | `frame` | `frame` | joins, groups, sorts and expressions on tables, and Parquet and CSV files | `dplyr`, `arrow::read_parquet` |
//!
//! The features `serde`, `denmark` and `rand` pass on the features of the
//! same name to the crates that are on: serde for core's types and
//! register's ICD-10 chapters, Statistics Denmark's price index in register,
//! and `rand`'s traits on rng's streams. The default feature `parallel` turns
//! on faer's threads in the numerical crates that are on; without it faer
//! runs on one thread and the crates build for WebAssembly.
//!
//! # A first program
//!
//! Every method reads a [`Table`](core::Table): named columns of numbers,
//! booleans, text, factors or dates, borrowed from the caller's vectors or
//! from Arrow arrays. A method is a specification. Its constructor takes what
//! the method cannot do without, setters named as in every other method
//! (`outcome`, `treatment`, `terms`, `strata`, `cluster`, `weights`, `level`,
//! `policy`) take the rest, and `fit` reads the columns the roles name. The
//! result prints as R prints it, gives its coefficients through
//! [`Tidy`](core::Tidy) and turns into a table with
//! [`Fitted::to_table`](core::Fitted::to_table). [`prelude`] holds the names
//! a program needs from every crate that is on.
//!
//! Survival, regression and rates, with the default features:
//!
//! ```
//! use epistat::prelude::*;
//!
//! // Twelve persons: the time of the event or of censoring, the status,
//! // the arm and the age.
//! let data = Table::builder()
//!     .col("time", [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0])
//!     .col("status", [1, 0, 1, 1, 1, 1, 0, 1, 1, 0, 1, 0])
//!     .col("arm", ["a", "b", "a", "b", "a", "b", "a", "b", "a", "b", "b", "a"])
//!     .col("age", [61.0, 54.0, 70.0, 48.0, 66.0, 59.0, 72.0, 51.0, 63.0, 57.0, 49.0, 68.0])
//!     .build()?;
//!
//! // coxph(Surv(time, status) ~ arm + age)
//! let cox = Cox::new(Surv::right("time", "status"))
//!     .terms(Terms::new().factor("arm").numeric("age"))
//!     .fit(&data)?;
//! println!("{cox}");
//! let hazard_ratio = cox.ratio("arm[b]")?;
//! assert!(hazard_ratio.estimate > 0.0);
//!
//! // survfit(Surv(time, status) ~ arm), read at time 5
//! let km = Survfit::new(Surv::right("time", "status")).strata("arm").fit(&data)?;
//! assert_eq!(km.at(5.0)?.len(), 2);
//!
//! // glm(status ~ arm + age, family = binomial)
//! let logistic = Glm::binomial(Link::Logit)
//!     .outcome("status")
//!     .terms(Terms::new().factor("arm").numeric("age"))
//!     .fit(&data)?;
//! let odds_ratio = logistic.ratio("arm[b]")?;
//! assert!(odds_ratio.estimate > 0.0);
//!
//! // epitools::rateratio on events and person-years by treatment
//! let cohort = Table::builder()
//!     .col("treated", [true, true, false, false])
//!     .col("events", [30.0, 12.0, 9.0, 4.0])
//!     .col("person_years", [1200.0, 400.0, 1500.0, 300.0])
//!     .build()?;
//! let arms = PersonTime2::from_table(&cohort, "treated", "events", "person_years")?;
//! println!("rate ratio {}", rates::rate_ratio(&arms, Level::P95)?);
//! # Ok::<(), epistat::Error>(())
//! ```
//!
//! Matching and causal effects, with the features `matching` and `causal`:
//!
//! ```
//! # #[cfg(all(feature = "matching", feature = "causal"))] {
//! use epistat::prelude::*;
//!
//! let treated: Vec<bool> = (0..12).map(|i| i < 4).collect();
//! let people = Table::builder()
//!     .col("treat", &treated[..])
//!     .col("age", [30.0, 42.0, 25.0, 51.0, 28.0, 33.0, 45.0, 22.0, 39.0, 60.0, 31.0, 48.0])
//!     .col("y", [3.0, 4.5, 2.0, 5.0, 2.5, 3.5, 4.0, 1.5, 3.0, 6.0, 2.5, 4.5])
//!     .build()?;
//!
//! // matchit(treat ~ age), then the effect in the matched sample
//! let matched = MatchGroups::new(Estimand::Att)
//!     .treatment("treat")
//!     .terms(Terms::new().numeric("age"))
//!     .fit(&people)?;
//! println!("{}", matched.balance(&people)?);
//! let att = matched.effect(MatchOutcome::linear("y")).fit(&people)?;
//! println!("{}", att.difference());
//!
//! // riskRegression::ate with linear outcome and logistic propensity models
//! let aipw = Aipw::new(Estimand::Ate, Family::Gaussian)
//!     .outcome("y")
//!     .treatment("treat")
//!     .terms(["age"])
//!     .fit(&people)?;
//! println!("{aipw}");
//! # }
//! # Ok::<(), epistat::Error>(())
//! ```
//!
//! Difference-in-differences and register spans, with the features `did`
//! and `register`:
//!
//! ```
//! # #[cfg(all(feature = "did", feature = "register"))] {
//! use epistat::prelude::*;
//!
//! // Twenty units over four years: ten first treated in year 3, whose
//! // outcome rises by 2 from then on, and ten never treated.
//! let (mut unit, mut year, mut first, mut y) = (vec![], vec![], vec![], vec![]);
//! for u in 0..20_i64 {
//!     for t in 1..=4_i64 {
//!         unit.push(u);
//!         year.push(t);
//!         first.push((u < 10).then_some(3_i64));
//!         y.push((u % 4) as f64 + 0.5 * t as f64 + if u < 10 && t >= 3 { 2.0 } else { 0.0 });
//!     }
//! }
//! let panel = Table::builder()
//!     .col("id", unit)
//!     .col("year", year)
//!     .col("first_treat", first.as_slice())
//!     .col("y", y)
//!     .build()?;
//!
//! // att_gt(yname = "y", tname = "year", idname = "id", gname = "first_treat"),
//! // then aggte(type = "dynamic")
//! let att = AttGt::new(Comparison::NeverTreated)
//!     .id("id")
//!     .period("year")
//!     .first_treated("first_treat")
//!     .outcome("y")
//!     .fit(&panel)?;
//! println!("{}", att.aggregate(&Aggregation::dynamic())?);
//!
//! // Overlapping hospital stays of one person merged into spans.
//! let stays = Table::builder()
//!     .col("person", [1_u32, 1, 1, 2])
//!     .unix_days("from", vec![1_i64, 4, 20, 1])
//!     .unix_days("to", vec![5_i64, 9, 22, 3])
//!     .build()?;
//! let spans = MergeSpans::new("from", "to").id("person").apply(&stays)?;
//! println!("{spans}");
//! # }
//! # Ok::<(), epistat::Error>(())
//! ```
//!
//! # Refusals and errors
//!
//! A fit that ends without converging, or a logistic model with separation,
//! is refused: [`FitError::Refused`](core::FitError::Refused) holds the fit
//! and the reason, and the program decides whether to use it. A
//! [`FitPolicy`](core::FitPolicy) on the specification accepts such an end
//! ahead of time, and the fit then says what was accepted under its table.
//! Any other failure is [`FitError::Failed`](core::FitError::Failed) with
//! the crate's error.
//!
//! ```
//! use epistat::prelude::*;
//!
//! let data = Table::builder()
//!     .col("dead", [false, false, true, true])
//!     .col("dose", [1.0, 2.0, 3.0, 4.0])
//!     .build()?;
//! // The dose separates the outcomes completely.
//! match Glm::binomial(Link::Logit).outcome("dead").terms("dose").fit(&data) {
//!     Ok(fit) => println!("{fit}"),
//!     Err(FitError::Refused(refused)) => println!("refused: {}", refused.refusal()),
//!     Err(error) => return Err(error.into()),
//! }
//! let accepted = Glm::binomial(Link::Logit)
//!     .outcome("dead")
//!     .terms("dose")
//!     .policy(FitPolicy::strict().accept_separation())
//!     .fit(&data)?;
//! println!("{accepted}");
//! # Ok::<(), epistat::Error>(())
//! ```
//!
//! Each crate has one error type, `epistat::survival::Error`,
//! `epistat::glm::Error` and so on. Every error names its failure with a
//! [`Concept`](core::Concept), read through
//! [`Classify::code`](core::Classify::code), whose code, such as
//! `input.no_column` or `fit.not_converged`, is the same in every crate.
//! Every crate's error, and a refused fit of any crate, converts into
//! [`Error`], so a program that calls several crates returns
//! `Result<_, epistat::Error>` and keeps the code and the crate of each
//! failure. The prelude holds no error type.
//!
//! # From R
//!
//! The R function each specification follows. Each crate's documentation,
//! under its module here, has a fuller table, with the R arguments and the
//! setters that take them, and its references.
//!
//! | R | epistat |
//! |---|---|
//! | `survfit` | `survival::AalenJohansen`, `survival::Multistate`, `survival::Survfit` |
//! | `Epi::apc.fit` | `survival::Apc` |
//! | `riskRegression::Score` | `survival::Brier`, `survival::Calibration`, `survival::Score` |
//! | `cch` | `survival::CaseCohort` |
//! | `clogit` | `survival::Clogit` |
//! | `relsurv::cmp.rel` | `survival::CmpRel` |
//! | `concordance` | `survival::Concordance` |
//! | `survcondense` | `survival::Condense` |
//! | `coxph` | `survival::Cox`, `survival::Frailty`, `survival::Msreg` |
//! | `WeightIt::coxph_weightit` | `survival::CoxphWeightit` |
//! | `riskRegression::CSC` | `survival::Csc` |
//! | `cmprsk::crr` | `survival::FineGray` |
//! | `rstpm2::stpm2` | `survival::Flexpar` |
//! | `TrialEmulation::initiators` | `survival::Initiators` |
//! | `riskRegression::ipcw` | `survival::Ipcw` |
//! | `adjustedCurves::adjustedsurv` | `survival::IptwKm` |
//! | `ipw::ipwtm` | `survival::Ipwtm` |
//! | `Epi::glm.Lexis` | `survival::LexisRates` |
//! | `coxme::coxme` | `survival::LogNormalFrailty` |
//! | `mstate::msfit` | `survival::Msfit` |
//! | `multipleNCC::wpl` | `survival::Ncc` |
//! | `mstate::probtrans` | `survival::Probtrans` |
//! | `pseudo` | `survival::Pseudo` |
//! | `pyears` | `survival::Pyears` |
//! | `survRM2::rmst2` | `survival::Rmst` |
//! | `royston` | `survival::Royston` |
//! | `relsurv::rsadd` | `survival::Rsadd` |
//! | `relsurv::rs.diff` | `survival::RsDiff` |
//! | `relsurv::rs.surv` | `survival::RsSurv` |
//! | `rttright` | `survival::Rttright` |
//! | `SCCS::standardsccs` | `survival::Sccs` |
//! | `survSplit` | `survival::SplitTimes` |
//! | `riskRegression::ate` | `survival::AipwSurvival`, `survival::Standardise` |
//! | `Surv2` | `survival::Surv2` |
//! | `survcheck` | `survival::Survcheck` |
//! | `survdiff` | `survival::Survdiff` |
//! | `survexp` | `survival::Survexp` |
//! | `survreg` | `survival::Survreg` |
//! | `tmerge` | `survival::Tmerge` |
//! | `anova` | `glm::Anova` |
//! | `brant::brant` | `glm::Brant` |
//! | `gnm::gnm` | `glm::ConditionalPoisson` |
//! | `glmnet::glmnet` | `glm::ElasticNet` |
//! | `fixest::feols` | `glm::Feols` |
//! | `logistf::logistf` | `glm::firth::Firth` |
//! | `geepack::geeglm` | `glm::Gee` |
//! | `glm` | `glm::Glm`, `glm::LogBinomial` |
//! | `pscl::hurdle` | `glm::Hurdle` |
//! | `nnet::multinom` | `glm::Multinom` |
//! | `MASS::glm.nb` | `glm::NegBin` |
//! | `MASS::polr` | `glm::Ordinal` |
//! | `AER::dispersiontest` | `glm::Overdispersion` |
//! | `quantreg::rq` | `glm::QuantReg` |
//! | `step` | `glm::stepwise::Step` |
//! | `pscl::zeroinfl` | `glm::ZeroInfl` |
//! | `cobalt::bal.tab` | `epi::balance::BalanceTable` |
//! | `fisher.test` | `epi::fisher::Fisher` |
//! | `ks.test` | `epi::balance::KolmogorovSmirnov` |
//! | `Matching::Match` | `matching::abadie_imbens::AbadieImbens` |
//! | `matchit` | `matching::MatchGroups` |
//! | `marginaleffects::avg_comparisons` | `matching::MatchOutcome` |
//! | `Epi::ccwc` | `matching::RiskSet` |
//! | `riskRegression::ate` | `causal::Aipw` |
//! | `ivmodel::AR.test` | `causal::AndersonRubin` |
//! | `CBPS::CBPS` | `causal::Cbps` |
//! | `ivmodel::CLR` | `causal::Clr` |
//! | `table` | `causal::positivity::EmptyCells` |
//! | `WeightIt::weightit` | `causal::EntropyBalance`, `causal::Gps`, `causal::Ipw` |
//! | `stdReg::stdGlm` | `causal::Gcomputation` |
//! | `DTRreg::DTRreg` | `causal::GEstimation` |
//! | `gfoRmula::gformula` | `causal::gformula::GFormula` |
//! | `WeightIt::glm_weightit` | `causal::GpsOutcome` |
//! | `CMAverse::cmest` | `causal::MediateInterventional`, `causal::MediateWeighting` |
//! | `regmedint::regmedint` | `causal::MediateRegression` |
//! | `WeightIt::weightitMSM` | `causal::MsmOutcome` |
//! | `ipw::ipwtm` | `causal::MsmWeights` |
//! | `tmle::tmle` | `causal::Tmle` |
//! | `survtmle::survtmle` | `causal::TmleSurvival` |
//! | `AER::ivreg` | `causal::TwoSls`, `causal::WaldIv` |
//! | `did::aggte` | `did::Aggregation` |
//! | `did::att_gt` | `did::AttGt` |
//! | `bacondecomp::bacon` | `did::Bacon` |
//! | `contdid::cont_did` | `did::ContDid` |
//! | `DIDmultiplegtDYN::did_multiplegt_dyn` | `did::Dcdh` |
//! | `etwfe::etwfe` | `did::Etwfe` |
//! | `didimputation::did_imputation` | `did::Imputation` |
//! | `fixest::sunab` | `did::Sunab` |
//! | `synthdid::synthdid_estimate` | `did::SynthDid` |
//! | `triplediff::ddd` | `did::TripleDid` |
//! | `fixest::feols` | `did::Twfe` |
//! | `DRDID::drdid_panel` | `did::TwoPeriod` |
//! | `did2s::did2s` | `did::TwoStage` |
//! | `pretrends::pretrends` | `honestdid::Pretrends` |
//! | `HonestDiD::createSensitivityResults` | `honestdid::Sensitivity` |
//! | `lm` | `semicontinuous::LogNormal` |
//! | `brms::brm` | `semicontinuous::mtp::Mtp` |
//! | `glm` | `semicontinuous::Tweedie`, `semicontinuous::TwoPart` |
//! | `lme4::glmer` | `mixed::Glmm` |
//! | `lme4::lmer` | `mixed::Lmm` |
//! | `mice::mice` | `impute::Impute` |
//! | `AdhereR::compute.treatment.episodes` | `register::ExposurePeriods` |
//! | `Epi::splitLexis` | `register::Lexis` |
//! | `WeightedCluster::wcKMedoids` | `sequences::KMedoids` |
//! | `t.test` | `stats::TTest` |
//! | `optim` | `optim::Bfgs`, `optim::NelderMead` |
//! | `optimize` | `optim::Brent` |
//! | `uniroot` | `optim::Itp` |
//!
//! # Determinism
//!
//! Every estimator gives the same bits on the same input whatever the number
//! of threads, and a bootstrap replicate depends on its seed and number
//! only. The last bits can differ between platforms, because the system's
//! mathematical library and the vector instructions faer selects differ.
#![warn(missing_docs)]

mod error;

pub use error::Error;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

// The workspace README's example starts from this crate. Only rustdoc's test
// run reads the file, so the package needs no copy of it.
#[cfg(doctest)]
#[doc = include_str!("../../../README.md")]
struct WorkspaceReadmeDoctests;

/// The types every epistat crate shares, `epistat-core`.
pub use epistat_core as core;

/// Arrow record batches as tables, and result tables as batches,
/// `epistat-arrow`. Feature `arrow`.
#[cfg(feature = "arrow")]
pub use epistat_arrow as arrow;

/// Causal effect estimators, `epistat-causal`: AIPW, TMLE, entropy balancing,
/// CBPS and the parametric g-formula. Feature `causal`.
#[cfg(feature = "causal")]
pub use epistat_causal as causal;

/// Joins, groups, sorts and expressions on tables, and Parquet and CSV
/// files, `epistat-frame`. Feature `frame`, which `all` leaves off.
#[cfg(feature = "frame")]
pub use epistat_frame as frame;

/// Difference-in-differences, `epistat-did`. Feature `did`.
#[cfg(feature = "did")]
pub use epistat_did as did;

/// Epidemiological measures and sensitivity analyses, `epistat-epi`. Feature
/// `epi`.
#[cfg(feature = "epi")]
pub use epistat_epi as epi;

/// Generalised linear models, `epistat-glm`. Feature `glm`.
#[cfg(feature = "glm")]
pub use epistat_glm as glm;

/// HonestDiD sensitivity analysis and the power of pre-trend tests,
/// `epistat-honestdid`. Feature `honestdid`.
#[cfg(feature = "honestdid")]
pub use epistat_honestdid as honestdid;

/// Multiple imputation by chained equations, `epistat-impute`. Feature
/// `impute`.
#[cfg(feature = "impute")]
pub use epistat_impute as impute;

/// Influence functions, sandwich and bootstrap variances and intervals,
/// `epistat-inference`. Feature `inference`.
#[cfg(feature = "inference")]
pub use epistat_inference as inference;

/// Dense linear algebra with fallbacks, `epistat-linalg`. Feature `linalg`.
#[cfg(feature = "linalg")]
pub use epistat_linalg as linalg;

/// Matching for cohort studies, `epistat-matching`. Feature `matching`.
#[cfg(feature = "matching")]
pub use epistat_matching as matching;

/// Linear and generalised linear mixed models, `epistat-mixed`. Feature
/// `mixed`.
#[cfg(feature = "mixed")]
pub use epistat_mixed as mixed;

/// Optimisation, `epistat-optim`. Feature `optim`.
#[cfg(feature = "optim")]
pub use epistat_optim as optim;

/// Tools for register data, `epistat-register`. Feature `register`.
#[cfg(feature = "register")]
pub use epistat_register as register;

/// Reproducible random streams and bootstrap draws, `epistat-rng`. Feature
/// `rng`.
#[cfg(feature = "rng")]
pub use epistat_rng as rng;

/// Models for semicontinuous outcomes such as costs,
/// `epistat-semicontinuous`. Feature `semicontinuous`.
#[cfg(feature = "semicontinuous")]
pub use epistat_semicontinuous as semicontinuous;

/// State sequence analysis, `epistat-sequences`. Feature `sequences`.
#[cfg(feature = "sequences")]
pub use epistat_sequences as sequences;

/// Distribution functions, quantiles, sums and moments, `epistat-stats`.
/// Feature `stats`.
#[cfg(feature = "stats")]
pub use epistat_stats as stats;

/// Survival and multi-state methods, `epistat-survival`. Feature `survival`.
#[cfg(feature = "survival")]
pub use epistat_survival as survival;

/// The preludes of `epistat-core` and of every crate that is on.
///
/// No two preludes give one name to different items, so turning on a
/// feature never changes or breaks what a name means in a program.
///
/// The shared traits, acceptances, units and result types are core's,
/// named once whichever crates are on: `Estimator`, `Fitted`, `Tidy`,
/// `Predict`, `FitError`, `FitPolicy`, `Missing`, `Curve`, `Test`, `Vcov`,
/// `StandardErrors`, `Weights`, `Table` and the others of
/// `epistat::core::prelude`.
///
/// `Factor` is the factor of a design, `linalg::design::Factor`, and
/// `Terms` the terms it belongs to. No crate's `Error` is in the prelude.
///
/// ```
/// use epistat::prelude::*;
///
/// let data = Table::builder()
///     .col("age", &[30.0, 41.0, 52.0, 38.0, 60.0, 45.0, 33.0, 58.0])
///     .col("sex", &["F", "M", "F", "M", "M", "F", "F", "M"])
///     .col("visits", &[1.0, 3.0, 2.0, 2.0, 5.0, 1.0, 0.0, 4.0])
///     .build()?;
/// let fit = Glm::poisson(Link::Log)
///     .outcome("visits")
///     .terms(Terms::new().numeric("age").factor(Factor::new("sex").reference("M")))
///     .fit(&data)?;
/// assert!(fit.ratio("sex[F]").is_ok());
/// # Ok::<(), epistat::Error>(())
/// ```
pub mod prelude {
    pub use epistat_core::prelude::*;

    #[cfg(feature = "causal")]
    pub use epistat_causal::prelude::*;
    #[cfg(feature = "did")]
    pub use epistat_did::prelude::*;
    #[cfg(feature = "epi")]
    pub use epistat_epi::prelude::*;
    #[cfg(feature = "glm")]
    pub use epistat_glm::prelude::*;
    #[cfg(feature = "honestdid")]
    pub use epistat_honestdid::prelude::*;
    #[cfg(feature = "impute")]
    pub use epistat_impute::prelude::*;
    #[cfg(feature = "inference")]
    pub use epistat_inference::prelude::*;
    #[cfg(feature = "linalg")]
    pub use epistat_linalg::prelude::*;
    #[cfg(feature = "matching")]
    pub use epistat_matching::prelude::*;
    #[cfg(feature = "mixed")]
    pub use epistat_mixed::prelude::*;
    #[cfg(feature = "optim")]
    pub use epistat_optim::prelude::*;
    #[cfg(feature = "register")]
    pub use epistat_register::prelude::*;
    #[cfg(feature = "rng")]
    pub use epistat_rng::prelude::*;
    #[cfg(feature = "semicontinuous")]
    pub use epistat_semicontinuous::prelude::*;
    #[cfg(feature = "sequences")]
    pub use epistat_sequences::prelude::*;
    #[cfg(feature = "stats")]
    pub use epistat_stats::prelude::*;
    #[cfg(feature = "survival")]
    pub use epistat_survival::prelude::*;
}
