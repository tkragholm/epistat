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
//! (levels, intervals, estimates, covariances, coefficient tables, weights
//! and input errors), is always on as [`core`]. The feature `all` turns on
//! every crate.
//!
//! | feature | module | what it holds | R |
//! |---|---|---|---|
//! | `survival` (default) | `survival` | Cox, Fine-Gray and multi-state regression, Kaplan-Meier, Aalen-Johansen, pseudo-observations and prediction metrics | `survival`, `cmprsk`, `mstate`, `riskRegression` |
//! | `glm` (default) | `glm` | generalised linear models, negative binomial, GEE, ordinal and multinomial models, elastic net, fixed-effects least squares | `glm`, `MASS`, `geepack`, `nnet`, `glmnet`, `fixest` |
//! | `epi` (default) | `epi` | rates, Mantel-Haenszel and standardised estimates, SIRs, E-values, bias analysis, Rosenbaum bounds | `epitools`, `epiR`, `popEpi`, `EValue`, `episensr` |
//! | `matching` | `matching` | treatment-group and risk-set matching, balance and effects after matching | `MatchIt`, `Epi::ccwc`, `optmatch` |
//! | `causal` | `causal` | AIPW, TMLE, entropy balancing, CBPS and the parametric g-formula | `riskRegression::ate`, `tmle`, `WeightIt`, `gfoRmula` |
//! | `did` | `did` | staggered and two-period difference-in-differences and their relatives | `did`, `DRDID`, `fixest::sunab`, `didimputation` |
//! | `honestdid` | `honestdid` | sensitivity of event studies to parallel trends, power of pre-trend tests | `HonestDiD`, `pretrends` |
//! | `semicontinuous` | `semicontinuous` | two-part, Tweedie and log-normal models for costs | `glm` with `statmod::tweedie` |
//! | `mixed` | `mixed` | linear and generalised linear mixed models with one grouping factor | `lme4` |
//! | `impute` | `impute` | multiple imputation by chained equations | `mice` |
//! | `register` | `register` | person-time, Lexis splits, ages, code sets, comorbidity indices, drug exposure periods | `Epi`, `heaven`, `comorbidity`, `AdhereR` |
//! | `sequences` | `sequences` | distances between state sequences, k-medoids and silhouettes | `TraMineR`, `WeightedCluster` |
//! | `inference` | `inference` | influence functions, sandwich and bootstrap variances, pooling, p-value adjustment | `sandwich`, `boot`, `mice::pool`, `p.adjust` |
//! | `stats` | `stats` | distribution functions, quantiles, sums and weighted moments | `stats` |
//! | `linalg` | `linalg` | dense solves with fallbacks, regression products and spline bases | `solve`, `crossprod`, `splines::ns` |
//! | `optim` | `optim` | BFGS, Nelder-Mead, Brent, root finding and simplex methods | `optim`, `optimize`, `uniroot` |
//! | `rng` | `rng` | `SplitMix64` streams and bootstrap draws | none: R's `set.seed` streams are not reproduced |
//!
//! The features `arrow`, `serde`, `denmark` and `rand` pass on the features
//! of the same name to the crates that are on: Apache Arrow input to
//! matching and survival, serde for core's types and register's ICD-10
//! chapters, Statistics Denmark's price index in register, and `rand`'s
//! traits on rng's streams. The default feature `parallel` turns on faer's
//! threads in the numerical crates that are on; without it faer runs on one
//! thread and the crates build for WebAssembly.
//!
//! [`prelude`] holds the names a first program needs from every crate that
//! is on. With the default features, a rate ratio and a Cox model:
//!
//! ```
//! use epistat::prelude::*;
//!
//! // Events and person-years in two groups, as epitools::rateratio.
//! let table = PersonTime2 {
//!     exposed_events: 30.0,
//!     exposed_time: 1_200.0,
//!     unexposed_events: 12.0,
//!     unexposed_time: 1_500.0,
//! };
//! let rr = rates::rate_ratio(&table, Level::P95)?.expect("events in both groups");
//! assert!((rr.estimate - 3.125).abs() < 1e-12);
//!
//! // coxph(Surv(time, event) ~ arm)
//! let time = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0];
//! let event = [1, 0, 1, 1, 1, 1, 0, 1, 1, 0, 1, 0];
//! let arm = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0];
//! let x = from_columns(&[&arm], false)?;
//! let data = SurvData::builder(&time, &event).build()?;
//! let fit = cox::fit(&data, x.as_ref(), &CoxOptions::default())?;
//! let hazard_ratio = fit.tidy()?.exp().expect("log hazard ratios");
//! assert!(hazard_ratio.get("x0").is_some());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! Each crate's own documentation, under its module here, has its methods,
//! a table from R calls to epistat calls, and its references.
//!
//! # Errors
//!
//! Each crate has one error type, `epistat::survival::Error`,
//! `epistat::glm::Error` and so on, with a stable code read through
//! [`core::Classify`]. Every one of them, and a refused fit of any crate,
//! converts into [`Error`], so a program that calls several crates returns
//! `Result<_, epistat::Error>` and keeps the code and the crate of each
//! failure. The prelude holds no error type.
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

/// Causal effect estimators, `epistat-causal`: AIPW, TMLE, entropy balancing,
/// CBPS and the parametric g-formula. Feature `causal`.
#[cfg(feature = "causal")]
pub use epistat_causal as causal;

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
/// A name that two crates' preludes give to different items is left out
/// whenever either crate is on, so that turning on a feature never changes
/// or breaks what a name means in a program. Such a name is reached through
/// its module:
///
/// | name | items | crates |
/// |---|---|---|
/// | `balance` | `epi::balance`, `causal::balance` | `epi`, `causal` |
/// | `Band` | `did::Band`, `inference::curve::Band` | `did`, `inference` |
/// | `missing` | `causal::missing`, `did::missing` | `causal`, `did` |
/// | `Regularisation` | `linalg::Regularisation`, `semicontinuous::Regularisation` | `linalg`, `semicontinuous` |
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

    // A private name shadows the glob re-exports of the same name, so the
    // prelude does not export it. Both lints name exactly that.
    #[cfg(any(feature = "epi", feature = "causal"))]
    #[expect(hidden_glob_reexports, unused_imports, reason = "withheld")]
    use self::Withheld as balance;
    #[cfg(any(feature = "did", feature = "inference"))]
    #[expect(hidden_glob_reexports, unused_imports, reason = "withheld")]
    use self::Withheld as Band;
    #[cfg(any(feature = "causal", feature = "did"))]
    #[expect(hidden_glob_reexports, unused_imports, reason = "withheld")]
    use self::Withheld as missing;
    #[cfg(any(feature = "linalg", feature = "semicontinuous"))]
    #[expect(hidden_glob_reexports, unused_imports, reason = "withheld")]
    use self::Withheld as Regularisation;

    /// Stands in for the names left out of the prelude.
    #[expect(dead_code, reason = "it only shadows names")]
    enum Withheld {}
}
