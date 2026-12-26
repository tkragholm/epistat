//! Epidemiological measures and sensitivity analyses, checked against R.
//!
//! | module | what it holds | R |
//! |---|---|---|
//! | [`rates`] | rates with exact intervals, rate ratios and differences, directly standardised rates and their ratio and difference | `epitools`, `epiR`, `dsr` |
//! | [`mantel_haenszel`] | Mantel-Haenszel odds ratio, risk ratio, risk difference, rate ratio and rate difference, Breslow-Day and homogeneity tests | `epiR`, `metafor` |
//! | [`sir`] | standardised incidence ratios with exact, Byar, Wald and profile intervals, tests of homogeneity and trend | `popEpi`, `epitools` |
//! | [`standardisation`] | the weights of direct standardisation onto the exposed, or of any group onto the mix of another | `MatchIt` |
//! | [`agreement`] | sensitivity, specificity, predictive values and Cohen's kappa of a classification against a reference | `epiR`, `irr` |
//! | [`decomposition`] | the Kitagawa decomposition of a difference in rates, with the variances of its parts | `DasGuptR` |
//! | [`excess_contrast`] | the excess of the exposed in one group against that in another: the difference and the ratio, crude and standardised, with standard errors under one clustering or two crossed ones | |
//! | [`evalue`] | E-values for risk, odds and hazard ratios and differences, and for selection | `EValue` |
//! | [`bias`] | quantitative bias analysis, simple and probabilistic, of misclassification, selection and confounding | `episensr` |
//! | [`rosenbaum`] | Rosenbaum bounds for matched designs | `rbounds`, `sensitivitymv`, `sensitivitymw`, `sensitivity2x2xk` |
//! | [`bounds`] | bounds on the average effect of a binary treatment without point identification: Manski's, under monotone treatment response and selection, within strata, with a binary instrument, and under a limited departure from exchangeability with its tipping point; sharp bounds on the risk ratio; the Imbens-Manski interval and the intersection-bounds inference of Chernozhukov, Lee and Rosen | `bpbounds` |
//! | [`sequence_symmetry`] | prescription sequence symmetry analysis: crude, null-effect and adjusted sequence ratios with exact intervals | |
//! | [`signed_rank`] | the signed rank statistic, its exact and normal tails | `stats::wilcox.test` |
//! | [`heterogeneity`] | Cochran's test of heterogeneity between independent estimates, with their pooled mean | `metafor` |
//! | [`fisher`] | Fisher's exact test of a 2 x 2 table, the conditional maximum likelihood odds ratio and its exact interval | `stats::fisher.test` |
//! | [`exact_logistic`] | exact conditional logistic regression: conditional and median unbiased estimates, exact intervals, sufficient statistic, probability and score tests | Stata `exlogistic`, `survival::clogit(method = "exact")` |
//! | [`tables`] | the 2 x 2 table and the person-time table every measure starts from | |
//! | [`crude`] | the crude risks, risk difference and risk ratio of two groups from one record per person | `stats::prop.test`, `epiR::epi.2by2` |
//! | [`balance`] | covariate balance tables: standardised mean differences, variance ratios, eCDF and eQQ distances, Cramér's V, and the Kolmogorov-Smirnov test | `cobalt`, `MatchIt`, `stats::ks.test` |
//! | [`engine`] | the same methods on slices and views, for other crates' code | |
//!
//! The [`prelude`] holds the names a first program uses. A rate per 1000
//! person-years, a rate ratio and a Mantel-Haenszel odds ratio from one row
//! per person, and a standardised incidence ratio:
//!
//! ```
//! use epistat_epi::prelude::*;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let data = Table::builder()
//!     .col("sex", &["F", "F", "F", "F", "M", "M", "M", "M"])
//!     .col("treated", &[true, true, false, false, true, true, false, false])
//!     .col("admitted", &[true, false, true, false, true, true, false, true])
//!     .col("events", &[3.0, 1.0, 0.0, 2.0, 4.0, 2.0, 1.0, 1.0])
//!     .col("person_years", &[310.0, 290.0, 400.0, 350.0, 280.0, 300.0, 380.0, 410.0])
//!     .build()?;
//!
//! let arms = PersonTime2::from_table(&data, "treated", "events", "person_years")?;
//! let treated = PersonTime { events: arms.exposed_events, time: arms.exposed_time };
//! let per_1000 = Per::new(1000.0, TimeUnit::Years);
//! let rate = rates::crude_rate(treated, Level::P95, per_1000, TimeUnit::Years)?;
//! println!("rate per 1000 person-years {rate}");
//! let rr = rates::rate_ratio(&arms, Level::P95)?;
//! println!("rate ratio {rr}");
//!
//! let tables = mantel_haenszel::tables_from_table(&data, "sex", "treated", "admitted")?;
//! let pooled = mantel_haenszel::odds_ratio(&tables, Level::P95)?;
//! println!("odds ratio within sex {}", pooled.estimate());
//!
//! let events = ObservedExpected { observed: 30.0, expected: 20.0 };
//! let ratio = sir::sir(events, Level::P95, SirInterval::Exact)?;
//! assert!((ratio.estimate - 1.5).abs() < 1e-12);
//! # Ok(())
//! # }
//! ```
//!
//! # Results and levels
//!
//! An estimate with its uncertainty is an [`epistat_core::Estimate`]: the
//! estimate, its standard error, an [`epistat_core::Interval`] at the level
//! asked for and a p-value, each `None` where the method does not define
//! it, and the [`epistat_core::Scale`] on which the standard error and the
//! interval were formed. Input that leaves a whole estimate or test
//! undefined, such as a rate over no person-time or a ratio with no expected
//! events, is the error [`Error::Undefined`] or a variant of its own, all
//! with the code `fit.undefined`; a part that is undefined inside a result,
//! such as the risk ratio of [`crude::CrudeRisks`] without cases, is `None`.
//! Every interval takes an
//! [`epistat_core::Level`], whose default is a confidence of 0.95 and which
//! keeps the number the caller gave, so `Level::confidence(0.95)` and
//! `Level::alpha(0.05)` give the limits R gives for `conf.level = 0.95` and
//! `alpha = 0.05`. The sensitivity values of [`rosenbaum`] take the level of
//! a one-sided test, whose alpha is the significance level.
//!
//! # Names shared between modules
//!
//! [`rates::rate_ratio`] and [`mantel_haenszel::rate_ratio`] are the crude
//! and the pooled rate ratio, and the same holds for `rate_difference`. They
//! keep their names and are called through their modules: with both modules
//! imported by glob, the bare name is ambiguous.
//!
//! The distribution functions these rest on are in `epistat_stats::dist`.
//! Nothing uses fused multiply-add, so results are the same on every
//! platform.
//!
//! ## From R
//!
//! | R | epistat |
//! |---|---|
//! | `popEpi::sir(...)` for one stratum | [`sir::sir`] with [`sir::SirInterval`] |
//! | `popEpi::sir(...)` homogeneity and trend tests | [`sir::sir_homogeneity`], [`sir::sir_trend`] |
//! | `stats::poisson.test(O, E)` p-value | the p-value of [`sir::sir`] |
//! | `stats::fisher.test(matrix(c(a, c, b, d), 2))` | [`fisher::Fisher::test`] |
//! | `epitools::ageadjust.direct(count, pop, stdpop = w)` | [`rates::direct_standardised`] |
//! | `popEpi::rate(...)` standardised rate | [`rates::direct_standardised`] |
//! | `prop.test(c(a, c), c(a + b, c + d), correct = FALSE)` interval | the difference of [`crude::crude_risks`] |
//! | `metafor::rma.mh(measure = "OR")` | [`mantel_haenszel::odds_ratio`] |
//! | `metafor::rma.mh(measure = "RR")` | [`mantel_haenszel::risk_ratio`] |
//! | `stats::mantelhaen.test(x, correct = TRUE)` | [`mantel_haenszel::cmh_test`] with [`mantel_haenszel::Continuity::Yates`] |
//! | `EValue::evalues.RR(est, lo, hi)` | [`evalue::evalues`] with an [`epistat_core::Estimate`] and [`evalue::EffectMeasure::RiskRatio`] |
//! | `EValue::evalues.HR(est, lo, hi, rare)` | [`evalue::evalues`] with [`evalue::EffectMeasure::HazardRatio`] |
//! | `EValue::svalues.RR(est, lo, hi)` | [`evalue::selection_evalues_rr`] |
//! | `episensr::confounders(...)` | [`bias::adjust_confounding`] |
//! | `bpbounds::bpbounds(p, fmt = "trivariate")` | [`bounds::instrument::iv_bounds`] |
#![warn(missing_docs)]

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

pub mod agreement;
pub mod balance;
pub mod bias;
pub mod bounds;
mod conditional;
pub mod crude;
pub mod decomposition;
pub mod engine;
mod error;
pub mod evalue;
mod exact;
pub mod exact_logistic;
pub mod excess_contrast;
pub mod fisher;
pub mod heterogeneity;
mod limits;
pub mod mantel_haenszel;
pub mod rates;
pub mod rosenbaum;
pub mod sequence_symmetry;
pub mod signed_rank;
pub mod sir;
pub mod standardisation;
pub mod tables;

pub use error::Error;
pub use tables::{Counts2x2, PersonTime, PersonTime2};

// Types of other crates that the public signatures name, so that a caller
// needs no second dependency, and no second version of one, to use them.
pub use epistat_core::spec::{List, Setter};
pub use epistat_core::{Classify, ErrorKind, InputError};
pub use epistat_inference::bootstrap::Replicated;
pub use epistat_linalg::{Error as LinalgError, design::Terms};

/// The names a first program uses: the tables, the modules of measures, and
/// the specifications and result types of the main functions, with core's
/// prelude, which holds the shared traits and the types their signatures
/// take.
///
/// ```
/// use epistat_epi::prelude::*;
///
/// let data = Table::builder()
///     .col("treated", &[true, true, true, false, false, false])
///     .col("case", &[true, true, false, true, false, false])
///     .build()?;
/// let table = Counts2x2::from_table(&data, "treated", "case")?;
/// let pooled = mantel_haenszel::odds_ratio(&[table], Level::P95)?;
/// assert!((pooled.estimate().estimate - 4.0).abs() < 1e-12);
/// # Ok::<(), epistat_epi::Error>(())
/// ```
pub mod prelude {
    pub use epistat_core::prelude::*;

    pub use crate::balance::{BalanceTable, KolmogorovSmirnov};
    pub use crate::bias::{
        ByExposure, ByOutcome, Corrected, Dist, ExposureMisclass, OutcomeMisclass, ProbOptions,
        ProbResult, SeSp, Selection,
    };
    pub use crate::decomposition::Decomposition;
    pub use crate::evalue::{EValues, EffectMeasure, Outcome};
    pub use crate::exact_logistic::{ExactFit, ExactLogistic};
    pub use crate::fisher::{Fisher, FisherTest};
    pub use crate::mantel_haenszel::{BreslowDay, Continuity};
    pub use crate::rates::{RatioInterval, Standardised, Strata};
    pub use crate::rosenbaum::{WilcoxonBounds, WilcoxonDistribution};
    pub use crate::sir::{ObservedExpected, SirInterval, SirStrata};
    pub use crate::{
        Counts2x2, PersonTime, PersonTime2, balance, bias, bounds, crude, decomposition, evalue,
        exact_logistic, fisher, mantel_haenszel, rates, rosenbaum, signed_rank, sir,
        standardisation, tables,
    };
}
