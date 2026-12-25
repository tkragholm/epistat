//! Difference-in-differences: group-time average treatment effects for
//! staggered adoption, their aggregations, two-period doubly robust
//! estimators, with influence-function inference.
//!
//! # The estimators
//!
//! - ATT(g,t), the average effect at time `t` on the cohort first treated at
//!   `g` \[1\], in [`att_gt`]: [`att_gt::AttGt`] on a table or a
//!   [`StaggeredPanel`], by the doubly robust estimator, inverse probability weighting or outcome
//!   regression, on a panel or repeated cross-sections, after
//!   `did::att_gt`'s pre-processing, and the efficient estimator over all
//!   baseline periods \[3\]. The result aggregates by event time, cohort,
//!   calendar time or overall as `did::aggte` does, with the multiplier
//!   bootstrap and uniform bands ([`att_gt::AttGtFit::aggregate`]), and gives
//!   simultaneous bands over the cells, the Wald pre-test of `att_gt` and the
//!   event study HonestDiD takes.
//! - The two-period estimators of `DRDID` \[2\] on a table or a
//!   [`TwoPeriodData`], a panel of outcome changes or a repeated
//!   cross-section:
//!   [`two_period::TwoPeriod`] by the improved, doubly robust, traditional
//!   doubly robust, inverse probability weighting or outcome regression
//!   estimator, with the nuisance models of the panel doubly robust
//!   estimator in [`engine::nuisance`].
//! - Compositional changes in repeated cross-sections \[4\]:
//!   [`did_cc::DidCc`] under either assumption and the Hausman test of
//!   stationarity [`did_cc::DidCc::test`].
//! - Doubly robust triple differences \[5\]: [`triple_did::TripleDid`].
//! - The average causal response to a continuous treatment \[6\]:
//!   [`continuous::ContDid`], with the sieve's basis as a
//!   [`continuous::BasisSpec`].
//! - Two-way fixed-effects regressions, static and event study with binned
//!   end points, as `fixest::feols` fits them: [`Twfe`], and the
//!   Goodman-Bacon decomposition \[11\] of the static estimate into its 2x2
//!   comparisons as `bacondecomp::bacon`: [`Bacon`].
//! - Event-study effects for treatments that switch on and off or take
//!   several values, as `DIDmultiplegtDYN` of de Chaisemartin and
//!   D'Haultfoeuille \[8\]: [`Dcdh`] on a table or a [`SwitchingPanel`],
//!   whose treatment need not be absorbing and whose outcomes and
//!   treatments may be missing.
//! - Synthetic difference-in-differences \[9\], synthetic control and the
//!   plain difference-in-differences beside them, as R's `synthdid` computes
//!   them: [`SynthDid`], standard errors by placebo, bootstrap or jackknife
//!   through [`SynthDid::variance`], and staggered adoption cohort by
//!   cohort in [`SynthDid::fit_staggered`]. The module [`synthdid`] gives the
//!   algorithm.
//! - The power of the pre-trends test and the distortion after passing it,
//!   after Roth \[10\], are in the crate `epistat-honestdid`, which takes
//!   the event study of [`att_gt::AttGtFit::event_study`].
//! - The imputation estimator of Borusyak, Jaravel and Spiess \[12\]:
//!   [`Imputation`]; and the two-stage estimator of Gardner \[13\]:
//!   [`TwoStage`]. Both absorb the unit and period effects of the
//!   untreated rows with `epistat_glm::absorb`, so their cost is linear in
//!   the rows.
//! - The interaction-weighted event study of Sun and Abraham \[14\], as
//!   `fixest::sunab` and `fixest::aggregate` compute it: [`Sunab`], with
//!   the cohort and relative period coefficients and their aggregates by
//!   relative period, by cohort and overall.
//! - Wooldridge's extended two-way fixed-effects regression \[15\] and its
//!   average effects, as `etwfe::etwfe` and `etwfe::emfx` compute them:
//!   [`Etwfe`], for linear models and, by [`Etwfe::family`], for
//!   the Poisson and logit models.
//!
//! Each estimator is a specification whose `fit` reads the columns its
//! roles name from a [`Table`](epistat_core::Table) and whose other door
//! takes a validated view such as a [`StaggeredPanel`]. The fixed-effects
//! family clusters its covariances by the panel's clusters and returns its estimates as
//! [`epistat_core::Estimate`]s with intervals at the options' `level`, its
//! covariances as [`epistat_core::Covariance`] and its influence functions as
//! [`epistat_inference::Influence`], each under the cluster rule of its R
//! reference.
//! - The two-period ATT when the pre-treatment outcome is missing at random,
//!   after Testa, Kennedy and Reimherr \[16\]: [`MissingDid`] with
//!   parametric nuisance models, with or without cross-fitting, and
//!   [`MissingDid::fit_predictions`] for out-of-fold predictions of any
//!   learner, on a table or a validated [`MissingData`]; the module [`missing_did`] gives
//!   the algorithm.
//! - The sensitivity analysis of Rambachan and Roth \[7\] is in the crate
//!   `epistat-honestdid`, on the same event study.
//!
//! The [`prelude`] holds the names a first program needs. ATT(g,t) on a
//! panel, its event-time aggregation and the event study that
//! `epistat-honestdid` takes:
//!
//! ```
//! use epistat_did::prelude::*;
//!
//! // Twenty units over four periods: ten first treated in period 3, whose
//! // outcome rises by 2 from then on, and ten never treated.
//! let (mut unit, mut period, mut cohort, mut y) = (vec![], vec![], vec![], vec![]);
//! for u in 0..20_i64 {
//!     for t in 1..=4_i64 {
//!         unit.push(u);
//!         period.push(t);
//!         cohort.push((u < 10).then_some(3_i64));
//!         let effect = if u < 10 && t >= 3 { 2.0 } else { 0.0 };
//!         y.push((u % 4) as f64 + 0.5 * t as f64 + effect);
//!     }
//! }
//! let table = Table::builder()
//!     .col("id", unit)
//!     .col("year", period)
//!     .col("first_treat", cohort.as_slice())
//!     .col("y", y)
//!     .build()?;
//! let fit = AttGt::new(Comparison::NeverTreated)
//!     .id("id")
//!     .period("year")
//!     .first_treated("first_treat")
//!     .outcome("y")
//!     .base_period(BasePeriod::Universal)
//!     .fit(&table)?;
//! let dynamic = fit.aggregate(&Aggregation::dynamic())?;
//! assert!((dynamic.overall().unwrap().estimate - 2.0).abs() < 1e-12);
//! let study = fit.event_study(&Aggregation::dynamic())?;
//! assert_eq!(study.reference(), -1);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Which estimator
//!
//! | estimator | data | treatment | comparison by default | anticipation | covariates | event study for HonestDiD | R function |
//! |---|---|---|---|---|---|---|---|
//! | [`att_gt::AttGt`] | a table or a [`StaggeredPanel`], panel or [`cross_sections`](engine::StaggeredPanel::cross_sections) | absorbing, binary | required | yes, [`AttGt::anticipation`](att_gt::AttGt::anticipation) | yes | [`AttGtFit::event_study`](att_gt::AttGtFit::event_study), universal base | `did::att_gt`, `aggte` |
//! | [`two_period::TwoPeriod`] | a table or a [`TwoPeriodData`] | binary, two periods | the untreated | no | yes | no | `DRDID` |
//! | [`Twfe`] | panel | absorbing, binary | every other row, through the fixed effects | no | yes | [`TwfeFit::event_study`] | `fixest::feols` |
//! | [`Sunab`] | panel | absorbing, binary | never treated and cohorts without a treated row | no | yes | [`SunabFit::event_study`] | `fixest::sunab` |
//! | [`Etwfe`] | panel | absorbing, binary | not yet treated | no | yes | no | `etwfe::etwfe`, `emfx` |
//! | [`Imputation`] | panel | absorbing, binary | untreated rows | no | yes | no | `didimputation::did_imputation` |
//! | [`TwoStage`] | panel | absorbing, binary | untreated rows | no | yes | no | `did2s::did2s` |
//! | [`SynthDid`] | balanced panel | block adoption, staggered through [`SynthDid::fit_staggered`] | never treated | no | no | no | `synthdid` |
//! | [`Dcdh`] | a table or a [`SwitchingPanel`] | switching, several values | not yet switched, same baseline | no | controls | no | `DIDmultiplegtDYN` |
//! | [`continuous::ContDid`] | two periods | continuous dose | untreated units | no | no | no | `contdid` |
//! | [`did_cc::DidCc`], [`triple_did::TripleDid`], [`MissingDid`] | two periods | binary | the untreated | no | yes | no | none, `triplediff::ddd`, none |
//!
//! The same panel under the defaults therefore estimates against different
//! comparison groups: `att_gt` against the never treated, `etwfe` against
//! the not yet treated. Only `att_gt` has an anticipation option; for the
//! others shift the first treated periods by hand. A never-treated unit's
//! first treated period is `None`; R's `did` codes it 0, which
//! [`StaggeredPanel`] refuses among positive periods, and
//! [`cohort_from_r`] converts R's 0, `Inf` and `NA` into a column the
//! specifications read.
//!
//! R's `att_gt` and `aggte` bootstrap and print uniform bands by default.
//! Here the default is analytic and pointwise, because a bootstrap needs a
//! seed; [`att_gt::AggteBand::Uniform`] with a bootstrap in the aggregation gives
//! R's printed table, whose intervals are simultaneous and have no p-value.
//!
//! ## From R
//!
//! | R | epistat |
//! |---|---|
//! | `did::att_gt(yname, tname, idname, gname, data, control_group = "nevertreated")` | [`AttGt::new`](att_gt::AttGt::new)`(Comparison::NeverTreated).outcome(..).period(..).id(..).first_treated(..).fit(&table)` |
//! | `att_gt(..., base_period = "universal", anticipation = 1)` | the setters [`base_period`](att_gt::AttGt::base_period) and [`anticipation`](att_gt::AttGt::anticipation) |
//! | `att_gt(..., panel = FALSE)` | no [`id`](att_gt::AttGt::id) |
//! | `aggte(fit, type = "dynamic")` | [`AttGtFit::aggregate`](att_gt::AttGtFit::aggregate) with [`Aggregation::dynamic`](att_gt::Aggregation::dynamic)`()` |
//! | `aggte(..., bstrap = TRUE, cband = TRUE)` | [`Aggregation::bootstrap`](att_gt::Aggregation::bootstrap)`(Bootstrap::new(999, Seed(s))).cband(AggteBand::Uniform)` |
//! | `HonestDiD::honest_did(es)` | [`AttGtFit::event_study`](att_gt::AttGtFit::event_study), then `epistat_honestdid::honest::Sensitivity` |
//! | `DRDID::drdid_panel`, `drdid_rc`, `drdid_imp_panel` | [`two_period::TwoPeriod`] |
//! | `fixest::feols(y ~ i(rel, ref = -1) \| id + t)` | [`Twfe`] |
//! | `bacondecomp::bacon(y ~ d, data, id_var, time_var)` | [`Bacon`] |
//! | `fixest::feols(y ~ sunab(cohort, t) \| id + t)`, `aggregate` | [`Sunab`] |
//! | `etwfe::etwfe(...)`, `emfx` | [`Etwfe`] |
//! | `didimputation::did_imputation` | [`Imputation`] |
//! | `did2s::did2s` | [`TwoStage`] |
//! | `synthdid::synthdid_estimate`, `vcov` | [`SynthDid`] |
//! | `DIDmultiplegtDYN::did_multiplegt_dyn` | [`Dcdh`] |
//! | `triplediff::ddd` | [`triple_did::TripleDid`] |
//! | `contdid::cont_did` | [`continuous::ContDid`] |
//!
//! Two refusals have no counterpart in R. [`continuous::ContDid`] refuses a
//! dose outside the boundary of its B-spline basis, where `splines::bs`
//! extrapolates with a warning. [`did_cc::DidCc`] refuses clusters: its
//! cross-fitting folds are drawn by row within the four cells, so the rows
//! of one cluster could fall in different folds.
//!
//! # Inference
//!
//! Each estimator returns the influence function $\psi_i$ of every unit, and
//! the standard error of an estimate $\hat\theta$ is
//!
//! $$
//! \mathrm{se}(\hat\theta) = \frac{1}{n} \sqrt{\sum_{i=1}^{n} (\psi_i - \bar\psi)^2}.
//! $$
//!
//! The intervals are $\hat\theta \pm z \thinspace \mathrm{se}$, $z$ the normal
//! quantile of the options' level, or percentile intervals of a Rademacher
//! multiplier bootstrap when the options ask for a `Bootstrap`. With $G$
//! clusters, the units are replaced by the sums of the centred $\psi_i$
//! within each cluster, divided by $n$, without the factor $G / (G - 1)$, as
//! in `did`;
//! [`engine::did_standard_error`] and [`engine::did_covariance`] are that variance. The
//! multiplier bootstrap draws a Rademacher weight per unit or cluster and
//! replicate, each replicate seeded from the caller's seed and its index.
//! Sums run in a fixed order, so the results do not depend on the number of
//! threads.
//!
//! Every result with estimates has a coefficient table through
//! [`epistat_core::Tidy`]. The fixed-effects fits' tables use the fit's own
//! covariance and reference distribution. Those of [`att_gt::AttGtFit`],
//! [`att_gt::Aggte`], [`DcdhFit`], [`SynthDidFit`] and [`BaconDecomposition`] are
//! normal and pointwise, on the covariance of the influence functions
//! (clustered as `did` clusters it), on the fit's covariance, on the
//! variances of [`SynthDid::variance`] without covariances between
//! terms, and without standard errors for the 2x2 comparisons. With a
//! bootstrap or a uniform band the fit's own intervals are the bootstrap's
//! and differ from the table's.
//!
//! # References
//!
//! 1. Callaway B, Sant'Anna PHC. Difference-in-differences with multiple time
//!    periods. J Econom 2021;225(2):200-30. doi:10.1016/j.jeconom.2020.12.001
//! 2. Sant'Anna PHC, Zhao J. Doubly robust difference-in-differences
//!    estimators. J Econom 2020;219(1):101-22.
//!    doi:10.1016/j.jeconom.2020.06.003
//! 3. Chen X, Sant'Anna PHC, Xie H. Efficient difference-in-differences and
//!    event study estimators. Working paper, 2025.
//! 4. Sant'Anna PHC, Xu Q. Difference-in-differences with compositional
//!    changes. Working paper, 2023.
//! 5. Ortiz-Villavicencio M, Sant'Anna PHC. Better understanding triple
//!    differences estimators. Working paper, 2025.
//! 6. Callaway B, Goodman-Bacon A, Sant'Anna PHC. Difference-in-differences
//!    with a continuous treatment. Working paper, 2024.
//! 7. Rambachan A, Roth J. A more credible approach to parallel trends. Rev
//!    Econ Stud 2023;90(5):2555-91. doi:10.1093/restud/rdad018
//! 8. de Chaisemartin C, D'Haultfoeuille X. Difference-in-differences
//!    estimators of intertemporal treatment effects. Rev Econ Stat 2024.
//!    doi:10.1162/rest_a_01414
//! 9. Arkhangelsky D, Athey S, Hirshberg DA, Imbens GW, Wager S. Synthetic
//!    difference-in-differences. Am Econ Rev 2021;111(12):4088-118.
//!    doi:10.1257/aer.20190159
//! 10. Roth J. Pretest with caution: event-study estimates after testing for
//!     parallel trends. Am Econ Rev Insights 2022;4(3):305-22.
//!     doi:10.1257/aeri.20210236
//! 11. Goodman-Bacon A. Difference-in-differences with variation in
//!     treatment timing. J Econom 2021;225(2):254-77.
//!     doi:10.1016/j.jeconom.2021.03.014
//! 12. Borusyak K, Jaravel X, Spiess J. Revisiting event-study designs:
//!     robust and efficient estimation. Rev Econ Stud 2024;91(6):3253-85.
//!     doi:10.1093/restud/rdae007
//! 13. Gardner J. Two-stage differences in differences. Working paper,
//!     2021. arXiv:2207.05943
//! 14. Sun L, Abraham S. Estimating dynamic treatment effects in event
//!     studies with heterogeneous treatment effects. J Econom
//!     2021;225(2):175-99. doi:10.1016/j.jeconom.2020.09.006
//! 15. Wooldridge JM. Two-way fixed effects, the two-way Mundlak regression,
//!     and difference-in-differences estimators. Empir Econ
//!     2025;69:2545-87. doi:10.1007/s00181-025-02807-z
//! 16. Testa L, Kennedy EH, Reimherr M. Efficient difference-in-differences
//!     estimation when outcomes are missing at random. arXiv:2509.25009
//!     [stat.ME]; 2025.
//!
//! [`StaggeredPanel`]: engine::StaggeredPanel
//! [`TwoPeriodData`]: engine::TwoPeriodData
//! [`SwitchingPanel`]: engine::SwitchingPanel
//! [`MissingData`]: engine::MissingData
#![warn(missing_docs)]

pub(crate) mod error;
pub(crate) mod estimators;
pub(crate) mod inference;
pub(crate) mod methods;
#[cfg(test)]
mod tests;
pub(crate) mod types;
pub(crate) mod util;

pub use error::Error;
pub use methods::CrossFitting;
pub use methods::att_gt;
pub use methods::att_gt::{Aggregation, Aggte, AttGt, AttGtFit};
pub use methods::bacon;
pub use methods::bacon::{Bacon, BaconComparison, BaconDecomposition, BaconKind, BaconWithin};
pub use methods::cohort::from_r as cohort_from_r;
pub use methods::continuous;
pub use methods::continuous::ContDid;
pub use methods::dcdh;
pub use methods::dcdh::{
    Dcdh, DcdhAverageTimePeriods, DcdhBootstrap, DcdhBootstrapTerm, DcdhDesign, DcdhEffectsEqual,
    DcdhFit, DcdhHeterogeneity, DcdhPath, DcdhPathResult, DcdhSubgroup, DcdhSwitchDate,
    DcdhSwitchDates, DcdhSwitchers, DcdhTerm,
};
pub use methods::did_cc;
pub use methods::did_cc::{DidCc, DidCcTest};
pub use methods::etwfe;
pub use methods::etwfe::{
    Etwfe, EtwfeCoefficient, EtwfeComparison, EtwfeEffect, EtwfeEffects, EtwfeFamily, EtwfeFit,
    EtwfeTerm, EtwfeType,
};
pub use methods::event_curve;
pub use methods::event_curve::EventCurve;
pub use methods::fixed_baseline;
pub use methods::fixed_baseline::FixedBaseline;
pub use methods::imputation;
pub use methods::imputation::{
    Imputation, ImputationEffect, ImputationFit, ImputationPretrends, ImputationTerm,
    PretrendPeriods, PretrendTerm,
};
pub use methods::missing_did;
pub use methods::missing_did::{
    MissingAssumption, MissingDid, MissingDidFit, MissingNuisance, NestedOutcome, NuisanceModels,
};
pub use methods::sunab;
pub use methods::sunab::{
    Sunab, SunabAggregate, SunabBins, SunabCell, SunabComparison, SunabFit, SunabReference,
    SunabTerm,
};
pub use methods::synthdid;
pub use methods::synthdid::{
    StaggeredSynthDidFit, SynthCohort, SynthDid, SynthDidFit, SynthDraws, SynthFit,
    SynthReplicates, SynthTrace, SynthUndefined, SynthVariance, SynthWeights,
};
pub use methods::term_screen;
pub use methods::term_screen::TermScreen;
pub use methods::triple_did;
pub use methods::triple_did::TripleDid;
pub use methods::twfe;
pub use methods::twfe::{Twfe, TwfeFit, TwfeForm, TwfeTerm};
pub use methods::two_period;
pub use methods::two_period::{TwoByTwo, TwoPeriod};
pub use methods::two_stage;
pub use methods::two_stage::{TwoStage, TwoStageFit, TwoStageForm, TwoStageTerm};

/// The validated views that the specifications bind a table to, and the
/// functions that take views or slices where a specification has a table
/// door. Each specification's `fit_data` takes one of these views; other
/// crates and callers who hold their columns in place build them here.
/// The views and functions follow the crate's version but are not part of
/// its front page.
pub mod engine {
    pub use crate::inference::did_clusters::{
        did_cluster_sums, did_covariance, did_standard_error,
    };
    pub use crate::methods::continuous::data::{ContinuousData, ContinuousDataBuilder};
    pub use crate::methods::dcdh::data::{SwitchingPanel, SwitchingPanelBuilder};
    pub use crate::methods::dcdh::design::{design as dcdh_design, first_switch_dates};
    pub use crate::methods::dcdh::het::heterogeneity as dcdh_heterogeneity;
    pub use crate::methods::dcdh::subsets::{by as dcdh_by, by_path as dcdh_by_path};
    pub use crate::methods::missing_did::data::{
        CrossFitFolds, MissingData, MissingDataBuilder, MissingPredictions, cross_fit_folds,
    };
    pub use crate::methods::staggered::{
        StaggeredPanel, StaggeredPanelBuilder, StaggeredPanelData,
    };
    pub use crate::methods::triple_did::data::{TripleDidData, TripleDidDataBuilder};
    pub use crate::methods::two_period::data::{
        Design as TwoPeriodDesign, TwoPeriodData, TwoPeriodDataBuilder, two_by_two,
    };

    /// The nuisance models of the panel doubly robust estimator, fitted on
    /// a [`TwoPeriodData`].
    pub mod nuisance {
        pub use crate::methods::two_period::nuisance::*;
    }
}

// Types of other crates that the public signatures name, so that a caller
// needs no second dependency, and no second version of one, to use them.
pub use epistat_core::spec::{List, Setter};
pub use epistat_core::{
    Classify, Coefficients, Col, ErrorKind, Glance, InputError, Labels, Panel, SkippedCell,
    VarianceKind,
};
pub use epistat_glm::{Absorb, Error as GlmError, Ssc};
pub use epistat_inference::{Clusters, Error as InferenceError, Influence};
pub use epistat_linalg::MatRef;
pub use epistat_linalg::{Error as LinalgError, design::Terms};
pub use epistat_optim::Error as OptimError;
pub use epistat_rng::Error as RngError;
pub use epistat_stats::Error as StatsError;

/// The names a first program needs: the specifications, their option
/// types, the entry modules, and core's prelude.
///
/// ```
/// use epistat_did::prelude::*;
///
/// let spec = Twfe::new().outcome("y").period("period").id("unit");
/// assert!(spec.get_id().is_some());
/// ```
pub mod prelude {
    pub use crate::CrossFitting;
    pub use crate::att_gt::{
        self, Aggregation, AggteBand, AggteType, AttGt, AttGtFit, BasePeriod, CellEstimator,
        CellWeights, Comparison, PoorOverlap, PretrendWald, SmallNeverTreated, UnbalancedPanel,
    };
    pub use crate::continuous::ContDid;
    pub use crate::did_cc::{DidCc, DidCcTest};
    pub use crate::triple_did::TripleDid;
    pub use crate::two_period::{
        NuisanceOptions, RepeatedCrossSection, TwoByTwo, TwoPeriod, TwoPeriodEstimator,
    };
    pub use crate::{
        Bacon, Dcdh, Etwfe, Imputation, MissingDid, Sunab, SynthDid, Twfe, TwfeForm, TwoStage,
        TwoStageForm, bacon, continuous, dcdh, did_cc, etwfe, imputation, missing_did, sunab,
        synthdid, triple_did, twfe, two_period, two_stage,
    };
    pub use epistat_core::prelude::*;
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
