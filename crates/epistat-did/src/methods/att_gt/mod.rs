//! Group-time average treatment effects for staggered adoption,
//! $\mathrm{ATT}(g,t)$, as R's `did::att_gt` estimates them, and their
//! aggregations, as `did::aggte`.
//!
//! The specification [`AttGt`] fits a table, or a [`StaggeredPanel`], and
//! returns an [`AttGtFit`]: one [`AttGtCell`] per cell attempted, with its estimate or the
//! reason it was skipped, the influence function of the estimated cells and
//! the sample after `did`'s pre-processing. [`AttGtFit::aggregate`] forms the
//! event-study, cohort, calendar and overall summaries, [`AttGtFit::bands`] the
//! simultaneous bands over the cells, [`AttGtFit::pretest`] the Wald pre-test,
//! and [`AttGtFit::event_study`] the event study that HonestDiD takes.
//!
//! # Algorithm
//!
//! For the cohort $g$, a comparison group $C$ (never treated, not yet treated
//! by the later of the cell's two periods, or the never-treated units matched
//! to $g$) and the base period $b$ (the last period before $g$ minus the
//! anticipation under a universal base; under a varying base the same for a
//! post-treatment cell and the previous period for a pre-treatment one), the
//! doubly robust $\mathrm{ATT}(g,t)$ is
//!
//! $$
//! \begin{aligned}
//! \mathrm{ATT}(g,t) &= \mathbb{E}\bigl[ (w_g - w_C(X)) (Y_t - Y_b - m_C(X)) \bigr], \cr
//! w_g &= \frac{G_g}{\mathbb{E} \lbrack G_g \rbrack}, \cr
//! w_C(X) &= \frac{p(X) C / (1 - p(X))}{\mathbb{E}\bigl[ p(X) C / (1 - p(X)) \bigr]},
//! \end{aligned}
//! $$
//!
//! with $p(X)$ the logistic propensity of belonging to $g$ among the units of
//! $g$ and $C$, fitted by maximum likelihood as R's `glm`, and $m_C(X)$ the
//! weighted least-squares regression of $Y_t - Y_b$ on $X$ among the units of
//! $C$ \[2\]. Outcome regression drops the weights $w_C$ and inverse
//! probability weighting drops $m_C$. On a repeated cross-section the outcome
//! is not differenced within a unit and the regressions are fitted by group
//! and period. The covariates are read at the earlier of the cell's two
//! periods, and the intercept is added by the estimator. Before any cell is
//! formed the panel is pre-processed as `did` 2.5.1 does it
//! ([`AttGtSample`]). The efficient estimator of Chen, Sant'Anna and Xie
//! \[3\] combines every pre-treatment baseline by generalised least squares
//! instead ([`CellEstimator::Efficient`]).
//!
//! # Inference
//!
//! Every cell has an influence function $\psi_i$ over the positions of the
//! sample, units on a panel and rows on a repeated cross-section, on the
//! per-unit scale of [`Influence`]: a cell fitted on $n_{\text{cell}}$ of the
//! $n$ positions has its values scaled by $n / n_{\text{cell}}$, as `did`
//! does, so that the cells line up for the aggregations. The standard error
//! of a cell is the two-period estimator's. With clusters in the panel it is
//! $\sqrt{\sum_c s_c^2}$, with $s_c$ the sum of the centred $\psi_i$ in
//! cluster $c$ divided by $n$ and no factor $G / (G - 1)$, as `did` reports
//! it with `clustervars`, and its interval is the normal one. Sums run in a
//! fixed order, so the results do not depend on the number of threads.
//!
//! An aggregation is a weighted mean of the cells. By event time $e$,
//!
//! $$
//! \theta(e) = \sum_g \Pr(G = g \mid G + e \le T) \thinspace \mathrm{ATT}(g, g + e),
//! $$
//!
//! and the cohort, calendar and overall summaries are formed as in `aggte`
//! \[1\]. The cohort shares are estimated, so their influence function enters
//! the variance of the aggregate, as `did:::wif` adds it. The module
//! [`aggte`] gives the details, the fixed-weight alternatives and the
//! multiplier bootstrap.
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
//!
//! The R references are `did` 2.5.1 (`att_gt`, `aggte`, `mboot`) and `DRDID`
//! 1.2.2.

use std::fmt;

use epistat_core::{
    Acceptances, Bootstrap, CellFailure, CodeOrder, Concept, Covariance, Diagnostics, Estimate,
    Estimator, EventStudy, FitError, FitPolicy, InputError, Labels, Level, Missing, SkippedCell,
    Table, WeightKind, Weights, check,
};
use epistat_inference::{ClusterRule, Clusters, Influence, InfluenceScale, Keys};
use epistat_linalg::design::Terms;

use crate::error::{Error, ORIGIN};
use crate::inference::did_clusters::standard_error;
use crate::inference::normal_interval;
use crate::methods::bind::{BoundPanel, NO_EXTRA, PanelRoles};
use crate::methods::staggered::StaggeredPanel;
use crate::types::DrDidConfig;

mod aggregation;
pub mod aggte;
mod bands;
mod efficient;
mod overlap;
mod pair_estimators;
mod panel_pairs;
mod preprocess;
mod pretest;
mod rows;
#[cfg(test)]
mod tests;

pub use crate::methods::two_period::{NuisanceOptions, RepeatedCrossSection};
pub use aggte::{
    Aggregation, Aggte, AggteBand, AggteOverall, AggtePoint, AggteType, CellWeights, UnitCounts,
};
pub use bands::{AttGtBand, AttGtBands};
pub use pretest::PretrendWald;

use rows::Rows;

/// Which units serve as comparison for each cohort, `did`'s `control_group`.
/// It defines the estimand, so [`AttGt::new`] takes it and there is no
/// default.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Comparison {
    /// Units never treated in the sample, `"nevertreated"`.
    NeverTreated,
    /// Units not yet treated at the later of the cell's two periods plus the
    /// anticipation periods, `"notyettreated"`.
    NotYetTreated,
    /// Never-treated units matched to the cell's own cohort, and no others.
    ///
    /// For a risk-set matched panel, where each never-treated unit was sampled
    /// to match a treated unit of one cohort and is observed on that cohort's
    /// calendar. The panel names each never-treated unit's cohort in
    /// [`StaggeredPanelBuilder::comparison_cohort`](crate::engine::StaggeredPanelBuilder::comparison_cohort),
    /// and the unit is a comparator for that cohort's cells only; a unit
    /// matched to none is a comparator for no cell. Not-yet-treated units are
    /// never comparators. No `did` counterpart.
    MatchedNeverTreated,
}

/// How the base period of a cell is chosen, `did`'s `base_period`.
///
/// "Previous" means the previous period in the sorted list of the sample's
/// periods, and the cohort's base is the last period before $g$ minus the
/// anticipation; with consecutive integer periods that is $g - 1$ minus the
/// anticipation.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum BasePeriod {
    /// Pre-treatment cells compare a period with the previous one, and
    /// post-treatment cells use the cohort's base, `"varying"`, `did`'s
    /// default.
    #[default]
    Varying,
    /// Every cell uses the cohort's base, `"universal"`: the fixed-baseline
    /// event study that HonestDiD takes.
    Universal,
}

/// How a panel whose units are not observed in every period is treated,
/// `did`'s `allow_unbalanced_panel`. A repeated cross-section ignores it.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum UnbalancedPanel {
    /// Drop every unit missing from some period and report how many, as
    /// `allow_unbalanced_panel = FALSE`, `did`'s default.
    #[default]
    Balance,
    /// Keep every row. When the panel is unbalanced, estimate each cell with
    /// the repeated cross-section estimator on the rows of its two periods and
    /// sum each unit's rows in the influence function, as
    /// `allow_unbalanced_panel = TRUE`; a balanced panel is estimated as a
    /// panel.
    RepeatedCrossSection,
    /// Keep every row, and estimate each cell as a panel on the units
    /// observed in both of its periods. No `did` counterpart. This suits a
    /// panel whose units are observed on windows of their own, such as
    /// matched sets, where balancing would drop most of them.
    PerCell,
}

/// What a fit does when the never-treated comparison group has fewer rows
/// per period than the number of covariates plus 5, where `did::att_gt`
/// stops. Read only under [`Comparison::NeverTreated`]; it never changes an
/// estimate.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum SmallNeverTreated {
    /// Refuse the fit with [`Error::SmallNeverTreatedGroup`], as `did`.
    #[default]
    Error,
    /// Fit against the small group.
    Accept,
}

/// What a doubly robust or weighting cell does when the largest fitted
/// propensity score of `did`'s overlap check is 0.999 or more. The score is
/// that of an unweighted logistic regression of the cell's arm on its
/// design ([`OverlapDesign`]); without covariates it is the treated share.
/// Every cell's largest score is reported in [`AttGtCell::overlap`] whatever
/// this is.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum PoorOverlap {
    /// The cell fails with [`SkipReason::PoorOverlap`], as `did` sets it to
    /// NA; [`AttGt::cells`] then decides what the failure does to the fit.
    #[default]
    Error,
    /// Estimate the cell.
    Accept,
}

/// The covariates the overlap check of a cell reads. See [`PoorOverlap`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum OverlapDesign {
    /// Every covariate, as `did` does. The default. A covariate that is
    /// constant in one arm of the cell can separate the arms here although
    /// the cell's fit drops it.
    #[default]
    Full,
    /// The covariates that the cell's fit keeps, those not counted in
    /// [`AttGtCell::columns_dropped`]. No `did` counterpart: `did` sets a cell
    /// to NA where this crate drops a covariate and estimates it.
    Fitted,
}

/// The estimator of each cell, `did`'s `est_method`.
///
/// What each estimator fits on each design, the [`Design`] the
/// [`StaggeredPanel`] records:
///
/// | estimator | panel | repeated cross-sections |
/// |---|---|---|
/// | [`DoublyRobust`](Self::DoublyRobust) | `DRDID::drdid_panel` | the locally efficient `DRDID::drdid_rc` |
/// | [`TraditionalDoublyRobust`](Self::TraditionalDoublyRobust) | refused | `DRDID::drdid_rc1` |
/// | [`InverseProbabilityWeighting`](Self::InverseProbabilityWeighting) | `DRDID::std_ipw_did_panel` | `DRDID::std_ipw_did_rc` |
/// | [`OutcomeRegression`](Self::OutcomeRegression) | `DRDID::reg_did_panel` | `DRDID::reg_did_rc` |
/// | [`Efficient`](Self::Efficient) | GLS over the baselines; no covariates, anticipation or comparators other than the never treated ([`AttGt::efficient`]) | GLS over the traditional doubly robust baseline pairs |
///
/// An unbalanced panel under [`UnbalancedPanel::RepeatedCrossSection`] is
/// fitted with the repeated cross-section column.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum CellEstimator {
    /// `"dr"`, `did`'s default: `DRDID::drdid_panel` on a panel and the
    /// locally efficient `DRDID::drdid_rc` on a repeated cross-section, which
    /// also fits the cells of an unbalanced panel under
    /// [`UnbalancedPanel::RepeatedCrossSection`].
    #[default]
    DoublyRobust,
    /// The traditional doubly robust estimator on a repeated cross-section,
    /// `DRDID::drdid_rc1`. Refused on a panel.
    TraditionalDoublyRobust,
    /// `"ipw"`: `DRDID::std_ipw_did_panel` or `std_ipw_did_rc`.
    InverseProbabilityWeighting,
    /// `"reg"`: `DRDID::reg_did_panel` or `reg_did_rc`.
    OutcomeRegression,
    /// The efficient $\mathrm{ATT}(g,t)$ of Chen, Sant'Anna and Xie under parallel trends
    /// in all periods, with never-treated comparators: every post-treatment
    /// cell combines all of its cohort's pre-treatment baselines by
    /// generalised least squares. On a panel it takes no covariates, no
    /// anticipation and only the never-treated comparison group, and uses
    /// every unit with its weight; on a repeated cross-section each baseline
    /// pair is the traditional doubly robust estimate, and a pre-treatment
    /// cell under a varying base has one baseline. Neither applies `did`'s
    /// pre-processing, and each cell reports its weights in
    /// [`AttGtCell::efficient`].
    Efficient,
}

/// Whether the rows are units followed over periods or independent
/// observations, `did`'s `panel`. A [`StaggeredPanel`] records it:
/// [`StaggeredPanel::builder`] builds a panel and
/// [`StaggeredPanel::cross_sections`] repeated cross-sections.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Design {
    /// Units observed over periods, `panel = TRUE`, `did`'s default. A cell
    /// differences each unit against itself, and the influence function is
    /// indexed by unit.
    #[default]
    Panel,
    /// Each row is its own observation, `panel = FALSE`. The influence
    /// function is indexed by row, so [`AttGtSample::units`] holds row
    /// numbers.
    RepeatedCrossSection,
}

epistat_core::spec! {
    /// $\mathrm{ATT}(g,t)$ of Callaway and Sant'Anna, `did::att_gt`, with `did`'s
    /// defaults except that the cells' intervals are analytic and pointwise
    /// and that a cell that cannot be estimated is refused.
    ///
    /// [`fit`](Self::fit) reads the columns its roles name from a table:
    /// the unit, the period, the period each unit is first treated (null for
    /// never treated), the outcome, and optionally covariates, sampling
    /// weights, clusters and a matched comparison cohort. Without a unit the
    /// rows are repeated cross-sections, `panel = FALSE`.
    /// [`fit_data`](Self::fit_data) takes a [`StaggeredPanel`] instead and
    /// ignores the roles.
    ///
    /// R's `att_gt` bootstraps (`bstrap = TRUE`) and prints uniform bands
    /// (`cband = TRUE`), which need a seed: [`AttGtFit::bands`] gives the
    /// bands over the cells, and [`Aggregation::bootstrap`] with
    /// [`AggteBand::Uniform`] those of an aggregation, as R prints them.
    /// An event study for HonestDiD needs [`BasePeriod::Universal`].
    #[derive(Debug, Clone, PartialEq)]
    pub struct AttGt {
        required {
            /// The comparison group.
            comparison / get_comparison: Comparison, r "control_group";
        }
        optional {
            /// The estimator of each cell.
            estimator / get_estimator: CellEstimator = CellEstimator::DoublyRobust, r "est_method";
            /// The base period.
            base_period / get_base_period: BasePeriod = BasePeriod::Varying, r "base_period";
            /// Periods before first treatment in which effects may already
            /// occur; not negative.
            anticipation / get_anticipation: i64 = 0, r "anticipation";
            /// How a panel whose units are not observed in every period is
            /// treated.
            unbalanced / get_unbalanced: UnbalancedPanel = UnbalancedPanel::Balance,
                r "allow_unbalanced_panel";
            /// What a cell that cannot be estimated does to the fit.
            /// [`CellFailure::Error`], the default, refuses the fit, with the
            /// fit and each failed cell's key and reason inside the
            /// [`FitError`]; [`CellFailure::Skip`] returns it with the cells
            /// listed in its diagnostics, as `did` sets them to NA.
            cells / get_cells: CellFailure = CellFailure::Error, r _;
            /// What a never-treated comparison group smaller than
            /// `did::att_gt` allows does to the fit.
            small_never_treated / get_small_never_treated: SmallNeverTreated =
                SmallNeverTreated::Error, r _;
            /// What a cell with poor overlap does.
            poor_overlap / get_poor_overlap: PoorOverlap = PoorOverlap::Error, r _;
            /// The covariates of that logistic regression.
            overlap_design / get_overlap_design: OverlapDesign = OverlapDesign::Full, r _;
            /// The nuisance models of the two-period estimators.
            nuisance / get_nuisance: NuisanceOptions = NuisanceOptions::new(), r _;
            /// What the propensity fits of the cells accept: a design that
            /// separates the arms and a fit that has not converged. Strict,
            /// the default, makes either a failed cell, with the reason
            /// `fit.separation` or `fit.propensity`.
            nuisance_policy / get_nuisance_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The confidence level of the cells' intervals, `1 - alp`.
            level / get_level: Level = Level::P95, r "alp";
            /// Whether the influence function, `n_units x n_cells` values, is
            /// kept. Without it [`AttGtFit::aggregate`], [`AttGtFit::bands`],
            /// [`AttGtFit::pretest`] and [`AttGtFit::event_study`] refuse with
            /// [`Error::NoInfluence`]; the cells' clustered standard errors
            /// are formed before it is dropped.
            keep_influence / get_keep_influence: bool = true, r _;
            /// How the cluster labels are numbered. The codes order the
            /// clusters in the cluster sums, so the last bits of a clustered
            /// standard error follow it.
            cluster_order / get_cluster_order: CodeOrder = CodeOrder::Natural, r _;
            /// What a null in a column a role reads does:
            /// [`Missing::Error`], the default, refuses it, and
            /// [`Missing::DropRows`] leaves the row out and counts it in the
            /// diagnostics. A null first treated period means never treated.
            missing / get_missing: Missing = Missing::Error, r _;
        }
        maybe {
            /// The column of the unit; unset for repeated cross-sections.
            id / get_id: String as into, r "idname";
            /// The column of the period, integers or dates.
            period / get_period: String as into, r "tname";
            /// The column of the period each unit is first treated, null for
            /// never treated, constant within a unit.
            first_treated / get_first_treated: String as into, r "gname";
            /// The column of the outcome.
            outcome / get_outcome: String as into, r "yname";
            /// The covariates, read at the earlier period of each cell; the
            /// estimator adds the intercept.
            terms / get_terms: Terms as into, r "xformla";
            /// The sampling weights, `Weights::sampling(column)`, positive
            /// and, on a panel, constant within a unit; weights of another
            /// kind are refused.
            weights / get_weights: Weights, r "weightsname";
            /// The column of the clusters, constant within a unit. They
            /// cluster the cells' standard errors and every aggregation,
            /// band and pre-test.
            cluster / get_cluster: String as into, r "clustervars";
            /// The column of the cohort each never-treated unit was matched
            /// to, read under [`Comparison::MatchedNeverTreated`].
            comparison_cohort / get_comparison_cohort: String as into, r _;
            /// A multiplier bootstrap for the cells' intervals, `DRDID`'s
            /// `boot = TRUE`: percentile intervals of Rademacher draws of
            /// each cell's influence function. Unset, the intervals are
            /// normal. Not with clusters, whose intervals are analytic;
            /// [`AttGtFit::bands`] is the clustered bootstrap.
            bootstrap / get_bootstrap: Bootstrap, r "biters";
        }
    }
}

/// What [`AttGt::fit_outcomes`] returns: one fit, or its error, per outcome.
pub type OutcomeFits = Vec<Result<AttGtFit, FitError<AttGtFit, Error>>>;

impl AttGt {
    /// The efficient $\mathrm{ATT}(g,t)$ of Chen, Sant'Anna and Xie:
    /// [`CellEstimator::Efficient`] against the never treated without
    /// anticipation, which is what it takes on a panel. The panel must have
    /// no covariates; repeated cross-sections may.
    #[must_use]
    pub fn efficient() -> Self {
        Self::new(Comparison::NeverTreated).estimator(CellEstimator::Efficient)
    }
}

/// Why the two-period fit of a cell failed.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FitFailure {
    /// The cell had no rows.
    Empty,
    /// The cell had no treated unit.
    NoTreated,
    /// The cell had no comparator.
    NoComparison,
    /// The weights of the cell could not be normalised.
    InvalidWeight,
    /// An outcome of the cell was not finite.
    InvalidOutcome,
    /// A covariate of the cell was not finite.
    InvalidCovariate,
    /// A nuisance model's system was singular.
    Singular,
    /// The iterations of the propensity score did not reach the maximum of
    /// its likelihood, typically because the covariates separate the cell's
    /// arms. See [`two_period`](crate::two_period#propensity-scores-that-do-not-converge).
    Propensity,
    /// The covariates separate the cell's arms and the nuisance policy
    /// refuses a separated propensity fit.
    Separation,
    /// Another failure of the two-period estimator.
    Other,
}

/// Why a cell was not estimated.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SkipReason {
    /// No treated unit observed at both of the cell's periods.
    NoTreated,
    /// No comparator observed at both of the cell's periods.
    NoComparison,
    /// On a repeated cross-section, no treated row at the base period.
    NoTreatedBase,
    /// On a repeated cross-section, no treated row at the later period.
    NoTreatedLater,
    /// On a repeated cross-section, no comparison row at the base period.
    NoComparisonBase,
    /// On a repeated cross-section, no comparison row at the later period.
    NoComparisonLater,
    /// The largest propensity score of `did`'s overlap check was 0.999 or
    /// more.
    PoorOverlap,
    /// The logistic fit of `did`'s overlap check failed.
    OverlapFitFailed,
    /// The two-period estimator failed.
    FitFailed(FitFailure),
    /// The fit gave an estimate, a standard error or an influence value that
    /// is not finite.
    NotFinite,
    /// The efficient estimator found no baseline pair with both arms.
    NoBaselines,
}

impl SkipReason {
    /// The workspace concept of the reason, the code of the cell in the
    /// diagnostics.
    #[must_use]
    pub const fn concept(self) -> Concept {
        match self {
            Self::NoTreated
            | Self::NoComparison
            | Self::NoTreatedBase
            | Self::NoTreatedLater
            | Self::NoComparisonBase
            | Self::NoComparisonLater
            | Self::NoBaselines
            | Self::FitFailed(
                FitFailure::Empty | FitFailure::NoTreated | FitFailure::NoComparison,
            ) => Concept::Empty,
            Self::PoorOverlap | Self::FitFailed(FitFailure::InvalidWeight) => Concept::Domain,
            Self::NotFinite
            | Self::FitFailed(FitFailure::InvalidOutcome | FitFailure::InvalidCovariate) => {
                Concept::NotFinite
            }
            Self::FitFailed(FitFailure::Singular) => Concept::Singular,
            Self::FitFailed(FitFailure::Propensity) => Concept::NotConverged,
            Self::FitFailed(FitFailure::Separation) => Concept::Separation,
            Self::OverlapFitFailed | Self::FitFailed(FitFailure::Other) => Concept::Numerical,
        }
    }

    /// A stable code naming the reason, such as `"no_treated"` or
    /// `"fit.singular"`.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::NoTreated => "no_treated",
            Self::NoComparison => "no_comparison",
            Self::NoTreatedBase => "no_treated_base",
            Self::NoTreatedLater => "no_treated_later",
            Self::NoComparisonBase => "no_comparison_base",
            Self::NoComparisonLater => "no_comparison_later",
            Self::PoorOverlap => "poor_overlap",
            Self::OverlapFitFailed => "overlap_fit_failed",
            Self::FitFailed(failure) => match failure {
                FitFailure::Empty => "fit.empty",
                FitFailure::NoTreated => "fit.no_treated",
                FitFailure::NoComparison => "fit.no_comparison",
                FitFailure::InvalidWeight => "fit.invalid_weight",
                FitFailure::InvalidOutcome => "fit.invalid_outcome",
                FitFailure::InvalidCovariate => "fit.invalid_covariate",
                FitFailure::Singular => "fit.singular",
                FitFailure::Propensity => "fit.propensity",
                FitFailure::Separation => "fit.separation",
                FitFailure::Other => "fit.other",
            },
            Self::NotFinite => "not_finite",
            Self::NoBaselines => "no_baselines",
        }
    }
}

impl fmt::Display for SkipReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

/// The overlap diagnostic of a cell: the largest propensity score of `did`'s
/// overlap check. See [`PoorOverlap`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Overlap {
    /// The largest fitted score over the cell's treated and comparison units
    /// or rows; without covariates the treated share. `None` when the
    /// logistic fit failed.
    pub max_propensity: Option<f64>,
}

/// One baseline of an efficient cell.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EfficientBaseline {
    /// The pre-treatment baseline period.
    pub base: i64,
    /// The cell's estimate against this baseline.
    pub estimate: f64,
    /// The weight of this baseline in the cell's estimate.
    pub weight: f64,
    /// Treated units or rows of this baseline's comparison.
    pub n_treated: usize,
    /// Comparison units or rows of this baseline's comparison.
    pub n_control: usize,
}

/// How an efficient cell combined its baselines.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct EfficientWeights {
    baselines: Vec<EfficientBaseline>,
    covariance: Covariance,
    precision_solution: Vec<f64>,
    ridge: Option<f64>,
}

impl EfficientWeights {
    /// Each baseline with its estimate and weight, in increasing period.
    #[must_use]
    pub fn baselines(&self) -> &[EfficientBaseline] {
        &self.baselines
    }

    /// The covariance $\Omega$ of the baselines' influence functions,
    /// $\Omega_{bc} = \sum_i \psi_{ib} \psi_{ic} / n$.
    #[must_use]
    pub const fn covariance(&self) -> &Covariance {
        &self.covariance
    }

    /// The solution $v$ of $\Omega v = \mathbf{1}$ before it is normalised to
    /// sum to 1.
    #[must_use]
    pub fn precision_solution(&self) -> &[f64] {
        &self.precision_solution
    }

    /// The ridge added to $\Omega$ to solve it, `None` when none was needed.
    #[must_use]
    pub const fn ridge(&self) -> Option<f64> {
        self.ridge
    }
}

/// One cell $(g, t)$ that [`AttGt`] attempted.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct AttGtCell {
    /// The cohort, the period its units are first treated, `did`'s `group`.
    pub group: i64,
    /// The later period of the cell, `did`'s `t`.
    pub time: i64,
    /// The base period the cell is measured against; for an efficient cell
    /// the last of its baselines.
    pub base: i64,
    /// `time - group`.
    pub event_time: i64,
    /// The estimate with its standard error, interval at
    /// [`AttGt::level`] and normal p-value; `None` for a skipped cell.
    pub estimate: Option<Estimate>,
    /// Treated units (panel) or rows (repeated cross-section) the cell used,
    /// 0 for a skipped cell whatever its sample held.
    pub n_treated: usize,
    /// Comparison units or rows the cell used, 0 for a skipped cell.
    pub n_control: usize,
    /// The sum of the weights of the units or rows the cell used.
    pub total_weight: f64,
    /// Why the cell was not estimated, `None` for an estimated cell.
    pub skipped: Option<SkipReason>,
    /// Covariate columns the cell's own sample could not identify and its fit
    /// left out: constant within an arm, or a combination of the columns
    /// before them.
    pub columns_dropped: usize,
    /// The overlap diagnostic, `None` for a cell skipped before the check and
    /// for the efficient estimator.
    pub overlap: Option<Overlap>,
    /// The baseline weights of an efficient cell.
    pub efficient: Option<EfficientWeights>,
}

/// The sample the cells were estimated on, after the pre-processing of
/// `did::att_gt`, and what that pre-processing changed.
///
/// A cohort first treated after the last period plus the anticipation
/// periods is recoded as never treated. Without never-treated units, the
/// periods from $c$ minus the anticipation on are dropped, $c$ the last cohort, which
/// then serves as comparison group: as not-yet-treated units under
/// [`Comparison::NotYetTreated`], recoded as never treated under
/// [`Comparison::NeverTreated`]. Units treated in the first period, or
/// within the anticipation periods of it, are dropped. On a panel the panel is
/// then balanced or not as [`AttGt::unbalanced`] says. Base periods
/// are taken from the sorted list of the remaining periods, so periods need
/// not be consecutive. The efficient estimator applies none of this.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AttGtSample {
    /// What each position of the influence function stands for, its
    /// [`Influence::units`]: a unit code on a panel, ascending, and a row
    /// number on a repeated cross-section.
    pub units: Vec<u32>,
    /// The cohort of each position after recoding, `None` for never treated.
    pub groups: Vec<Option<i64>>,
    /// The weight of each position: a row's own on a repeated cross-section;
    /// on a panel the unit's, or the mean over its rows when the unbalanced
    /// panel was estimated as repeated cross-sections, as `did::aggte` reads
    /// it.
    pub weights: Vec<f64>,
    /// The periods of the sample, ascending.
    pub periods: Vec<i64>,
    /// The cohorts whose cells were estimated, ascending.
    pub cohorts: Vec<i64>,
    /// Units (panel) or rows (repeated cross-section) whose cohort was after
    /// the last period and was recoded as never treated.
    pub recoded_never_treated: usize,
    /// The last cohort, when the sample had no never-treated units and it
    /// became the comparison group.
    pub last_cohort_as_comparison: Option<i64>,
    /// Rows dropped because their period was at or after that cohort's start
    /// minus the anticipation periods.
    pub dropped_late_rows: usize,
    /// Units (panel) or rows (repeated cross-section) treated in the first
    /// period or before it, given the anticipation periods, and dropped.
    pub dropped_treated_at_start: usize,
    /// Units dropped to balance the panel under [`UnbalancedPanel::Balance`].
    pub dropped_unbalanced: usize,
    /// Whether an unbalanced panel was estimated as repeated cross-sections,
    /// under [`UnbalancedPanel::RepeatedCrossSection`].
    pub unbalanced_as_repeated_cross_section: bool,
}

/// $\mathrm{ATT}(g,t)$: the cells, their influence function and the sample.
///
/// The fields are private so that the cells, the influence function and the
/// sample stay consistent for the methods that read them together.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct AttGtFit {
    cells: Vec<AttGtCell>,
    influence: Option<Influence>,
    sample: AttGtSample,
    clusters: Option<Vec<u32>>,
    unit_labels: Option<Labels>,
    design: Design,
    anticipation: i64,
    base_period: BasePeriod,
    pub(crate) level: Level,
    pub(crate) diagnostics: Diagnostics,
}

impl AttGtFit {
    /// Every cell attempted, in the order of `did::att_gt`: by cohort, then
    /// by period.
    #[must_use]
    pub fn cells(&self) -> &[AttGtCell] {
        &self.cells
    }

    /// The influence function of the estimated cells: column `j` is the
    /// $j$-th cell whose [`AttGtCell::estimate`] is `Some`, and its units are
    /// [`AttGtSample::units`]. Its rule is `did`'s,
    /// [`ClusterRule::NoSmallSample`]. `None` when
    /// [`AttGt::keep_influence`] was off.
    #[must_use]
    pub const fn influence(&self) -> Option<&Influence> {
        self.influence.as_ref()
    }

    /// The sample after the pre-processing.
    #[must_use]
    pub const fn sample(&self) -> &AttGtSample {
        &self.sample
    }

    /// The label of each unit code of [`AttGtSample::units`], from the unit
    /// column of the table a panel was fitted from: the label of code `k` is
    /// `labels.get(k)`. `None` for a fit of a view, of repeated
    /// cross-sections, whose positions are rows, or of resampled rows,
    /// whose copies of a unit have codes of their own.
    #[must_use]
    pub const fn unit_labels(&self) -> Option<&Labels> {
        self.unit_labels.as_ref()
    }

    /// The fit with the labels of its unit codes.
    fn with_unit_labels(mut self, labels: Option<Labels>) -> Self {
        if self.sample.units.is_empty() || self.influence_units_are_rows() {
            return self;
        }
        self.unit_labels = labels;
        self
    }

    /// Whether the positions of the influence function are rows.
    fn influence_units_are_rows(&self) -> bool {
        self.design == Design::RepeatedCrossSection
    }

    /// The cluster code of each position of the influence function, from the
    /// panel's clusters; `None` without clusters.
    #[must_use]
    pub fn clusters(&self) -> Option<&[u32]> {
        self.clusters.as_deref()
    }

    /// The estimated cells with their estimates, in the order of the
    /// influence function's columns.
    fn estimated(&self) -> impl Iterator<Item = (&AttGtCell, &Estimate)> {
        self.cells
            .iter()
            .filter_map(|cell| cell.estimate.as_ref().map(|estimate| (cell, estimate)))
    }

    /// The influence function, or [`Error::NoInfluence`].
    fn kept_influence(&self) -> Result<&Influence, Error> {
        self.influence.as_ref().ok_or(Error::NoInfluence)
    }

    /// The aggregation of the cells that `options` describe, `did::aggte`;
    /// see [`aggte`]. The panel's clusters cluster its standard errors, and
    /// the level is the fit's unless `options` set one.
    ///
    /// # Errors
    ///
    /// [`Error::NoInfluence`] without the influence function,
    /// [`Error::NoPostTreatmentCells`] when no post-treatment cell survives
    /// the restrictions of a summary that needs one, [`Error::Input`] for an
    /// invalid restriction or bootstrap, and [`Error::Unsupported`] for a
    /// uniform band without a bootstrap.
    pub fn aggregate(&self, options: &Aggregation) -> Result<Aggte, Error> {
        aggte::aggregate(self, options)
    }

    /// Simultaneous bands over the estimated cells from a multiplier
    /// bootstrap, as `did::mboot`, clustered by the panel's clusters.
    ///
    /// # Errors
    ///
    /// [`Error::NoInfluence`] without the influence function, and
    /// [`Error::Inference`] when no replicate gives a finite maximum.
    pub fn bands(&self, level: Level, bootstrap: Bootstrap) -> Result<AttGtBands, Error> {
        bands::bands(self, level, bootstrap)
    }

    /// The Wald pre-test of `did::att_gt`: that every pre-treatment cell with
    /// a standard error above `10 sqrt(eps)` is zero, with their covariance
    /// clustered by the panel's clusters.
    ///
    /// # Errors
    ///
    /// [`Error::NoInfluence`] without the influence function,
    /// [`Error::NoPreTreatmentCells`] when no pre-treatment cell has a
    /// standard error, [`Error::Singular`] when their covariance is singular
    /// and [`Error::NotFinite`] when the statistic is not finite.
    pub fn pretest(&self) -> Result<PretrendWald, Error> {
        pretest::pretest(self)
    }

    /// The event study of the dynamic aggregation restricted and weighted
    /// as `options` say, for HonestDiD; see [`Aggte::event_study`]. The
    /// event study carries the coefficients and their analytic covariance,
    /// so the level of `options` is not read. The fit must have used
    /// [`BasePeriod::Universal`].
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a fit under a varying base period, with the
    /// option to set, for an aggregation other than
    /// [`Aggregation::dynamic`] and for a bootstrap, and otherwise as
    /// [`AttGtFit::aggregate`] and [`Aggte::event_study`].
    pub fn event_study(&self, options: &Aggregation) -> Result<EventStudy, Error> {
        if self.base_period != BasePeriod::Universal {
            return Err(aggte::VARYING_BASE);
        }
        if *options.get_kind() != AggteType::Dynamic {
            return Err(Error::Unsupported {
                what: "an event study of an aggregation other than the dynamic one",
            });
        }
        if options.get_bootstrap().is_some() {
            return Err(Error::Unsupported {
                what: "a bootstrap in an event study, which carries the analytic covariance",
            });
        }
        self.aggregate(options)?.event_study()
    }
}

impl AttGt {
    /// The fit to the columns of `table` that the roles name.
    ///
    /// The unit, the cluster and the matched cohort are coded as
    /// [`Role::code`](epistat_core::Role::code) codes them, the unit in natural order and the cluster
    /// in [`cluster_order`](Self::cluster_order), and the rows are sorted by
    /// unit and period. The checks are those of [`StaggeredPanel`], and the
    /// estimate is that of [`fit_data`](Self::fit_data).
    ///
    /// ```
    /// use epistat_core::{CellFailure, Table};
    /// use epistat_did::att_gt::{Aggregation, AttGt, Comparison};
    ///
    /// // Twenty units over four periods: ten first treated in period 3, whose
    /// // outcome rises by 2 from then on, and ten never treated.
    /// let mut unit = Vec::new();
    /// let mut period = Vec::new();
    /// let mut cohort = Vec::new();
    /// let mut y = Vec::new();
    /// for u in 0..20_i64 {
    ///     for t in 1..=4_i64 {
    ///         unit.push(u);
    ///         period.push(t);
    ///         cohort.push((u < 10).then_some(3_i64));
    ///         let effect = if u < 10 && t >= 3 { 2.0 } else { 0.0 };
    ///         y.push((u % 4) as f64 + 0.5 * t as f64 + effect);
    ///     }
    /// }
    /// let table = Table::builder()
    ///     .col("id", unit)
    ///     .col("year", period)
    ///     .col("first_treat", cohort.as_slice())
    ///     .col("y", y)
    ///     .build()?;
    /// let fit = AttGt::new(Comparison::NeverTreated)
    ///     .id("id")
    ///     .period("year")
    ///     .first_treated("first_treat")
    ///     .outcome("y")
    ///     .cells(CellFailure::Skip)
    ///     .fit(&table)?;
    /// let after = fit.cells().iter().find(|cell| cell.time == 4).unwrap();
    /// assert!((after.estimate.unwrap().estimate - 2.0).abs() < 1e-12);
    ///
    /// let dynamic = fit.aggregate(&Aggregation::dynamic())?;
    /// assert!((dynamic.overall().unwrap().estimate - 2.0).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a role that is not set
    /// ([`InputError::RoleNotSet`]), a column that is missing, of the wrong
    /// kind or null where it may not be, and the checks of
    /// [`StaggeredPanel`]; [`Error::Design`] for covariates that cannot be
    /// written as a design matrix; otherwise as
    /// [`fit_data`](Self::fit_data).
    pub fn fit(&self, table: &Table<'_>) -> Result<AttGtFit, FitError<AttGtFit, Error>> {
        let bound = BoundPanel::read(&self.panel_roles(), table, NO_EXTRA)?;
        let fit = bound.dropped.record(self.fit_data(&bound.view()?));
        let labels = bound.unit_labels;
        match fit {
            Ok(fit) => Ok(fit.with_unit_labels(labels)),
            Err(error) => Err(error.map_fit(|fit| fit.with_unit_labels(labels))),
        }
    }

    /// The fit of each of the columns `outcomes` of `table` on the panel the
    /// other roles name, in order, each as [`fit`](Self::fit) gives it with
    /// that [`outcome`](Self::outcome), bit for bit. The outcome role is not
    /// read.
    ///
    /// The units of a cell, its overlap check and its propensity score do not
    /// depend on the outcome, so on a panel they are computed once for all
    /// outcomes. Under [`Missing::DropRows`] a row is left out of every fit
    /// when any of the outcomes is null.
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_did::att_gt::{AttGt, Comparison, SmallNeverTreated};
    ///
    /// let table = Table::builder()
    ///     .col("id", vec![0_u32, 0, 1, 1, 2, 2, 3, 3])
    ///     .col("year", vec![1_i64, 2, 1, 2, 1, 2, 1, 2])
    ///     .col("first", vec![Some(2_i64), Some(2), Some(2), Some(2), None, None, None, None])
    ///     .col("wage", vec![1.0, 4.0, 2.0, 5.5, 1.0, 1.5, 2.0, 2.0])
    ///     .col("tax", vec![0.5, 1.0, 0.5, 1.5, 0.5, 0.5, 1.0, 1.5])
    ///     .build()?;
    /// let fits = AttGt::new(Comparison::NeverTreated)
    ///     .small_never_treated(SmallNeverTreated::Accept)
    ///     .id("id")
    ///     .period("year")
    ///     .first_treated("first")
    ///     .fit_outcomes(&table, &["wage", "tax"])?;
    /// let effects: Vec<f64> = fits
    ///     .iter()
    ///     .map(|fit| fit.as_ref().unwrap().cells()[0].estimate.unwrap().estimate)
    ///     .collect();
    /// assert!((effects[0] - 3.0).abs() < 1e-12);
    /// assert!((effects[1] - 0.5).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`fit`](Self::fit) for the columns and the options. The errors of
    /// one outcome's fit are in its place in the list.
    pub fn fit_outcomes(&self, table: &Table<'_>, outcomes: &[&str]) -> Result<OutcomeFits, Error> {
        let Some(first) = outcomes.first() else {
            return Ok(Vec::new());
        };
        // Each fit reads its own outcome, so the panel's may be any of them.
        let first = (*first).to_owned();
        let roles = PanelRoles {
            outcome: Some(&first),
            ..self.panel_roles()
        };
        let bound = BoundPanel::read(&roles, table, ("outcome", outcomes))?;
        let columns: Vec<&[f64]> = bound.extra.iter().map(Vec::as_slice).collect();
        let fits = self.fit_data_outcomes(&bound.view()?, &columns)?;
        let labels = &bound.unit_labels;
        Ok(fits
            .into_iter()
            .map(|fit| match bound.dropped.record(fit) {
                Ok(fit) => Ok(fit.with_unit_labels(labels.clone())),
                Err(error) => Err(error.map_fit(|fit| fit.with_unit_labels(labels.clone()))),
            })
            .collect())
    }

    /// The columns the roles name.
    fn panel_roles(&self) -> PanelRoles<'_> {
        PanelRoles {
            method: "AttGt",
            id: self.id.as_ref(),
            period: self.period.as_ref(),
            first_treated: self.first_treated.as_ref(),
            outcome: self.outcome.as_ref(),
            covariates: self.terms.as_ref(),
            weights: self.weights.as_ref(),
            cluster: self.cluster.as_ref(),
            cluster_order: self.cluster_order,
            comparison_cohort: self.comparison_cohort.as_ref(),
            weight_kind: WeightKind::Sampling,
            missing: self.missing,
        }
    }

    /// $\mathrm{ATT}(g,t)$ of the panel, `did::att_gt`; the roles are not read.
    ///
    /// The panel's weights are sampling weights, `weightsname`, and must be
    /// positive; on a panel they must be the same on every row of a unit. Its
    /// covariates are `xformla` without the intercept, which the estimator adds,
    /// read at the earlier period of each cell. Its clusters, `clustervars`,
    /// cluster the cells' standard errors and every aggregation, band and
    /// pre-test. A matched design names each never-treated unit's cohort in the
    /// panel's comparison cohort, read under
    /// [`Comparison::MatchedNeverTreated`]. On a repeated cross-section each
    /// row is its own observation and its unit code is not read.
    ///
    /// Each cell that cannot be estimated is kept with its reason in
    /// [`AttGtCell::skipped`] and listed in the diagnostics as a skipped
    /// key, `cohort(g):period(t)`. The efficient estimator on repeated
    /// cross-sections leaves out a baseline pair that lacks one of its four
    /// arm and period cells and lists it as `cohort(g):period(t):base(b)`.
    /// Under [`CellFailure::Error`], the default, a fit with either is
    /// refused, with the fit inside the error.
    ///
    /// ```
    /// use epistat_core::CellFailure;
    /// use epistat_did::engine::StaggeredPanel;
    /// use epistat_did::att_gt::{AttGt, Comparison, SmallNeverTreated};
    ///
    /// let unit = [0_u32, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3];
    /// let period = [1_i64, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3];
    /// let cohort = [Some(3_i64), Some(3), Some(3), Some(3), Some(3), Some(3),
    ///               None, None, None, None, None, None];
    /// let y = [1.0, 1.5, 4.0, 2.0, 2.5, 5.0, 1.0, 1.5, 2.0, 2.0, 2.5, 3.0];
    /// let panel = StaggeredPanel::builder(&unit, &period, &cohort, &y).build()?;
    /// let fit = AttGt::new(Comparison::NeverTreated)
    ///     .small_never_treated(SmallNeverTreated::Accept)
    ///     .cells(CellFailure::Skip)
    ///     .fit_data(&panel)?;
    /// let last = fit.cells().iter().find(|cell| cell.time == 3).unwrap();
    /// assert!((last.estimate.unwrap().estimate - 2.0).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`], with the fit, when a cell failed and
    /// [`cells`](Self::cells) does not skip it. [`FitError::Failed`] with:
    ///
    /// - [`Error::Input`] for an invalid option, a weight that is not positive,
    ///   a weight that changes within a unit on a panel, or a repeated
    ///   cross-section with more rows than `u32` can number.
    /// - [`Error::Unsupported`] for the traditional doubly robust estimator on a
    ///   panel; the efficient estimator on a panel with covariates, another
    ///   comparison group or anticipation; and a cell bootstrap with clusters.
    /// - [`Error::NoNeverTreated`] for a comparison group that needs
    ///   never-treated units the sample does not have, and
    ///   [`Error::SmallNeverTreatedGroup`] when `did` would refuse its size.
    /// - [`Error::NoEstimableCells`] when no cell is estimated.
    /// - The efficient estimator's [`Error::NoPrePeriods`],
    ///   [`Error::NoPostPeriods`] and [`Error::Singular`].
    pub fn fit_data(
        &self,
        panel: &StaggeredPanel<'_>,
    ) -> Result<AttGtFit, FitError<AttGtFit, Error>> {
        let mut fits = self.fit_each(panel, &[panel.outcome()])?;
        match fits.pop() {
            Some(fit) => fit,
            None => Err(Error::NoEstimableCells { failed: Vec::new() }.into()),
        }
    }

    /// The fit of each of `outcomes` on the rows of `panel`, in order, each as
    /// [`fit_data`](Self::fit_data) gives it for a panel with that outcome,
    /// bit for bit. The panel's own outcome is not read.
    ///
    /// The units of a cell, its overlap check and its propensity score do not
    /// depend on the outcome, so on a panel they are computed once for all
    /// outcomes.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for an outcome of the wrong length or with a value that
    /// is not finite, and the errors of [`fit_data`](Self::fit_data) that
    /// concern the options and the panel. Those of one outcome's fit are in
    /// its place in the list.
    pub fn fit_data_outcomes(
        &self,
        panel: &StaggeredPanel<'_>,
        outcomes: &[&[f64]],
    ) -> Result<OutcomeFits, Error> {
        for outcome in outcomes {
            check::same_length("outcome", panel.len(), outcome.len())?;
            check::finite("outcome", outcome)?;
        }
        self.fit_each(panel, outcomes)
    }

    /// [`fit_data_outcomes`](Self::fit_data_outcomes) of finite outcomes.
    fn fit_each(
        &self,
        panel: &StaggeredPanel<'_>,
        outcomes: &[&[f64]],
    ) -> Result<OutcomeFits, Error> {
        let design = panel.design();
        validate(panel, self, design)?;
        let rows = Rows::new(panel);
        let config = Config::new(self)?;
        let each =
            |fit: &dyn Fn(&Rows<'_>) -> Result<Output, Error>| -> Vec<Result<Output, Error>> {
                outcomes
                    .iter()
                    .map(|outcome| fit(&rows.with_outcome(outcome)))
                    .collect()
            };
        let outputs = match (self.estimator, design) {
            (CellEstimator::Efficient, Design::Panel) => {
                let unsupported = if rows.n_covariates() > 0 {
                    Some("the efficient estimator on a panel with covariates")
                } else if self.comparison != Comparison::NeverTreated {
                    Some(
                        "the efficient estimator on a panel with comparators other than the never treated",
                    )
                } else if self.anticipation != 0 {
                    Some("the efficient estimator on a panel with anticipation")
                } else {
                    None
                };
                if let Some(what) = unsupported {
                    return Err(Error::Unsupported { what });
                }
                each(&|rows| efficient::estimate_panel(rows, config.drdid.confidence_level))
            }
            (CellEstimator::Efficient, Design::RepeatedCrossSection) => {
                each(&|rows| efficient::estimate_repeated(rows, config))
            }
            (CellEstimator::TraditionalDoublyRobust, Design::Panel) => {
                return Err(Error::Unsupported {
                    what: "the traditional doubly robust estimator on a panel",
                });
            }
            (estimator, Design::Panel) => {
                let estimator = match estimator {
                    CellEstimator::InverseProbabilityWeighting => {
                        panel_pairs::Estimator::InverseProbabilityWeighting
                    }
                    CellEstimator::OutcomeRegression => panel_pairs::Estimator::OutcomeRegression,
                    _ => panel_pairs::Estimator::DoublyRobust,
                };
                panel_pairs::estimate(&rows, outcomes, config, estimator)?
            }
            (estimator, Design::RepeatedCrossSection) => {
                let estimator = match estimator {
                    CellEstimator::TraditionalDoublyRobust => {
                        pair_estimators::Estimator::TraditionalDoublyRobust
                    }
                    CellEstimator::InverseProbabilityWeighting => {
                        pair_estimators::Estimator::InverseProbabilityWeighting
                    }
                    CellEstimator::OutcomeRegression => {
                        pair_estimators::Estimator::OutcomeRegression
                    }
                    _ => pair_estimators::Estimator::DoublyRobust,
                };
                each(&|rows| pair_estimators::estimate(rows, config, estimator))
            }
        };
        Ok(outputs
            .into_iter()
            .map(|output| {
                let fit = assemble(panel, self, design, output?)?;
                FitError::check(fit, ORIGIN)
            })
            .collect())
    }
}

impl Estimator for AttGt {
    type Fit = AttGtFit;
    type Error = Error;

    fn fit(&self, data: &Table<'_>) -> Result<AttGtFit, FitError<AttGtFit, Error>> {
        Self::fit(self, data)
    }

    /// The fit with row `i` of `data` counted `counts[i]` times. On a panel
    /// the counts must be the same on every row of a unit, as a resample of
    /// units or of clusters of units gives them, and each copy of a unit is
    /// a unit of its own in the same cluster; the fit then has no unit
    /// labels. On repeated cross-sections each copy of a row is a row.
    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> Result<AttGtFit, FitError<AttGtFit, Error>> {
        let bound = BoundPanel::read_resampled(&self.panel_roles(), data, NO_EXTRA, counts)?;
        bound.dropped.record(self.fit_data(&bound.view()?))
    }
}

/// The checks of [`AttGt::fit_data`] that the panel's builder does not
/// make.
fn validate(panel: &StaggeredPanel<'_>, spec: &AttGt, design: Design) -> Result<(), Error> {
    if spec.anticipation < 0 {
        return Err(InputError::Domain {
            what: "anticipation",
            value: spec.anticipation as f64,
            domain: "[0, inf)",
            row: None,
        }
        .into());
    }
    spec.nuisance.validate()?;
    if let Some(bootstrap) = spec.bootstrap {
        if bootstrap.replicates == 0 {
            return Err(domain("bootstrap replicates", 0.0, "[1, inf)"));
        }
        if panel.clusters().is_some() {
            return Err(Error::Unsupported {
                what: "a cell bootstrap with clusters; AttGtFit::bands is the clustered bootstrap",
            });
        }
    }
    if let Some(weights) = panel.weights()
        && let Some(&value) = weights.iter().find(|&&w| w <= 0.0)
    {
        return Err(domain("weights", value, "(0, inf)"));
    }
    match design {
        Design::Panel => {
            if let Some(weights) = panel.weights() {
                for (unit, rows) in panel.panel_key()?.units() {
                    let first = weights[rows.start].to_bits();
                    if weights[rows].iter().any(|w| w.to_bits() != first) {
                        return Err(InputError::NotConstant {
                            what: "weights",
                            unit,
                        }
                        .into());
                    }
                }
            }
        }
        Design::RepeatedCrossSection => {
            check::fits_u32("rows of a repeated cross-section", panel.len())?;
        }
    }
    Ok(())
}

fn domain(what: &'static str, value: f64, domain: &'static str) -> Error {
    InputError::Domain {
        what,
        value,
        domain,
        row: None,
    }
    .into()
}

/// The cluster code of each position of the influence function.
fn position_clusters(
    panel: &StaggeredPanel<'_>,
    design: Design,
    units: &[u32],
) -> Option<Vec<u32>> {
    let clusters = panel.clusters()?;
    let (Design::Panel, Some(key)) = (design, panel.key()) else {
        return Some(units.iter().map(|&row| clusters[row as usize]).collect());
    };
    // `units` is an ascending subset of the panel's units, whose rows are
    // adjacent and in ascending unit order.
    let mut by_unit = Vec::with_capacity(units.len());
    let mut wanted = units.iter().peekable();
    for (unit, rows) in key.units() {
        if wanted.peek() == Some(&&unit) {
            by_unit.push(clusters[rows.start]);
            wanted.next();
        }
    }
    Some(by_unit)
}

/// The result from a route's output: each cell's estimate, clustered when the
/// panel has clusters, and the influence function.
fn assemble(
    panel: &StaggeredPanel<'_>,
    spec: &AttGt,
    design: Design,
    output: Output,
) -> Result<AttGtFit, Error> {
    let Output {
        attempts,
        influence,
        sample,
        dropped_baselines,
    } = output;
    let n = sample.units.len();
    let clusters = position_clusters(panel, design, &sample.units);
    let numbered = clusters.as_deref().map(Clusters::from_codes);
    let confidence = spec.level.confidence_value();
    let mut column = 0;
    let cells: Vec<AttGtCell> = attempts
        .into_iter()
        .map(|attempt| {
            let (estimate, counts, columns_dropped) = match attempt.result {
                Ok(fit) => {
                    let (se, ci) = match &numbered {
                        Some(numbered) => {
                            let psi = &influence[column * n..(column + 1) * n];
                            let se = standard_error(psi, numbered);
                            (se, normal_interval(fit.att, se, confidence))
                        }
                        None => (fit.se, (fit.ci_low, fit.ci_high)),
                    };
                    column += 1;
                    (
                        Some(cell_estimate(fit.att, se, ci, spec.level)),
                        (fit.treated_n, fit.control_n, fit.total_weight),
                        fit.columns_dropped,
                    )
                }
                Err(_) => (None, (0, 0, 0.0), 0),
            };
            AttGtCell {
                group: attempt.group,
                time: attempt.time,
                base: attempt.base,
                event_time: attempt.time - attempt.group,
                estimate,
                n_treated: counts.0,
                n_control: counts.1,
                total_weight: counts.2,
                skipped: attempt.result.err(),
                columns_dropped,
                overlap: attempt.overlap,
                efficient: attempt.efficient,
            }
        })
        .collect();
    let accepted = Acceptances::none()
        .with_policy(spec.nuisance_policy)
        .with_cells(spec.cells);
    let skipped_cells = cells.iter().filter_map(|cell: &AttGtCell| {
        cell.skipped
            .map(|reason| skipped_cell(cell.group, cell.time, reason))
    });
    let skipped_baselines = dropped_baselines.iter().map(DroppedBaseline::skipped);
    let diagnostics = skipped_cells
        .chain(skipped_baselines)
        .fold(Diagnostics::new(accepted), Diagnostics::with_skipped);
    let influence = if spec.keep_influence {
        Some(Influence::from_values(
            influence,
            Keys::Units(sample.units.clone()),
            column,
            InfluenceScale::PerUnit,
            ClusterRule::NoSmallSample,
        )?)
    } else {
        None
    };
    Ok(AttGtFit {
        cells,
        influence,
        sample,
        clusters,
        unit_labels: None,
        design,
        anticipation: spec.anticipation,
        base_period: spec.base_period,
        level: spec.level,
        diagnostics,
    })
}

pub(super) use crate::inference::estimate_from as cell_estimate;

/// The settings every route reads, from [`AttGt`].
#[derive(Debug, Clone, Copy)]
pub(super) struct Config {
    pub comparison_group: Comparison,
    pub base_period: BasePeriod,
    pub anticipation: i64,
    pub unbalanced: UnbalancedPanel,
    pub refuse_small_never_treated: bool,
    pub refuse_poor_overlap: bool,
    pub overlap_design: OverlapDesign,
    pub drdid: DrDidConfig,
}

impl Config {
    fn new(spec: &AttGt) -> Result<Self, Error> {
        Ok(Self {
            comparison_group: spec.comparison,
            base_period: spec.base_period,
            anticipation: spec.anticipation,
            unbalanced: spec.unbalanced,
            refuse_small_never_treated: spec.small_never_treated == SmallNeverTreated::Error,
            refuse_poor_overlap: spec.poor_overlap == PoorOverlap::Error,
            overlap_design: spec.overlap_design,
            drdid: spec
                .nuisance
                .config(spec.level, spec.bootstrap, spec.nuisance_policy)?,
        })
    }
}

/// The numbers of a fitted cell, before clustering.
#[derive(Debug, Clone, Copy)]
pub(super) struct CellFit {
    pub att: f64,
    pub se: f64,
    pub ci_low: f64,
    pub ci_high: f64,
    pub treated_n: usize,
    pub control_n: usize,
    pub total_weight: f64,
    pub columns_dropped: usize,
}

/// One cell a route attempted.
pub(super) struct Attempt {
    pub group: i64,
    pub time: i64,
    pub base: i64,
    pub result: Result<CellFit, SkipReason>,
    /// The overlap check, `None` for a cell skipped before it or an
    /// estimator without it.
    pub overlap: Option<Overlap>,
    pub efficient: Option<EfficientWeights>,
}

/// What a route returns: the cells in order, the influence function of the
/// fitted ones column after column, and the sample.
pub(super) struct Output {
    pub attempts: Vec<Attempt>,
    pub influence: Vec<f64>,
    pub sample: AttGtSample,
    /// The baseline pairs the efficient estimator left out.
    pub dropped_baselines: Vec<DroppedBaseline>,
}

/// A baseline pair of an efficient cell on repeated cross-sections that
/// lacks one of its four arm and period cells and is left out of the cell.
pub(super) struct DroppedBaseline {
    pub group: i64,
    pub time: i64,
    pub base: i64,
    pub reason: SkipReason,
}

impl DroppedBaseline {
    /// The pair as a skipped cell of the diagnostics.
    fn skipped(&self) -> SkippedCell {
        SkippedCell::new(
            format!(
                "cohort({}):period({}):base({})",
                self.group, self.time, self.base
            ),
            self.reason.concept(),
            self.reason.code(),
        )
    }
}

/// Cell `(group, time)`, skipped for `reason`, as the diagnostics report it.
fn skipped_cell(group: i64, time: i64, reason: SkipReason) -> SkippedCell {
    SkippedCell::new(
        format!("cohort({group}):period({time})"),
        reason.concept(),
        reason.code(),
    )
}

/// The attempt of cell `(group, time, base)`, with its influence vector
/// appended to `influence` when it was fitted.
pub(super) fn record(
    (group, time, base): (i64, i64, i64),
    fitted: Result<(CellFit, Vec<f64>), SkipReason>,
    overlap: Option<Overlap>,
    influence: &mut Vec<f64>,
) -> Attempt {
    let result = fitted.map(|(fit, psi)| {
        influence.extend_from_slice(&psi);
        fit
    });
    Attempt {
        group,
        time,
        base,
        result,
        overlap,
        efficient: None,
    }
}

/// The output of a route, or [`Error::NoEstimableCells`] with every cell
/// and baseline pair that failed when no cell was fitted.
pub(super) fn finish(
    attempts: Vec<Attempt>,
    influence: Vec<f64>,
    sample: AttGtSample,
    dropped_baselines: Vec<DroppedBaseline>,
) -> Result<Output, Error> {
    if attempts.iter().all(|attempt| attempt.result.is_err()) {
        let cells = attempts.iter().filter_map(|attempt| {
            attempt
                .result
                .err()
                .map(|reason| skipped_cell(attempt.group, attempt.time, reason))
        });
        let baselines = dropped_baselines.iter().map(DroppedBaseline::skipped);
        return Err(Error::NoEstimableCells {
            failed: cells.chain(baselines).collect(),
        });
    }
    Ok(Output {
        attempts,
        influence,
        sample,
        dropped_baselines,
    })
}

/// Whether a unit of cohort `cohort` is a comparator for the cell of cohort
/// `group` whose later period is `pair_time`.
///
/// `comparison_cohort` is the cohort a never-treated unit was matched to, and
/// is read only under [`Comparison::MatchedNeverTreated`].
fn is_control_for_pair(
    cohort: Option<i64>,
    comparison_cohort: Option<i64>,
    group: i64,
    pair_time: i64,
    mode: Comparison,
    anticipation: i64,
) -> bool {
    match mode {
        Comparison::NeverTreated => cohort.is_none(),
        Comparison::NotYetTreated => cohort.is_none_or(|g| g > pair_time + anticipation),
        Comparison::MatchedNeverTreated => cohort.is_none() && comparison_cohort == Some(group),
    }
}
