//! The event-study estimator of de Chaisemartin and D'Haultfoeuille for
//! treatments that switch on and off and may take several values, as
//! `DIDmultiplegtDYN::did_multiplegt_dyn` computes it.
//!
//! # Estimand
//!
//! Effect $l$ estimates the actual-versus-status-quo effect of reference 1:
//! the weighted mean over the switchers of
//! $\mathbb{E}[Y_{g,F_g-1+l} - Y_{g,F_g-1+l}(D_{g,1}, \dots, D_{g,1})]$, the
//! outcome $l$ periods after the first switch against the outcome had the
//! group kept its baseline treatment, under parallel trends among groups
//! with the same baseline and no anticipation. The normalised effect
//! divides it by the switchers' mean change in treatment. The average total
//! effect is the effect per unit of treatment: the sum of the effects of
//! the switchers' changes in treatment, current and lagged, over the sum of
//! those changes.
//!
//! # Algorithm
//!
//! Each group $g$ has the baseline treatment $D_{g,1}$, its first observed
//! one, and $F_g$, the first period in which its treatment differs from it
//! ($T + 1$ if it never does). A group switches in ($S_g = 1$) when its mean
//! treatment from $F_g$ to $T_g$ is above $D_{g,1}$ and out ($S_g = 0$) when
//! it is below. $T_g$ is the last period in which some group with the same
//! baseline (and stratum) has not yet switched, less one. The effect $l$
//! periods after the first switch compares the switchers' outcome change
//! from $F_g - 1$ to $F_g - 1 + l$ with that of the groups with the same
//! baseline whose treatment has not changed by $F_g - 1 + l$:
//!
//! $$
//! \begin{aligned}
//! \text{DID}_ {+,l} = \frac{1}{N^1_l} \sum_{g : S_g = 1,\ F_g - 1 + l \le T_g} N_{g,F_g-1+l}
//! \Bigl[ & (Y_{g,F_g-1+l} - Y_{g,F_g-1}) \cr
//! & - \sum_{g^{\prime} : D_{g^{\prime},1} = D_{g,1},\ F_{g^{\prime}} > F_g - 1 + l}
//! \frac{N_{g^{\prime},F_g-1+l}}{N^c_{F_g-1+l,D_{g,1}}}
//! (Y_{g^{\prime},F_g-1+l} - Y_{g^{\prime},F_g-1}) \Bigr],
//! \end{aligned}
//! $$
//!
//! with $N^c_{t,d}$ the weighted number of groups with baseline $d$ not yet
//! switched at $t$, $\text{DID}_ {-,l}$ the same for switchers out with the
//! sign reversed, and
//!
//! $$
//! \text{DID}_ l = \frac{N^1_l \thinspace \text{DID}_ {+,l} + N^0_l \thinspace \text{DID}_ {-,l}}{N^1_l + N^0_l},
//! $$
//!
//! where $N_{g,t}$ is the weight of a cell and $N^1_l$, $N^0_l$ the weighted
//! numbers of switchers in and out. As in the package, every sum is written
//! as $\text{DID}_ l = \frac{1}{G} \sum_g U_{g,l}$ over the $G$ groups.
//! Placebo $l$ is the same with the difference $Y_{g,F_g-1-l} - Y_{g,F_g-1}$
//! for the same switchers, among those observed then. The normalised effect
//! divides $\text{DID}_ l$ by the switchers' mean of
//!
//! $$
//! \delta^D_{g,l} = (2 S_g - 1) \sum_{k=0}^{l-1} (D_{g,F_g+k} - D_{g,1}),
//! $$
//!
//! the change in treatment in the direction of the switch, missing
//! treatments left out, with the two directions' means combined in the
//! proportions $N^1_l$ and $N^0_l$. The average total effect is
//!
//! $$
//! \delta = \frac{\sum_l \bigl( N^1_l \thinspace \text{DID}_ {+,l} + N^0_l \thinspace \text{DID}_ {-,l} \bigr)}
//! {\sum_l \bigl( N^1_l \thinspace \delta^{D,+}_ l + N^0_l \thinspace \delta^{D,-}_ l \bigr)},
//! $$
//!
//! with $\delta^{D,+}_ l$ and $\delta^{D,-}_ l$ the means of
//! $(2 S_g - 1)(D_{g,F_g-1+l} - D_{g,1})$ over the switchers in and out of
//! effect $l$.
//!
//! With controls, every long difference of the outcome is first reduced by
//! $\theta_d^\top (X_{g,t} - X_{g,t-l})$, where $\theta_d$ is the coefficient
//! of the weighted regression of first differences of the outcome on those
//! of the controls with fixed effects of period, baseline and stratum, among
//! the not-yet switchers with baseline $d$. With `trends_nonparam`, the
//! comparison groups are further restricted to the switcher's stratum.
//!
//! # Options
//!
//! - `trends_lin` allows a linear trend specific to each group. Groups that
//!   switch in the second period are dropped, the outcome and the controls
//!   become first differences and the first period goes. Effect $l$ is then
//!   $\sum_{k=1}^{l} \text{DID}_ k$ on the first differences, all $l$ of them
//!   over the switchers for which every one can be estimated, and its
//!   influence function the same sum: for a switcher this is
//!   $Y_{F_g-1+l} - Y_{F_g-1} - l (Y_{F_g-1} - Y_{F_g-2})$ less the same for
//!   its controls. Placebos alike. There is no average total effect.
//! - `same_switchers` keeps the switchers that have, at each of
//!   $F_g - 1 + k$ for $k = 1, \dots, L$, a long difference and a control
//!   with one, and $F_g - 1 + L \le T_g$. With `same_switchers_pl` the
//!   placebos further need, at each $F_g - 1 - k$ for
//!   $k = 1, \dots, L_{\text{pl}}$, the difference $Y_{F_g-1-k} - Y_{F_g-1}$
//!   and a control that has not switched by $F_g - 1 - k$.
//! - `less_conservative_se` demeans a switcher's long difference in the
//!   variance within its treatment path
//!   $(D_{g,1}, F_g, D_{g,F_g}, \dots, D_{g,F_g-1+l})$ when another group
//!   shares the path, else within $(D_{g,1}, F_g, D_{g,F_g})$ when another
//!   group shares that, else within $(D_{g,1}, F_g)$, and the small-sample
//!   factor counts the switchers' cells. The placebos keep the default
//!   cohorts, as in the package.
//! - `continuous` with order $p$ compares groups within the stratum whatever
//!   their baseline, and adds the controls $\mathbf{1}(t \ge j) D_{g,1}^k$
//!   for every period $j$ after the first and $k = 1, \dots, p$: without a change of
//!   treatment the outcome evolves as a polynomial in the baseline with
//!   coefficients specific to each period. The switchers' cohorts use the
//!   indicator of having switched times the direction of the switch, and
//!   the normalisation and the average total effect the treatment itself.
//! - [`DcdhFit::normalized_weights`] and [`DcdhFit::average_time_periods`]
//!   describe the switchers' treatment changes. [`Dcdh::design`],
//!   [`Dcdh::first_switch_dates`], [`Dcdh::heterogeneity`],
//!   [`Dcdh::fit_by`] and [`Dcdh::fit_by_path`] are the package's
//!   `design`, `date_first_switch`, `predict_het`, `by` and `by_path`,
//!   and [`Dcdh::bootstrap`] its `bootstrap`.
//!
//! # Variance
//!
//! The variance is that of the package's influence-function estimator. Each
//! group's term $U^{\text{var}}_ {g,l}$ is $U_{g,l}$ with every cell's long
//! difference demeaned within its cohort (switchers by baseline,
//! first-switch date, treatment at $F_g$ and stratum; controls by baseline,
//! period and stratum, or the union of the two when a cohort has one
//! member) and scaled by $\sqrt{n / (n - 1)}$ for a cohort of $n$ groups or
//! clusters. With controls, the term of the estimated $\theta_d$ is
//! subtracted. The terms of the two directions combine as the estimates do,
//! and the normalised effect's are divided by its denominator. Then
//!
//! $$
//! \widehat{\operatorname{Var}}(\text{DID}_ l) = \frac{1}{G^2} \sum_c \Bigl( \sum_{g \in c} U^{\text{var}}_ {g,l} \Bigr)^2
//! $$
//!
//! over the clusters $c$ (the groups without clustering), without centring.
//! The covariance of two estimates is the same sum of products, which gives
//! the joint tests that all effects, or all placebos, are zero and that the
//! effects are equal. The intervals are $\hat\delta \pm z \thinspace \mathrm{se}$
//! with $z = \Phi^{-1}(0.5 \thinspace \text{level} + 0.5)$, and the p-values
//! $2 \Phi(-\lvert \hat\delta / \mathrm{se} \rvert)$.
//!
//! [`DcdhFit::influence`] holds $\psi_g = U^{\text{var}}_ {g,l}$ of each
//! group, normalised like the estimate, on the per-unit scale of
//! [`epistat_inference::Influence`] under [`ClusterRule::NoSmallSample`], so
//! that the reported variance is $\sum_c (\sum_{g \in c} \psi_g)^2 / G^2$.
//! [`Influence::variance`] centres the cluster sums and the package does
//! not, so the two agree when the values sum to zero. Without clusters the
//! reported variance is the centred one plus $(\sum_g \psi_g)^2 / G^3$.
//!
//! # The package's versions, and where this departs from them
//!
//! The rules are those of `DIDmultiplegtDYN` 2.4.0. Its tests run against
//! 2.2.0, the last release that runs without the R package polars, which is
//! not on CRAN. The two releases compute the same numbers on these options
//! except where 2.4.0 changed a rule, and there this module follows 2.4.0:
//!
//! - The variance term of $\theta_d$ scales the inverse of the controls' Gram
//!   matrix by the sum of $N_{g,t}$ over the not-yet switchers of baseline $d$
//!   that enter its regression. 2.2.0 sums over all groups and baselines,
//!   which changes the standard errors with controls and more than one
//!   baseline treatment.
//! - A cell whose cohort has one cluster is demeaned by 0 with factor 1;
//!   2.2.0 drops its variance term.
//! - The regression of the fitted values with period effects is weighted;
//!   2.2.0 drops the weights by accident.
//! - The equality test may cover a range of effects.
//!
//! It departs from both releases in these points:
//!
//! - The covariance matrix is $\sum_c \psi_c \psi_c^\top / G^2$, with
//!   $\psi_c$ the vector of the cluster's sums. The package's
//!   `coef$vcov` takes the first group's term for every group off the
//!   diagonal, so its covariances are wrong; its joint tests form them
//!   correctly, and agree with these.
//! - The weighted cell counts of a placebo combine the two directions by
//!   their maximum, as for the effects. 2.4.0 takes the switchers in only.
//! - The joint tests solve the covariance matrix and give `None` when it is
//!   singular. 2.2.0 uses `matlib::Ginv`, 2.4.0 returns NA when an
//!   eigenvalue is below `1e-10`.
//! - The input is one row per group and period; the package averages
//!   duplicate rows. The stratum and the cluster must be constant within a
//!   group. The package leaves the stratum missing in the cells its
//!   balancing adds, which changes $T_g$ with `trends_nonparam` on an
//!   unbalanced panel; here those cells take their group's stratum.
//! - Controls that are collinear among the not-yet switchers of a baseline,
//!   or a baseline whose groups share one first-switch date, are an error;
//!   the package uses a generalised inverse, or fails.
//! - A period inside the panel that loses all its rows to the sample rules
//!   is an error.
//! - An estimate that is not finite, as a normalised effect with a zero
//!   denominator, is `None`.
//!
//! - With `trends_lin`, the first differences are between consecutive
//!   periods, so a period missing from a group's rows leaves the next one
//!   missing. The package differences consecutive rows, across the gap.
//! - With `trends_lin`, the unweighted number of switchers of an estimate
//!   is that of the pass that gives the estimate. The package reports the
//!   number from the last pass that touches it, which keeps only the
//!   switchers that allow more effects or placebos.
//! - With `continuous`, a missing treatment before the first switch is
//!   filled with the group's own baseline; the package fills it with the 0
//!   it puts in the baseline's place. The period controls are those of the
//!   periods after the first of the panel; the package numbers the periods
//!   from 2 by position but compares the number to the period, so when the
//!   panel does not start in the first period, as with `trends_lin`, it
//!   misses the last period and adds a constant. A period control that is
//!   zero among the not-yet switchers (one not-yet switcher, or all with
//!   one baseline, in that period) is left out, as the package's
//!   generalised inverse leaves it out; other collinear controls are an
//!   error.
//! - `predict_het` needs the outcome at $F_g - 2$ to decide which dimensions
//!   of the cells vary only with `trends_lin`; the package always does
//!   (`!is.null(trends_lin)` is always true). A switcher alone in its cell
//!   adds nothing to the HC2 covariance, where the package gives NaN, and
//!   the intervals are at the configured level, where the package uses 95%.
//! - The normalised weights of an effect are over its switchers. With
//!   `switchers` in or out the package also counts the switchers of the
//!   other direction, and with `same_switchers` those that lack a horizon.
//! - `average_time_periods` with `continuous` takes the treatment itself; the
//!   package takes its recoded indicator.
//! - `by_path` gives each path the switchers on it and the not-yet switchers
//!   of the same baseline from the input rows. The package matches the
//!   baseline on the first character of the path's text, and draws the rows
//!   from those left after its sample rules, which with `trends_lin` drops
//!   a second period. Paths with as many switchers are in increasing
//!   lexicographic order; 2.2.0 orders them by first appearance and 2.4.0
//!   by the text of the path.
//! - The bootstrap gives a group drawn `m` times `m` times its weights, as
//!   2.4.0 does and as 2.2.0's duplicated rows amount to; 2.2.0 fails with a
//!   cluster.
//!
//! `more_granular_demeaning` of 2.4.0 sets `less_conservative_se` and is
//! not a separate option. `reset` and `predict_het_hc2bm` are not
//! implemented.
//!
//! # Cost
//!
//! The work is linear in the cells of the balanced grid of groups and
//! periods for each effect and placebo, times the number of controls, with
//! one sort for the cluster counts. `same_switchers` adds a pass per effect
//! and placebo, `trends_lin` runs `L` passes of up to `L` effects, and
//! `average_time_periods` counts controls over pairs of periods, $T^2$ per
//! group. Nothing is parallel except the bootstrap's replicates, which do
//! not share draws, so the results do not depend on the number of
//! threads.
//!
//! # References
//!
//! 1. de Chaisemartin C, D'Haultfoeuille X. Difference-in-differences
//!    estimators of intertemporal treatment effects. Rev Econ Stat 2024.
//!    doi:10.1162/rest_a_01414
//! 2. de Chaisemartin C, D'Haultfoeuille X, Ciccia D, Vazquez-Bare G and
//!    others. R package `DIDmultiplegtDYN` 2.4.0, 2026, functions
//!    `did_multiplegt_main` and `did_multiplegt_dyn_core`.

#![expect(
    clippy::float_cmp,
    reason = "the indicators of the package are exactly 0, 1 or NaN, and R compares them and the treatment values exactly"
)]

mod bootstrap;
mod controls;
mod core;
pub(crate) mod data;
pub(crate) mod design;
pub(crate) mod het;
mod panel;
pub(crate) mod subsets;
mod summaries;

pub use self::bootstrap::{DcdhBootstrap, DcdhBootstrapTerm};
pub(crate) use self::data::SwitchingPanel;
pub use self::design::{DcdhDesign, DcdhPath, DcdhSwitchDate, DcdhSwitchDates};
pub use self::het::DcdhHeterogeneity;
pub use self::subsets::{DcdhPathResult, DcdhSubgroup};

use epistat_core::{
    Acceptances, CodeOrder, Diagnostics, Estimator, FitError, Missing, Table, Weights,
};
use epistat_core::{Bootstrap, Covariance, Estimate, InputError, Interval, Level};
use epistat_inference::{ClusterRule, Influence, InfluenceScale, Keys};
use epistat_linalg::Mat;
use epistat_stats::dist::normal;
use rayon::prelude::*;

use crate::error::Error;
use crate::methods::bind::{BoundSwitching, SwitchingRoles};
use crate::methods::fe_output;

use self::controls::Controls;
use self::core::{DirectionTerms, Options, Terms, direction};
use self::panel::{Panel, prepare};
use self::summaries::{lag_weights, time_periods};

/// Which switchers enter the effects.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum DcdhSwitchers {
    /// Switchers in and out (`switchers = ""`).
    #[default]
    Both,
    /// Switchers in only.
    In,
    /// Switchers out only.
    Out,
}

/// The test that effects are equal (`effects_equal`).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum DcdhEffectsEqual {
    /// No test.
    #[default]
    None,
    /// All effects.
    All,
    /// Effects `first..=last`, `last` cut to the number estimated.
    Range {
        /// First effect of the range, from 1.
        first: usize,
        /// Last effect of the range.
        last: usize,
    },
}

epistat_core::spec! {
    /// The `did_multiplegt_dyn` estimator of de Chaisemartin and
    /// D'Haultfoeuille, its options named after the package's arguments,
    /// with the package's defaults.
    ///
    /// [`fit`](Self::fit) reads a table with one row per unit and period:
    /// the unit, the period, the outcome and the treatment, either of the
    /// last two null where missing, and optionally sampling weights,
    /// controls, strata, clusters, subgroups and the covariates of the
    /// heterogeneity regression. [`fit_data`](Self::fit_data) takes a
    /// [`SwitchingPanel`] and ignores the roles, as the functions of the
    /// [`engine`](crate::engine) do.
    #[expect(
        clippy::struct_excessive_bools,
        reason = "the options are the R function's logical arguments"
    )]
    #[derive(Debug, Clone, PartialEq)]
    pub struct Dcdh {
        optional {
            /// The number of effects requested, at least 1; by default 1.
            effects / get_effects: usize = 1, r "effects";
            /// The number of placebos requested, at most `effects`; by
            /// default 0.
            placebo / get_placebo: usize = 0, r "placebo";
            /// Normalised effects.
            normalized / get_normalized: bool = false, r "normalized";
            /// Which switchers to use.
            switchers / get_switchers: DcdhSwitchers = DcdhSwitchers::Both, r "switchers";
            /// Only never-switchers as controls.
            only_never_switchers / get_only_never_switchers: bool = false,
                r "only_never_switchers";
            /// Keep groups whose treatment goes both above and below its
            /// baseline.
            dont_drop_larger_lower / get_dont_drop_larger_lower: bool = false,
                r "dont_drop_larger_lower";
            /// Drop a group's outcomes from its first missing treatment, when
            /// that is before its first switch.
            drop_if_d_miss_before_first_switch / get_drop_if_d_miss_before_first_switch: bool =
                false, r "drop_if_d_miss_before_first_switch";
            /// The equality test of the effects.
            effects_equal / get_effects_equal: DcdhEffectsEqual = DcdhEffectsEqual::None,
                r "effects_equal";
            /// The level of the intervals; by default 95%.
            level / get_level: Level = Level::P95, r "ci_level";
            /// Group-specific linear trends: effect `l` is the sum of effects
            /// `1..=l` on the outcome's first difference, each over the
            /// switchers for which all of them can be estimated. There is no
            /// average total effect.
            trends_lin / get_trends_lin: bool = false, r "trends_lin";
            /// Only switchers for which every effect can be estimated.
            same_switchers / get_same_switchers: bool = false, r "same_switchers";
            /// With `same_switchers`, only switchers for which every placebo
            /// can also be estimated enter the placebos.
            same_switchers_pl / get_same_switchers_pl: bool = false, r "same_switchers_pl";
            /// Switchers demeaned within their treatment paths in the
            /// variance (`more_granular_demeaning` of 2.4.0 sets the same
            /// option).
            less_conservative_se / get_less_conservative_se: bool = false,
                r "less_conservative_se";
            /// Compute [`DcdhFit::average_time_periods`].
            average_time_periods / get_average_time_periods: bool = false, r _;
            /// How the cluster labels are numbered.
            cluster_order / get_cluster_order: CodeOrder = CodeOrder::Natural, r _;
            /// What a null in a column a role reads does:
            /// [`Missing::Error`], the default, refuses it, and
            /// [`Missing::DropRows`] leaves the row out and counts it in the
            /// diagnostics. A null outcome or treatment means missing, as in
            /// the package.
            missing / get_missing: Missing = Missing::Error, r _;
        }
        maybe {
            /// A continuous baseline treatment: the polynomial order in the
            /// baseline of the outcome's evolution without a change in
            /// treatment, at least 1.
            continuous / get_continuous: usize, r "continuous";
            /// The bootstrap of [`DcdhFit::bootstrap`], at least two
            /// replicates; unset, the analytic inference alone.
            /// [`design`](Self::design),
            /// [`first_switch_dates`](Self::first_switch_dates) and
            /// [`heterogeneity`](Self::heterogeneity) ignore it.
            bootstrap / get_bootstrap: Bootstrap, r "bootstrap";
            /// The column of the unit, the group.
            id / get_id: String as into, r "group";
            /// The column of the period, integers or dates.
            period / get_period: String as into, r "time";
            /// The column of the outcome, null where missing.
            outcome / get_outcome: String as into, r "outcome";
            /// The column of the treatment, null where missing.
            treatment / get_treatment: String as into, r "treatment";
            /// The sampling weights, `Weights::sampling(column)`; weights of
            /// another kind are refused.
            weights / get_weights: Weights, r "weight";
            /// The covariates the long differences are reduced by, R's
            /// `controls`.
            terms / get_terms: epistat_linalg::design::Terms as into, r "controls";
            /// The column of the strata, constant within a unit:
            /// comparisons are made within strata.
            strata / get_strata: String as into, r "trends_nonparam";
            /// The column of the clusters, constant within a unit.
            cluster / get_cluster: String as into, r "cluster";
            /// The column of the subgroups of [`fit_by`](Self::fit_by),
            /// constant within a unit.
            by / get_by: String as into, r "by";
            /// The covariates of [`heterogeneity`](Self::heterogeneity),
            /// constant within a unit.
            het_terms / get_het_terms: epistat_linalg::design::Terms as into, r "predict_het";
        }
    }
}

impl Dcdh {
    /// The estimates of the columns of `table` that the roles name.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a role that is not
    /// set, a column that is missing or of the wrong kind, a null in the
    /// unit, period or another role that may not have one, and the checks
    /// of [`SwitchingPanel`]; otherwise as [`fit_data`](Self::fit_data).
    pub fn fit(&self, table: &Table<'_>) -> Result<DcdhFit, FitError<DcdhFit, Error>> {
        let bound = self.bind(table)?;
        bound.dropped.record(self.fit_data(&bound.view()?))
    }

    /// The treatment paths of the switchers in the columns of `table` that
    /// the roles name, as [`dcdh_design`](crate::engine::dcdh_design) gives them for the panel.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a role that is not set, a column that is missing
    /// or of the wrong kind, or a null where none may be; otherwise as
    /// [`dcdh_design`](crate::engine::dcdh_design).
    pub fn design(&self, table: &Table<'_>, coverage: f64) -> Result<DcdhDesign, Error> {
        design::design(&self.bind(table)?.view()?, self, coverage)
    }

    /// The periods of the switchers' first change in treatment in the
    /// columns of `table` that the roles name, as
    /// [`first_switch_dates`](crate::engine::first_switch_dates) gives them
    /// for the panel.
    ///
    /// # Errors
    ///
    /// As [`design`](Self::design), and otherwise as
    /// [`first_switch_dates`](crate::engine::first_switch_dates).
    pub fn first_switch_dates(
        &self,
        table: &Table<'_>,
        by_baseline: bool,
    ) -> Result<Vec<DcdhSwitchDates>, Error> {
        design::first_switch_dates(&self.bind(table)?.view()?, self, by_baseline)
    }

    /// The heterogeneity of the effects in the covariates
    /// [`het_terms`](Self::het_terms) names, in the columns of
    /// `table` that the roles name, as
    /// [`dcdh_heterogeneity`](crate::engine::dcdh_heterogeneity) gives it
    /// for the panel.
    ///
    /// # Errors
    ///
    /// As [`design`](Self::design), and otherwise as
    /// [`dcdh_heterogeneity`](crate::engine::dcdh_heterogeneity).
    pub fn heterogeneity(
        &self,
        table: &Table<'_>,
        effects: Option<&[usize]>,
    ) -> Result<Vec<DcdhHeterogeneity>, Error> {
        het::heterogeneity(&self.bind(table)?.view()?, self, effects)
    }

    /// The estimator on the units of each subgroup of the column
    /// [`by`](Self::by) names, in the columns of `table` that the roles
    /// name, as [`by`](crate::engine::dcdh_by) gives it for the panel.
    ///
    /// # Errors
    ///
    /// As [`design`](Self::design), and otherwise as [`by`](crate::engine::dcdh_by).
    pub fn fit_by(&self, table: &Table<'_>) -> Result<Vec<DcdhSubgroup>, Error> {
        subsets::by(&self.bind(table)?.view()?, self)
    }

    /// The estimator for the most common treatment paths of the switchers
    /// in the columns of `table` that the roles name, as
    /// [`dcdh_by_path`](crate::engine::dcdh_by_path) gives it for the panel.
    ///
    /// # Errors
    ///
    /// As [`design`](Self::design), and otherwise as
    /// [`dcdh_by_path`](crate::engine::dcdh_by_path).
    pub fn fit_by_path(
        &self,
        table: &Table<'_>,
        paths: Option<usize>,
    ) -> Result<Vec<DcdhPathResult>, Error> {
        subsets::by_path(&self.bind(table)?.view()?, self, paths)
    }

    /// The switching panel the roles name in `table`.
    fn bind(&self, table: &Table<'_>) -> Result<BoundSwitching, Error> {
        BoundSwitching::read(&self.roles(), table)
    }

    /// The columns the roles name.
    fn roles(&self) -> SwitchingRoles<'_> {
        SwitchingRoles {
            id: self.id.as_ref(),
            period: self.period.as_ref(),
            outcome: self.outcome.as_ref(),
            treatment: self.treatment.as_ref(),
            weights: self.weights.as_ref(),
            controls: self.terms.as_ref(),
            strata: self.strata.as_ref(),
            cluster: self.cluster.as_ref(),
            by: self.by.as_ref(),
            het_covariates: self.het_terms.as_ref(),
            cluster_order: self.cluster_order,
            missing: self.missing,
        }
    }

    /// The event-study effects of the first treatment change, their
    /// placebos, the average total effect and the package's analytic
    /// inference, with the bootstrap of [`bootstrap`](Self::bootstrap)
    /// beside it; the roles are not read. See the module documentation for
    /// the estimator and the variance.
    ///
    /// The sample rules are the package's: groups whose treatment goes both
    /// above and below the baseline lose their rows from the period when
    /// both have happened, baselines (by stratum) whose groups all switch at
    /// the same date are dropped, periods without a control are dropped per
    /// baseline, and missing treatments are filled by the package's
    /// conventions.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for options outside their
    /// domain, [`Error::Unsupported`] for options that do not combine,
    /// [`Error::NoEffect`] when no effect can be estimated,
    /// [`Error::EmptyPeriod`] for a period that loses all its rows, and
    /// [`Error::Controls`] for controls that cannot be used.
    ///
    /// # Panics
    ///
    /// Only when a number of periods or effects does not fit in `i64`.
    pub fn fit_data(&self, data: &SwitchingPanel<'_>) -> Result<DcdhFit, FitError<DcdhFit, Error>> {
        Ok(estimate(data, self)?)
    }
}

/// One estimate: an effect, a placebo or the average total effect, with the
/// columns of the package's results.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct DcdhTerm {
    /// `l` for effect `l`, `-l` for placebo `l`, 0 for the average.
    pub relative_period: i64,
    /// The estimate with its analytic standard error, its normal interval at
    /// the options' level and its normal p-value; `None` when it has no
    /// switcher or no control.
    pub estimate: Option<Estimate>,
    /// Cells used ("N").
    pub n_cells: usize,
    /// Switchers used ("Switchers").
    pub n_switchers: f64,
    /// Weighted cells ("N.w").
    pub n_cells_weighted: f64,
    /// Weighted switchers ("Switchers.w").
    pub n_switchers_weighted: f64,
}

/// The result of [`Dcdh::fit`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct DcdhFit {
    effects: Vec<DcdhTerm>,
    placebos: Vec<DcdhTerm>,
    average_total_effect: DcdhTerm,
    p_joint_effects: Option<f64>,
    p_joint_placebos: Option<f64>,
    p_equal_effects: Option<f64>,
    covariance: Covariance,
    normalization: Vec<Option<f64>>,
    placebo_normalization: Vec<Option<f64>>,
    delta_d_avg_total: Option<f64>,
    normalized_weights: Vec<Option<Vec<f64>>>,
    average_time_periods: Option<DcdhAverageTimePeriods>,
    n_units: usize,
    units: Vec<u32>,
    clusters: Option<Vec<u32>>,
    influence: Option<Influence>,
    bootstrap: Option<DcdhBootstrap>,
    pub(crate) level: Level,
    pub(crate) diagnostics: Diagnostics,
}

impl DcdhFit {
    /// Effects `1..=L`, where `L` is the number requested or fewer when the
    /// data allow fewer.
    #[must_use]
    pub fn effects(&self) -> &[DcdhTerm] {
        &self.effects
    }

    /// Placebos $1, \dots, L_{\text{pl}}$.
    #[must_use]
    pub fn placebos(&self) -> &[DcdhTerm] {
        &self.placebos
    }

    /// The average total effect.
    #[must_use]
    pub const fn average_total_effect(&self) -> &DcdhTerm {
        &self.average_total_effect
    }

    /// Upper-tail probability of the Wald test that all effects are zero,
    /// with at least two effects that are all estimated.
    #[must_use]
    pub const fn p_joint_effects(&self) -> Option<f64> {
        self.p_joint_effects
    }

    /// The same for the placebos.
    #[must_use]
    pub const fn p_joint_placebos(&self) -> Option<f64> {
        self.p_joint_placebos
    }

    /// The test that the effects are equal, when requested.
    #[must_use]
    pub const fn p_equal_effects(&self) -> Option<f64> {
        self.p_equal_effects
    }

    /// The covariance of the effects then the placebos, `None` where an
    /// estimate has no standard error.
    #[must_use]
    pub const fn covariance(&self) -> &Covariance {
        &self.covariance
    }

    /// With `normalized`, the denominator of each effect.
    #[must_use]
    pub fn normalization(&self) -> &[Option<f64>] {
        &self.normalization
    }

    /// With `normalized`, the denominator of each placebo.
    #[must_use]
    pub fn placebo_normalization(&self) -> &[Option<f64>] {
        &self.placebo_normalization
    }

    /// Average number of periods over which an effect accumulates, the
    /// package's average of the total effect's horizons; `None` with
    /// `trends_lin`.
    #[must_use]
    pub const fn delta_d_avg_total(&self) -> Option<f64> {
        self.delta_d_avg_total
    }

    /// With `normalized`, the weights that normalised effect `l` puts on the
    /// effects of the current treatment and its lags (`normalized_weights`):
    /// entry `k` of row `l - 1` is the weight of lag `k`, for `k < l`.
    /// `None` for an effect without a normalisation.
    #[must_use]
    pub fn normalized_weights(&self) -> &[Option<Vec<f64>>] {
        &self.normalized_weights
    }

    /// With [`Dcdh::average_time_periods`], the average number of periods
    /// over which a dose of treatment affects the outcome.
    #[must_use]
    pub fn average_time_periods(&self) -> Option<&DcdhAverageTimePeriods> {
        self.average_time_periods.as_ref()
    }

    /// `G`, the number of units that divides every estimate.
    #[must_use]
    pub const fn n_units(&self) -> usize {
        self.n_units
    }

    /// The codes of those units, increasing: every unit left after the
    /// baseline rule, including those without rows in the estimation.
    #[must_use]
    pub fn units(&self) -> &[u32] {
        &self.units
    }

    /// The cluster code of each of those units, when clustered.
    #[must_use]
    pub fn clusters(&self) -> Option<&[u32]> {
        self.clusters.as_deref()
    }

    /// The influence functions of the estimates with a standard error, one
    /// column each in the order of the effects, the placebos and the
    /// average total effect, one value per unit of [`DcdhFit::units`] (0 for a
    /// unit without rows in the estimation), normalised like the estimate;
    /// `None` when no estimate has a standard error. The columns are under
    /// [`ClusterRule::NoSmallSample`]; see the module documentation for how
    /// [`Influence::variance`] relates to the reported standard errors.
    /// [`DcdhFit::influence_of`] finds the column of an estimate.
    #[must_use]
    pub fn influence(&self) -> Option<&Influence> {
        self.influence.as_ref()
    }

    /// With [`Dcdh::bootstrap`], the bootstrap standard errors.
    #[must_use]
    pub fn bootstrap(&self) -> Option<&DcdhBootstrap> {
        self.bootstrap.as_ref()
    }
}

impl DcdhFit {
    /// The influence function of estimate `j`, counting the effects, then
    /// the placebos, then the average total effect; `None` for an estimate
    /// without a standard error or one out of range.
    #[must_use]
    pub fn influence_of(&self, j: usize) -> Option<&[f64]> {
        let defined = self
            .effects
            .iter()
            .chain(&self.placebos)
            .chain(std::iter::once(&self.average_total_effect))
            .map(|t| t.estimate.is_some_and(|e| e.se.is_some()));
        fe_output::column_of(self.influence.as_ref(), defined, j)
    }
}

/// The `average_time_periods` output: over the switchers' changes in treatment
/// at $F_g + k$, the mean of $M_g - k$, the number of periods from $F_g + k$
/// to the last effect the switcher contributes to, weighted by the size of
/// the change.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct DcdhAverageTimePeriods {
    /// The weighted mean, `None` when no switcher changes treatment.
    pub average: Option<f64>,
    /// Its numerator.
    pub numerator: f64,
    /// Its denominator.
    pub denominator: f64,
    /// The weighted number of switchers contributing at each `k`, from 0.
    pub switchers: Vec<f64>,
}

/// One estimate assembled from the two directions.
struct Combined {
    estimate: Option<f64>,
    /// Per grid group, `None` without a standard error.
    psi: Option<Vec<f64>>,
    n_switchers: f64,
    n_switchers_dw: f64,
    count: Vec<f64>,
    delta: Option<f64>,
}

/// The standard normal quantile of the package's intervals,
/// `qnorm(1 - (1 - ci_level) / 2)` written as `0.5 ci_level + 0.5`.
fn z_of(level: Level) -> f64 {
    normal::quantile(0.5 * level.confidence_value() + 0.5)
}

/// `value` with the standard error `se`, the interval `value -/+ z se` at
/// `level` and the normal p-value; the standard error, and with it the
/// interval and the p-value, `None` unless finite.
fn normal_estimate(value: f64, se: Option<f64>, z: f64, level: Level) -> Estimate {
    let se = se.filter(|s| s.is_finite());
    let point = Estimate::point(value).with_se(se);
    let Some(s) = se else {
        return point;
    };
    point
        .with_interval(Some(Interval::new(
            Some(value - z * s),
            Some(value + z * s),
            level,
        )))
        .with_p_value((s > 0.0).then(|| 2.0 * normal::cdf(-(value / s).abs())))
}

fn live(t: Option<&Terms>) -> Option<&Terms> {
    t.filter(|t| t.n != 0.0)
}

type Side<'a> = (f64, f64, &'a [f64], &'a [f64]);

fn side(d: Option<&DirectionTerms>) -> Option<Side<'_>> {
    d.filter(|d| d.sum_n != 0.0).map(|d| {
        (
            d.ate_den,
            d.sum_n,
            d.ate_u.as_slice(),
            d.ate_u_var.as_slice(),
        )
    })
}

fn n_of(t: Option<&Terms>) -> f64 {
    t.map_or(0.0, |t| t.n)
}

fn estimable(switchers: DcdhSwitchers, n1: f64, n0: f64) -> bool {
    match switchers {
        DcdhSwitchers::Both => n1 != 0.0 || n0 != 0.0,
        DcdhSwitchers::In => n1 != 0.0,
        DcdhSwitchers::Out => n0 != 0.0,
    }
}

fn combine(panel: &Panel, plus: Option<&Terms>, minus: Option<&Terms>, options: &Dcdh) -> Combined {
    let gn = panel.n_grid_groups();
    let cells = gn * panel.nt;
    let (n1, n0) = (n_of(plus), n_of(minus));
    let (p, m) = (live(plus), live(minus));
    let (a, b) = (n1 / (n1 + n0), n0 / (n1 + n0));
    let mut total = 0.0;
    let mut psi = vec![0.0; gn];
    for g in 0..gn {
        let up = p.map_or(0.0, |t| t.u[g]);
        let um = m.map_or(0.0, |t| -t.u[g]);
        total += a * up + b * um;
        let vp = p.map_or(0.0, |t| t.u_var[g]);
        let vm = m.map_or(0.0, |t| -t.u_var[g]);
        psi[g] = vp * a + vm * b;
    }
    let mut count = vec![0.0; cells];
    for (c, slot) in count.iter_mut().enumerate() {
        let cp = p.map_or(0.0, |t| t.count[c]);
        let cm = m.map_or(0.0, |t| t.count[c]);
        *slot = if cp > cm { cp } else { cm };
    }
    let delta = options
        .normalized
        .then(|| a * p.map_or(0.0, |t| t.delta_norm) + b * m.map_or(0.0, |t| t.delta_norm));
    let mut estimate = total / panel.n_groups;
    let ok = estimable(options.switchers, n1, n0);
    if let Some(d) = delta {
        estimate /= d;
        for v in &mut psi {
            *v /= d;
        }
    }
    let n_dw = plus.map_or(0.0, |t| t.n_dw) + minus.map_or(0.0, |t| t.n_dw);
    Combined {
        estimate: (ok && estimate.is_finite()).then_some(estimate),
        psi: ok.then_some(psi),
        n_switchers: n1 + n0,
        n_switchers_dw: n_dw,
        count,
        delta,
    }
}

/// Sums of `psi` by cluster (by group without clusters), over `G`.
fn cluster_sums(panel: &Panel, psi: &[f64]) -> Vec<f64> {
    match &panel.cluster {
        None => psi.iter().map(|v| v / panel.n_groups).collect(),
        Some(cl) => {
            let mut s = vec![0.0; panel.n_cluster];
            for (g, v) in psi.iter().enumerate() {
                s[cl[g]] += v;
            }
            s.iter().map(|v| v / panel.n_groups).collect()
        }
    }
}

fn sum_sq(v: &[f64]) -> f64 {
    epistat_stats::sum::lanes::sum_squares(v)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    epistat_stats::sum::lanes::dot(a, b)
}

fn wald(estimates: &[f64], cov: &[Vec<f64>]) -> Option<f64> {
    let k = estimates.len();
    let m = Mat::from_fn(k, k, |i, j| cov[i][j]);
    epistat_inference::wald::test(estimates, m.as_ref())
        .ok()
        .and_then(|w| w.p_value())
}

/// The joint test that `estimates` are zero, from their cluster sums.
fn joint_test(estimates: &[Option<f64>], sums: &[Option<Vec<f64>>]) -> Option<f64> {
    if estimates.len() < 2 {
        return None;
    }
    let b: Option<Vec<f64>> = estimates.iter().copied().collect();
    let s: Option<Vec<&Vec<f64>>> = sums.iter().map(Option::as_ref).collect();
    let (b, s) = (b?, s?);
    let cov: Vec<Vec<f64>> = s
        .iter()
        .map(|x| s.iter().map(|y| dot(x, y)).collect())
        .collect();
    wald(&b, &cov)
}

/// The test that `estimates` are equal: `D b = 0` with `D` the first `k - 1`
/// rows of the identity less `1/k`.
#[expect(
    clippy::needless_range_loop,
    reason = "the contrast matrix is indexed as in its formula"
)]
fn equality_test(estimates: &[Option<f64>], sums: &[Option<Vec<f64>>]) -> Option<f64> {
    let k = estimates.len();
    if k < 2 {
        return None;
    }
    let b: Vec<f64> = estimates.iter().copied().collect::<Option<_>>()?;
    let s: Vec<&Vec<f64>> = sums.iter().map(Option::as_ref).collect::<Option<_>>()?;
    let kf = k as f64;
    let d = |i: usize, j: usize| f64::from(u8::from(i == j)) - 1.0 / kf;
    let v: Vec<Vec<f64>> = s
        .iter()
        .map(|x| s.iter().map(|y| dot(x, y)).collect())
        .collect();
    let db: Vec<f64> = (0..k - 1)
        .map(|i| epistat_stats::sum::compensated((0..k).map(|j| d(i, j) * b[j])))
        .collect();
    let mut dvd = vec![vec![0.0; k - 1]; k - 1];
    for (i, row) in dvd.iter_mut().enumerate() {
        for (j, slot) in row.iter_mut().enumerate() {
            let mut acc = 0.0;
            for p in 0..k {
                for q in 0..k {
                    acc += d(i, p) * v[p][q] * d(j, q);
                }
            }
            *slot = acc;
        }
    }
    wald(&db, &dvd)
}

/// The estimates of `options` on `data`.
pub(super) fn estimate(data: &SwitchingPanel<'_>, options: &Dcdh) -> Result<DcdhFit, Error> {
    validate(options)?;
    let mut result = analytic(data, options)?;
    if let Some(draws) = options.bootstrap {
        result.bootstrap = Some(bootstrap::run(data, options, &result, draws));
    }
    Ok(result)
}

/// The estimates with the analytic inference alone.
fn analytic(data: &SwitchingPanel<'_>, options: &Dcdh) -> Result<DcdhFit, Error> {
    let panel = prepare(data, options)?;
    let controls = if panel.controls.is_empty() {
        None
    } else {
        Some(Controls::new(&panel)?)
    };
    let counts = counts(&panel, options)?;
    let (inn, out) = directions(&panel, controls.as_ref(), options, &counts);
    assemble(data, &panel, options, &counts, inn.as_ref(), out.as_ref())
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

fn validate(options: &Dcdh) -> Result<(), Error> {
    if options.effects == 0 {
        return Err(domain("effects", 0.0, "1 or more"));
    }
    if let DcdhEffectsEqual::Range { first, last } = options.effects_equal
        && (first < 1 || last <= first)
    {
        return Err(domain(
            "effects_equal",
            first as f64,
            "a range first..=last with 1 <= first < last",
        ));
    }
    if options.same_switchers_pl && !options.same_switchers {
        return Err(Error::Unsupported {
            what: "same_switchers_pl without same_switchers",
        });
    }
    if options.continuous == Some(0) {
        return Err(domain("continuous", 0.0, "1 or more"));
    }
    if let Some(draws) = options.bootstrap
        && draws.replicates < 2
    {
        return Err(domain(
            "bootstrap replicates",
            draws.replicates as f64,
            "2 or more",
        ));
    }
    Ok(())
}

/// The numbers of effects and placebos each direction allows, and those
/// estimated.
struct Counts {
    l: usize,
    l_pl: usize,
    in_effects: usize,
    out_effects: usize,
    in_placebos: usize,
    out_placebos: usize,
}

fn counts(panel: &Panel, options: &Dcdh) -> Result<Counts, Error> {
    let gn = panel.n_grid_groups();
    let max_of = |inc: f64, f: &dyn Fn(usize) -> Option<i64>| {
        (0..gn).filter(|&g| panel.s_g[g] == inc).filter_map(f).max()
    };
    // With `trends_lin` the panel starts in the second period, which leaves
    // one placebo fewer.
    let shift = i64::from(options.trends_lin);
    let in_effects = max_of(1.0, &|g| Some(panel.l_g[g])).unwrap_or(0).max(0);
    let out_effects = max_of(0.0, &|g| Some(panel.l_g[g])).unwrap_or(0).max(0);
    let pin = (max_of(1.0, &|g| panel.l_g_placebo[g]).unwrap_or(0).max(0) - shift).max(0);
    let pout = (max_of(0.0, &|g| panel.l_g_placebo[g]).unwrap_or(0).max(0) - shift).max(0);
    let to_usize = |v: i64| usize::try_from(v).expect("not negative");
    let (in_effects, out_effects, in_placebos, out_placebos) = (
        to_usize(in_effects),
        to_usize(out_effects),
        to_usize(pin),
        to_usize(pout),
    );
    let (avail, avail_pl) = match options.switchers {
        DcdhSwitchers::Both => (in_effects.max(out_effects), in_placebos.max(out_placebos)),
        DcdhSwitchers::In => (in_effects, in_placebos),
        DcdhSwitchers::Out => (out_effects, out_placebos),
    };
    if avail == 0 {
        return Err(Error::NoEffect);
    }
    let l = avail.min(options.effects);
    Ok(Counts {
        l,
        l_pl: avail_pl.min(options.placebo).min(options.effects),
        in_effects,
        out_effects,
        in_placebos,
        out_placebos,
    })
}

/// The terms of the switchers in and of the switchers out.
fn directions(
    panel: &Panel,
    controls: Option<&Controls>,
    options: &Dcdh,
    k: &Counts,
) -> (Option<DirectionTerms>, Option<DirectionTerms>) {
    let (run_in, run_out) = match options.switchers {
        DcdhSwitchers::Both => (true, true),
        DcdhSwitchers::In => (true, false),
        DcdhSwitchers::Out => (false, true),
    };
    let pass = |ss: Option<usize>, ss_pl: Option<usize>| Options {
        only_never_switchers: options.only_never_switchers,
        normalized: options.normalized,
        same_switchers: ss,
        same_switchers_pl: ss_pl,
        less_conservative_se: options.less_conservative_se,
        trends_lin: options.trends_lin,
    };
    let (l, l_pl) = (k.l, k.l_pl);
    let run = |go: bool, inc: f64, lmax: usize, lpmax: usize| -> Option<DirectionTerms> {
        if !go || lmax == 0 {
            return None;
        }
        if !options.trends_lin {
            let ss = options.same_switchers.then_some(l);
            let ss_pl = (options.same_switchers_pl && l_pl > 0).then_some(l_pl);
            return Some(direction(
                panel,
                controls,
                inc,
                lmax.min(l),
                l_pl.min(lpmax),
                &pass(ss, ss_pl),
            ));
        }
        // `trends_lin`: effect `i` comes from a pass with `i` effects over the
        // switchers that allow all of them, placebo `i` from a pass with `i`
        // effects and `i` placebos over those that allow all of both. The
        // passes are independent and run in parallel, kept in their order.
        let (effects, placebos) = rayon::join(
            || {
                (1..=lmax.min(l))
                    .into_par_iter()
                    .map(|i| {
                        let mut d = direction(panel, controls, inc, i, 0, &pass(Some(i), None));
                        d.effects.pop().expect("effect i")
                    })
                    .collect::<Vec<_>>()
            },
            || {
                (1..=lpmax.min(l_pl))
                    .into_par_iter()
                    .map(|i| {
                        let mut d = direction(panel, controls, inc, i, i, &pass(Some(i), Some(i)));
                        d.placebos.pop().expect("placebo i")
                    })
                    .collect::<Vec<_>>()
            },
        );
        Some(DirectionTerms {
            effects,
            placebos,
            sum_n: 0.0,
            ate_u: Vec::new(),
            ate_u_var: Vec::new(),
            ate_den: f64::NAN,
            delta_d_g: Vec::new(),
        })
    };
    // The two directions are independent.
    rayon::join(
        || run(run_in, 1.0, k.in_effects, k.in_placebos),
        || run(run_out, 0.0, k.out_effects, k.out_placebos),
    )
}

/// An estimate with its cluster sums, its influence function over the
/// counted units and its cell counts.
type Finished = (DcdhTerm, Option<Vec<f64>>, Option<Vec<f64>>, Vec<f64>);

/// The results from the terms of the two directions.
#[expect(
    clippy::too_many_lines,
    reason = "the results block of did_multiplegt_main, in its order"
)]
fn assemble(
    data: &SwitchingPanel<'_>,
    panel: &Panel,
    options: &Dcdh,
    k: &Counts,
    inn: Option<&DirectionTerms>,
    out: Option<&DirectionTerms>,
) -> Result<DcdhFit, Error> {
    let gn = panel.n_grid_groups();
    let (l, l_pl) = (k.l, k.l_pl);
    let z = z_of(options.level);
    // Each estimate with its cluster sums and its influence function over
    // the counted units, both `None` without a standard error.
    let finish = |c: Combined, period: i64| -> Finished {
        let sums = c.psi.as_ref().map(|p| cluster_sums(panel, p));
        let se = sums.as_ref().map(|s| sum_sq(s).sqrt());
        let n_cells = c.count.iter().filter(|&&v| v > 0.0).count();
        let n_cells_weighted = epistat_stats::sum::lanes::sum(&c.count);
        let estimate = c.estimate.map(|e| normal_estimate(e, se, z, options.level));
        let defined = estimate.is_some_and(|e| e.se.is_some());
        let influence = c.psi.as_ref().filter(|_| defined).map(|p| expand(panel, p));
        (
            DcdhTerm {
                relative_period: period,
                estimate,
                n_cells,
                n_switchers: c.n_switchers_dw,
                n_cells_weighted,
                n_switchers_weighted: c.n_switchers,
            },
            c.estimate.and(sums),
            influence,
            c.count,
        )
    };

    let mut effects = Vec::with_capacity(l);
    let mut effect_sums = Vec::with_capacity(l);
    let mut influences = Vec::with_capacity(l + l_pl + 1);
    let mut normalization = Vec::new();
    let mut max_count = vec![0.0; gn * panel.nt];
    let mut switchers_total = (0.0, 0.0);
    for i in 0..l {
        let c = combine(
            panel,
            inn.and_then(|d| d.effects.get(i)),
            out.and_then(|d| d.effects.get(i)),
            options,
        );
        if options.normalized {
            normalization.push(c.delta);
        }
        switchers_total.0 += c.n_switchers_dw;
        switchers_total.1 += c.n_switchers;
        let (e, s, psi, count) = finish(c, i64::try_from(i + 1).expect("index"));
        for (m, v) in max_count.iter_mut().zip(&count) {
            if *v > *m {
                *m = *v;
            }
        }
        effects.push(e);
        effect_sums.push(s);
        influences.push(psi);
    }
    let mut placebos = Vec::with_capacity(l_pl);
    let mut placebo_sums = Vec::with_capacity(l_pl);
    let mut placebo_normalization = Vec::new();
    for i in 0..l_pl {
        let c = combine(
            panel,
            inn.and_then(|d| d.placebos.get(i)),
            out.and_then(|d| d.placebos.get(i)),
            options,
        );
        if options.normalized {
            placebo_normalization.push(c.delta);
        }
        let (e, s, psi, _) = finish(c, -i64::try_from(i + 1).expect("index"));
        placebos.push(e);
        placebo_sums.push(s);
        influences.push(psi);
    }

    // The average total effect.
    let (sp, sm) = (side(inn), side(out));
    let w_plus = match options.switchers {
        DcdhSwitchers::In => 1.0,
        DcdhSwitchers::Out => 0.0,
        DcdhSwitchers::Both => {
            let a = sp.map_or(0.0, |s| s.0 * s.1);
            let b = sm.map_or(0.0, |s| s.0 * s.1);
            a / (a + b)
        }
    };
    let mut total = 0.0;
    let mut psi = vec![0.0; gn];
    for g in 0..gn {
        let up = sp.map_or(0.0, |s| s.2[g]);
        let um = sm.map_or(0.0, |s| -s.2[g]);
        total += w_plus * up + (1.0 - w_plus) * um;
        let vp = sp.map_or(0.0, |s| s.3[g]);
        let vm = sm.map_or(0.0, |s| -s.3[g]);
        psi[g] = w_plus * vp + (1.0 - w_plus) * vm;
    }
    let ate = total / panel.n_groups;
    let ate_ok = estimable(
        options.switchers,
        sp.map_or(0.0, |s| s.1),
        sm.map_or(0.0, |s| s.1),
    ) && ate.is_finite();
    let (average_total_effect, _, ate_psi, _) = finish(
        Combined {
            estimate: (ate.is_finite() && !options.trends_lin).then_some(ate),
            psi: (ate_ok && !options.trends_lin).then_some(psi),
            n_switchers: switchers_total.1,
            n_switchers_dw: switchers_total.0,
            count: max_count,
            delta: None,
        },
        0,
    );
    influences.push(ate_psi);

    // Tests.
    let est = |v: &[DcdhTerm]| {
        v.iter()
            .map(|e| e.estimate.map(|e| e.estimate))
            .collect::<Vec<_>>()
    };
    let deltas_ok = !options.normalized
        || normalization
            .iter()
            .all(|d| d.is_some_and(|d| d != 0.0 && d.is_finite()));
    let p_joint_effects = if deltas_ok {
        joint_test(&est(&effects), &effect_sums)
    } else {
        None
    };
    let p_joint_placebos = joint_test(&est(&placebos), &placebo_sums);
    let p_equal_effects = match options.effects_equal {
        DcdhEffectsEqual::None => None,
        DcdhEffectsEqual::All => equality_test(&est(&effects), &effect_sums),
        DcdhEffectsEqual::Range { first, last } => {
            let last = last.min(l);
            if first > last {
                None
            } else {
                equality_test(
                    &est(&effects)[first - 1..last],
                    &effect_sums[first - 1..last],
                )
            }
        }
    };

    let all_sums: Vec<&Option<Vec<f64>>> = effect_sums.iter().chain(&placebo_sums).collect();
    let k = all_sums.len();
    let mut covariance = vec![None; k * k];
    for (a, sa) in all_sums.iter().enumerate() {
        for (b, sb) in all_sums.iter().enumerate() {
            if let (Some(x), Some(y)) = (sa, sb) {
                covariance[a * k + b] = Some(dot(x, y)).filter(|v| v.is_finite());
            }
        }
    }

    let delta_d_avg_total = if options.trends_lin {
        None
    } else {
        delta_d_avg(panel, inn, out, l)
    };
    let normalized_weights = if options.normalized {
        lag_weights(panel, inn, out, &normalization, &effects)
    } else {
        Vec::new()
    };
    let average_time_periods = options
        .average_time_periods
        .then(|| time_periods(panel, l, options));
    let units: Vec<u32> = panel
        .counted_ids
        .iter()
        .map(|&g| u32::try_from(g).expect("a unit code"))
        .collect();
    let columns: Vec<Vec<f64>> = influences.into_iter().flatten().collect();
    let influence = if columns.is_empty() {
        None
    } else {
        let n_columns = columns.len();
        Some(Influence::from_values(
            columns.concat(),
            Keys::Units(units.clone()),
            n_columns,
            InfluenceScale::PerUnit,
            ClusterRule::NoSmallSample,
        )?)
    };

    Ok(DcdhFit {
        level: options.level,
        diagnostics: Diagnostics::new(Acceptances::none()),
        effects,
        placebos,
        average_total_effect,
        p_joint_effects,
        p_joint_placebos,
        p_equal_effects,
        covariance: Covariance::new(k, covariance)?,
        normalization,
        placebo_normalization,
        delta_d_avg_total,
        normalized_weights,
        average_time_periods,
        n_units: units.len(),
        clusters: counted_clusters(data, &units),
        units,
        influence,
        bootstrap: None,
    })
}

/// The cluster code of each of `units`, when the panel is clustered.
fn counted_clusters(data: &SwitchingPanel<'_>, units: &[u32]) -> Option<Vec<u32>> {
    let clusters = data.clusters()?;
    let unit = data.unit();
    units
        .iter()
        .map(|u| {
            let row = unit.partition_point(|v| v < u);
            clusters.get(row).copied()
        })
        .collect()
}

/// A per-grid-group vector over all counted groups, 0 for a group without
/// rows in the grid.
fn expand(panel: &Panel, psi: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; panel.counted_ids.len()];
    let mut j = 0;
    for (g, id) in panel.group_ids.iter().enumerate() {
        while panel.counted_ids[j] != *id {
            j += 1;
        }
        out[j] = psi[g];
    }
    out
}

/// The package's average of the total effect's horizons: over the
/// switchers' cells $F_g - 1 + j$ of effects $j = 1, \dots, L$,
///
/// $$
/// \frac{\sum_{(g,j)} \delta_{g,j} \thinspace \bigl( \min(L, T_g - F_g + 1) - j + 1 \bigr)}{\sum_{(g,j)} \delta_{g,j}},
/// \qquad \delta_{g,j} = (2 S_g - 1)(D_{g,F_g-1+j} - D_{g,1}),
/// $$
///
/// unweighted by the cells' weights, a cell with a zero or missing change
/// left out.
#[expect(
    clippy::needless_range_loop,
    reason = "a cell's index also gives its group"
)]
fn delta_d_avg(
    panel: &Panel,
    inn: Option<&DirectionTerms>,
    out: Option<&DirectionTerms>,
    l: usize,
) -> Option<f64> {
    let nt = panel.nt;
    let cells = panel.n_grid_groups() * nt;
    let lf = l as f64;
    let mut tag = vec![0_usize; cells];
    for d in [inn, out].into_iter().flatten() {
        for (j, e) in d.effects.iter().enumerate() {
            for c in 0..cells {
                if e.dist[c] == 1.0 {
                    tag[c] = j + 1;
                }
            }
        }
    }
    let value = |d: Option<&DirectionTerms>, j: usize, c: usize| {
        d.and_then(|d| d.effects.get(j))
            .filter(|e| e.n != 0.0)
            .map_or(0.0, |_| d.expect("present").delta_d_g[j][c])
    };
    let (mut num, mut den) = (0.0, 0.0);
    for c in 0..cells {
        if tag[c] == 0 {
            continue;
        }
        let j = tag[c] - 1;
        let plus = value(inn, j, c);
        let minus = value(out, j, c);
        let temp = if plus.is_nan() {
            f64::NAN
        } else if plus != 0.0 {
            plus
        } else {
            minus
        };
        if temp.is_nan() || temp == 0.0 {
            continue;
        }
        let g = c / nt;
        let m = lf.min((panel.t_g[g] - panel.f_g[g] + 1) as f64);
        num += temp * (m - (tag[c] as f64 - 1.0));
        den += temp;
    }
    let v = num / den;
    (!v.is_nan()).then_some(v)
}

impl Estimator for Dcdh {
    type Fit = DcdhFit;
    type Error = Error;

    fn fit(&self, data: &Table<'_>) -> Result<DcdhFit, FitError<DcdhFit, Error>> {
        Self::fit(self, data)
    }

    /// The fit with row `i` of `data` counted `counts[i]` times. The counts
    /// must be the same on every row of a unit, and each copy of a unit is
    /// a unit of its own in the same cluster.
    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> Result<DcdhFit, FitError<DcdhFit, Error>> {
        let bound = BoundSwitching::read_resampled(&self.roles(), data, counts)?;
        bound.dropped.record(self.fit_data(&bound.view()?))
    }
}
