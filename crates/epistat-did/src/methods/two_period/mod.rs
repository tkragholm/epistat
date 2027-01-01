//! The two-period difference-in-differences estimators of `DRDID`.
//!
//! The specification [`TwoPeriod`] fits a table in long form, or a
//! [`TwoPeriodData`], a panel of outcome changes or a repeated cross-section
//! of outcomes, and returns a [`TwoPeriodFit`]: the ATT as an [`Estimate`],
//! the counts of the arms and the influence function. The estimator is an
//! option:
//!
//! | [`TwoPeriodEstimator`] | panel | repeated cross-section |
//! |---|---|---|
//! | [`TwoPeriodEstimator::Improved`], the default | `drdid_imp_panel` | `drdid_imp_rc` |
//! | [`TwoPeriodEstimator::DoublyRobust`] | `drdid_panel` | `drdid_rc` |
//! | [`TwoPeriodEstimator::TraditionalDoublyRobust`] | refused | `drdid_rc1` |
//! | [`TwoPeriodEstimator::InverseProbabilityWeighting`] | `std_ipw_did_panel` | `std_ipw_did_rc` |
//! | [`TwoPeriodEstimator::OutcomeRegression`] | `reg_did_panel` | `reg_did_rc` |
//!
//! The covariates are given without an intercept and every estimator adds it
//! as the first column of its design. The nuisance models of the panel
//! doubly robust estimator are public in [`engine::nuisance`](crate::engine::nuisance).
//!
//! # Algorithm
//!
//! The estimand is the average effect on the treated in the post period,
//! $\text{ATT} = \mathbb{E}[Y_1(1) - Y_1(0) \mid D = 1]$, identified under
//! parallel trends conditional on the covariates \[1\]. With $D$ the
//! treatment indicator, $X$ the design row with its intercept, $v$ the prior
//! weights scaled to mean one, $\hat p(X)$ the logistic propensity score
//! fitted by maximum likelihood with the prior weights, and $\hat m(X)$ the
//! weighted least-squares regression of the outcome change $\Delta Y$ on $X$
//! among the comparators, the panel doubly robust ATT of Sant'Anna and
//! Zhao \[1\] is
//!
//! $$
//! \widehat{\text{ATT}} = \frac{\sum_i w_{1,i} \lbrace \Delta Y_i - \hat m(X_i) \rbrace}{\sum_i w_{1,i}} -
//!   \frac{\sum_i w_{0,i} \lbrace \Delta Y_i - \hat m(X_i) \rbrace}{\sum_i w_{0,i}},
//! $$
//!
//! with $w_{1,i} = v_i D_i$ and
//! $w_{0,i} = t_i v_i \hat p(X_i) (1 - D_i) / \lbrace 1 - \hat p(X_i) \rbrace$,
//! where the trim indicator $t_i$ is zero for comparators with
//! $\hat p \ge 0.995$, as `DRDID`'s default `trim.level`. The improved
//! estimators replace the maximum-likelihood score by the calibrated score of
//! Sant'Anna and Zhao and weight the outcome regression by the odds of the
//! score; on a repeated cross-section the outcome is regressed by arm and
//! period. Inverse probability weighting drops $\hat m$, and outcome
//! regression drops the weights $w_0$. The design is pruned to the columns
//! each fit can identify: a column constant within an arm, or a combination
//! of the columns before it, is dropped and counted in
//! [`TwoPeriodFit::columns_dropped`].
//!
//! # Propensity scores that do not converge
//!
//! The propensity score is fitted by the iterations of R's `glm`, full Newton
//! steps. When the covariates separate the arms, or nearly do, a step can
//! overshoot to a fit whose values are all 0 or 1, some of them on the wrong
//! side. `glm` calls it converged, because its deviance no longer changes,
//! and the standard error formed from it can be of any size. A score that is
//! not at the maximum of its likelihood, by its score equations, or that has
//! not converged within [`NuisanceOptions::max_iterations`], is refused with
//! [`Error::PropensityFit`]. Here the estimators differ from `DRDID`, whose
//! logit (`fastglm`) halves a step that raises the deviance, follows the
//! likelihood of separated arms to its limit and gives an estimate, and
//! which only warns when the iterations run out. `did::att_gt` sets such a
//! cell to NA by its overlap check, which
//! [`att_gt`](crate::att_gt::PoorOverlap) applies by
//! default. A separated score that does reach its limit is estimated here as
//! in `DRDID`.
//!
//! # Inference
//!
//! The influence function $\psi_i$ is on the per-unit scale of
//! [`Influence`], one value per row, and includes the estimation of the
//! nuisance models. The standard error is
//!
//! $$
//! \widehat{\mathrm{se}} = \frac{1}{n} \sqrt{\sum_{i=1}^{n} (\psi_i - \bar\psi)^2},
//! $$
//!
//! `DRDID`'s `sd(psi) * sqrt(n - 1) / n`, and the interval is
//! $\widehat{\text{ATT}} \pm z \thinspace \widehat{\mathrm{se}}$ at
//! [`TwoPeriod::level`]; with [`TwoPeriod::bootstrap`] it is the percentile
//! interval of Rademacher multiplier draws of $\psi$, `DRDID`'s
//! `boot = TRUE` with `boot.type = "multiplier"`. The improved estimators
//! always give the normal interval, where `DRDID` forms
//! $\widehat{\text{ATT}} \pm 1.96 \thinspace \widehat{\mathrm{se}}$ at 95%
//! only. With clusters in the data the standard error is
//! $\sqrt{\sum_c s_c^2}$, with $s_c = n^{-1} \sum_{i \in c} (\psi_i - \bar\psi)$
//! the centred sum of cluster $c$, without the factor $G / (G - 1)$, as
//! `did` reports it with `clustervars`, and the interval is the normal one.
//! Sums run in a fixed order, so the results do not depend on the number of
//! threads.
//!
//! # References
//!
//! 1. Sant'Anna PHC, Zhao J. Doubly robust difference-in-differences
//!    estimators. J Econom 2020;219(1):101-22.
//!    doi:10.1016/j.jeconom.2020.06.003
//!
//! The R reference is `DRDID` 1.2.2.

pub(crate) mod data;
pub(crate) mod nuisance;
mod two_by_two;

pub use two_by_two::{TwoByTwo, TwoByTwoFit};

pub(crate) use data::{Design, TwoPeriodData};

use epistat_core::{
    Acceptances, CaseWeights, CodeOrder, Diagnostics, FitError, Missing, Table, WeightKind, Weights,
};
use epistat_core::{
    Bootstrap, Estimate, FitPolicy, InputError, Level, OpenProbability, PropensityRule, check,
};
use epistat_inference::{ClusterRule, Clusters, Influence, InfluenceScale, Keys};
use epistat_linalg::design::Terms;

use crate::error::Error;
use crate::inference::did_clusters::standard_error;
use crate::inference::{estimate_from, normal_interval};
use crate::methods::bind::{Arms, BoundTwoPeriods, TwoPeriodRoles, required};
use crate::methods::drdid;
use crate::types::{
    DrDidConfig, DrDidError, DrDidEstimate, DrDidObservation, DrDidRepeatedObservation,
    RowCovariates,
};

/// The two-period estimator, `DRDID`'s estimator functions.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum TwoPeriodEstimator {
    /// The improved, locally efficient doubly robust estimator with the
    /// calibrated propensity score, `drdid_imp_panel` and `drdid_imp_rc`,
    /// `DRDID::drdid`'s default `estMethod = "imp"`.
    #[default]
    Improved,
    /// The doubly robust estimator with the maximum-likelihood propensity
    /// score, `drdid_panel` on a panel and the locally efficient `drdid_rc`
    /// on a repeated cross-section, `estMethod = "trad"` and `did`'s `"dr"`.
    DoublyRobust,
    /// The traditional doubly robust repeated cross-section estimator,
    /// `drdid_rc1`, which is not locally efficient. Refused on a panel.
    TraditionalDoublyRobust,
    /// Inverse probability weighting with normalised weights,
    /// `std_ipw_did_panel` and `std_ipw_did_rc`.
    InverseProbabilityWeighting,
    /// Outcome regression, `reg_did_panel` and `reg_did_rc`.
    OutcomeRegression,
}

/// Calls `f` with the [`TwoPeriodData`] of a bound sample.
fn with_data<R>(
    bound: &BoundTwoPeriods,
    f: impl FnOnce(&TwoPeriodData<'_>) -> R,
) -> Result<R, Error> {
    let treated = bound.treated();
    let changes;
    let outcome: Vec<f64>;
    let mut builder = match &bound.post {
        None => {
            changes = bound.changes();
            TwoPeriodData::panel(&treated, &changes)
        }
        Some(post) => {
            outcome = bound.pre.iter().map(|y| y.unwrap_or(f64::NAN)).collect();
            TwoPeriodData::repeated_cross_section(&treated, post, &outcome)
        }
    };
    if let Some(weights) = &bound.weights {
        builder = builder.weights(CaseWeights::new(weights).map_err(Error::from)?);
    }
    if let Some(x) = &bound.covariates {
        builder = builder.covariates(x.as_ref());
    }
    if let Some(clusters) = &bound.clusters {
        builder = builder.cluster(clusters);
    }
    Ok(f(&builder.build()?))
}

/// The default treatment of extreme propensity scores: truncation at
/// $[10^{-6}, 1 - 10^{-6}]$.
fn default_rule() -> PropensityRule {
    PropensityRule::truncate_symmetric(OpenProbability::new(1e-6).expect("1e-6 lies in (0, 1)"))
}

/// The lower bound of a symmetric truncation below one half, the clip of
/// the estimators.
fn clip(rule: PropensityRule) -> Result<f64, Error> {
    match rule {
        PropensityRule::Truncate { lower, upper } => {
            let (lower, upper) = (lower.value(), upper.value());
            if !(lower < 0.5 && upper > 0.5) {
                return Err(domain(
                    "propensity truncation",
                    lower,
                    "lower < 0.5 < upper",
                ));
            }
            if upper.to_bits() != (1.0 - lower).to_bits() {
                return Err(Error::Unsupported {
                    what: "propensity truncation bounds that are not [b, 1 - b]",
                });
            }
            Ok(lower)
        }
        PropensityRule::None => Err(Error::Unsupported {
            what: "propensity scores without truncation; their odds can be infinite",
        }),
        PropensityRule::Trim { .. } => Err(Error::Unsupported {
            what: "propensity trimming in the difference-in-differences estimators",
        }),
    }
}

epistat_core::spec! {
    /// The nuisance models of the two-period estimators: the treatment of
    /// extreme propensity scores, the ridge of the outcome regressions and
    /// the iterations of the propensity fit. What the propensity fits
    /// accept is the `nuisance_policy` of each estimator's specification.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct NuisanceOptions {
        optional {
            /// What is done with extreme propensity scores; truncation at
            /// $[10^{-6}, 1 - 10^{-6}]$ by default.
            ///
            /// The estimators of this crate truncate, with bounds symmetric
            /// about one half: the doubly robust and weighting estimators
            /// cap the comparison odds $p / (1 - p)$ at $p = \text{upper}$,
            /// and the traditional repeated cross-section and
            /// compositional-change estimators clip each score to
            /// $[\text{lower}, \text{upper}]$. They refuse
            /// [`PropensityRule::None`], whose odds can be infinite,
            /// [`PropensityRule::Trim`], and bounds that are not symmetric,
            /// with [`Error::Unsupported`]. The comparators that `DRDID`
            /// trims at a score of 0.995 are trimmed whatever the rule.
            propensity_rule / get_propensity_rule: PropensityRule = default_rule(), r _;
            /// Ridge penalty on the diagonal of the outcome regressions'
            /// normal equations, finite and not negative. The default is
            /// 1e-8.
            ridge / get_ridge: f64 = 1e-8, r _;
            /// Iterations of the propensity fit, at least 1. `glm`'s `maxit`
            /// is 25; the default of 200 lets a fit near separation finish.
            /// The estimators refuse a score that has not converged by then
            /// unless the nuisance policy accepts it.
            max_iterations / get_max_iterations: usize = 200, r "maxit";
            /// Convergence tolerance of the propensity fit, positive. The
            /// default is 1e-8, `glm`'s.
            tolerance / get_tolerance: f64 = 1e-8, r "epsilon";
            /// How the traditional repeated cross-section doubly robust
            /// estimator, and the efficient ATT(g,t) estimator on a repeated
            /// cross-section, which uses it, compute; by default as
            /// `DRDID::drdid_rc1`. The other estimators ignore it.
            repeated_cross_section / get_repeated_cross_section: RepeatedCrossSection =
                RepeatedCrossSection::DrdidRc1, r _;
        }
    }
}

/// The computation of the traditional repeated cross-section doubly robust
/// estimator.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum RepeatedCrossSection {
    /// `DRDID::drdid_rc1`: the propensity score fitted with the sampling
    /// weights, comparators with a score of 0.995 or more trimmed, and an
    /// influence function with the estimation of the propensity score and
    /// both outcome regressions.
    #[default]
    DrdidRc1,
    /// As `epistat-did` 0.1 and `did_methods` 0.2, for reproducing results
    /// made with them: the propensity score fitted without the sampling
    /// weights and clipped, no trimming, and an influence function of the
    /// cell means alone.
    Legacy,
}

impl Default for NuisanceOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl NuisanceOptions {
    /// The options as an error when one is outside its domain.
    pub(crate) fn validate(&self) -> Result<(), Error> {
        clip(self.propensity_rule)?;
        if !(self.ridge.is_finite() && self.ridge >= 0.0) {
            return Err(domain("ridge", self.ridge, "[0, inf)"));
        }
        if self.max_iterations == 0 {
            return Err(domain("max_iterations", 0.0, "[1, inf)"));
        }
        if !(self.tolerance.is_finite() && self.tolerance > 0.0) {
            return Err(domain("tolerance", self.tolerance, "(0, inf)"));
        }
        Ok(())
    }

    /// The internal configuration of the estimators at `level`, with
    /// `bootstrap` for their intervals and `policy` for the propensity fits.
    pub(crate) fn config(
        &self,
        level: Level,
        bootstrap: Option<Bootstrap>,
        policy: FitPolicy,
    ) -> Result<DrDidConfig, Error> {
        let (replicates, seed) = bootstrap.map_or((0, 0), |bootstrap| {
            (bootstrap.replicates, bootstrap.seed.value())
        });
        Ok(DrDidConfig {
            confidence_level: level.confidence_value(),
            propensity_clip: clip(self.propensity_rule)?,
            ridge: self.ridge,
            max_iter: self.max_iterations,
            tol: self.tolerance,
            bootstrap_reps: replicates,
            bootstrap_seed: seed,
            legacy_repeated_cross_section: self.repeated_cross_section
                == RepeatedCrossSection::Legacy,
            nuisance: policy,
        })
    }
}

pub(crate) fn domain(what: &'static str, value: f64, domain: &'static str) -> Error {
    InputError::Domain {
        what,
        value,
        domain,
        row: None,
    }
    .into()
}

epistat_core::spec! {
    /// The two-period ATT of `DRDID::drdid`, with its defaults except that
    /// a propensity fit that separates the arms or does not converge is
    /// refused unless the nuisance policy accepts it.
    ///
    /// [`fit`](Self::fit) reads a table in long form, one row per unit and
    /// period, as `drdid` does: the period, with exactly two distinct
    /// values, the later the post-treatment period; whether the row's unit
    /// is treated; the outcome; and optionally covariates, weights and
    /// clusters. With a unit the rows are a panel: each unit has one row in
    /// each period, its treatment, weight and cluster are the same in both,
    /// and its covariates are read at the earlier period. Without a unit
    /// each row is its own observation, `panel = FALSE`. A panel may also be
    /// given as one row per unit with its change in outcome, set by
    /// [`change`](Self::change) in place of the id, period and outcome.
    /// [`fit_data`](Self::fit_data) takes a [`TwoPeriodData`] instead and
    /// ignores the roles.
    #[derive(Debug, Clone, PartialEq)]
    pub struct TwoPeriod {
        optional {
            /// The estimator.
            estimator / get_estimator: TwoPeriodEstimator = TwoPeriodEstimator::Improved, r "estMethod";
            /// The nuisance models.
            nuisance / get_nuisance: NuisanceOptions = NuisanceOptions::new(), r _;
            /// What the propensity fits accept: a design that separates the
            /// arms and a fit that has not converged. Strict, the default,
            /// refuses either with [`Error::Separation`] or
            /// [`Error::PropensityFit`].
            nuisance_policy / get_nuisance_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The confidence level of the interval. Every estimator's
            /// normal interval uses the normal quantile of this level;
            /// `DRDID`'s `drdid_imp_panel` and `drdid_imp_rc` form
            /// $\widehat{\text{ATT}} \pm 1.96 \thinspace \widehat{\mathrm{se}}$
            /// at 95% only.
            level / get_level: Level = Level::P95, r _;
            /// How the cluster labels are numbered.
            cluster_order / get_cluster_order: CodeOrder = CodeOrder::Natural, r _;
            /// What a null in a column a role reads does:
            /// [`Missing::Error`], the default, refuses it, and
            /// [`Missing::DropRows`] leaves the row out, and on a panel its
            /// unit, and counts the rows in the diagnostics.
            missing / get_missing: Missing = Missing::Error, r _;
        }
        maybe {
            /// The column of the unit; unset for repeated cross-sections.
            id / get_id: String as into, r "idname";
            /// The column of the period, with two distinct values.
            period / get_period: String as into, r "tname";
            /// The column of whether the row's unit is treated.
            treated / get_treated: String as into, r "dname";
            /// The column of the outcome.
            outcome / get_outcome: String as into, r "yname";
            /// The column of each unit's change in outcome from the earlier
            /// period to the later, for a panel given as one row per unit,
            /// the `y1 - y0` of `DRDID::drdid_panel`. With it the id, period
            /// and outcome are not set, and the treatment, weight, cluster
            /// and covariates are read from the unit's row.
            change / get_change: String as into, r _;
            /// The covariates, without the intercept, which the estimators
            /// add.
            terms / get_terms: Terms as into, r "xformla";
            /// The prior weights, `Weights::prior(column)`, positive;
            /// weights of another kind are refused.
            weights / get_weights: Weights, r "weightsname";
            /// The column of the clusters, which make the standard error
            /// that of `did` with `clustervars`.
            cluster / get_cluster: String as into, r _;
            /// A multiplier bootstrap for the interval, `boot = TRUE` with
            /// `boot.type = "multiplier"`: the percentile interval of
            /// Rademacher draws of the influence function, replicate `r`
            /// seeded with `replicate_seed(seed, r)`. Unset, the interval is
            /// normal. Not with clusters, and not used by the improved
            /// estimators.
            bootstrap / get_bootstrap: Bootstrap, r "boot";
        }
    }
}

/// A two-period ATT.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct TwoPeriodFit {
    estimator: TwoPeriodEstimator,
    estimate: Estimate,
    n_treated: usize,
    n_control: usize,
    total_weight: f64,
    columns_dropped: usize,
    influence: Influence,
    pub(crate) level: Level,
    pub(crate) diagnostics: Diagnostics,
}

impl TwoPeriodFit {
    /// The estimator that formed it.
    #[must_use]
    pub const fn estimator(&self) -> TwoPeriodEstimator {
        self.estimator
    }

    /// The ATT with its standard error, interval and normal p-value; a part
    /// that is not finite is `None`. The interval is at
    /// [`TwoPeriod::level`].
    #[must_use]
    pub const fn effect(&self) -> &Estimate {
        &self.estimate
    }

    /// Treated rows.
    #[must_use]
    pub const fn n_treated(&self) -> usize {
        self.n_treated
    }

    /// Comparison rows.
    #[must_use]
    pub const fn n_control(&self) -> usize {
        self.n_control
    }

    /// The sum of the prior weights.
    #[must_use]
    pub const fn total_weight(&self) -> f64 {
        self.total_weight
    }

    /// Design columns dropped because the fit's own rows could not identify
    /// them: constant within an arm, or a combination of the columns before
    /// them. Zero for a full-rank design.
    #[must_use]
    pub const fn columns_dropped(&self) -> usize {
        self.columns_dropped
    }

    /// The influence function, one value per row of the data (per unit of a
    /// panel read from a table, in the natural order of the unit labels),
    /// under [`ClusterRule::NoSmallSample`], the rule of `DRDID` and `did`.
    #[must_use]
    pub const fn influence(&self) -> &Influence {
        &self.influence
    }
}

impl TwoPeriod {
    /// The columns the roles name.
    fn roles(&self) -> Result<TwoPeriodRoles<'_>, Error> {
        if self.change.is_some()
            && (self.id.is_some() || self.period.is_some() || self.outcome.is_some())
        {
            return Err(Error::Unsupported {
                what: "a change column with id, period or outcome: the change is read from one \
                       row per unit, without the two periods",
            });
        }
        Ok(TwoPeriodRoles {
            method: "TwoPeriod",
            id: self.id.as_ref(),
            period: self.period.as_ref(),
            outcome: self.outcome.as_ref(),
            change: self.change.as_ref(),
            arms: Arms::Treated(required(self.treated.as_ref(), "treated")?),
            covariates: self.terms.as_ref(),
            weights: self.weights.as_ref(),
            weight_kind: WeightKind::Prior,
            cluster: self.cluster.as_ref(),
            cluster_order: self.cluster_order,
            missing_pre: false,
            missing: self.missing,
        })
    }

    /// The two-period ATT of the columns of `table` that the roles name.
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_did::two_period::{TwoPeriod, TwoPeriodEstimator};
    ///
    /// // Two periods of a repeated cross-section, the treated rising by 2 more.
    /// let table = Table::builder()
    ///     .col("treated", &[true, true, true, true, false, false, false, false][..])
    ///     .col("year", vec![1_i64, 1, 2, 2, 1, 1, 2, 2])
    ///     .col("y", vec![1.0, 1.2, 4.1, 3.9, 1.1, 0.9, 2.0, 2.1])
    ///     .build()?;
    /// let fit = TwoPeriod::new()
    ///     .estimator(TwoPeriodEstimator::OutcomeRegression)
    ///     .period("year")
    ///     .treated("treated")
    ///     .outcome("y")
    ///     .fit(&table)?;
    /// // The default ridge of 1e-8 moves it by about 5e-9.
    /// assert!((fit.effect().estimate - 1.85).abs() < 1e-6);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a role that is not
    /// set, a column that is missing, of the wrong kind or null, a period
    /// column without exactly two values, a repeated unit and period, or a
    /// treatment, weight or cluster that changes within a unit;
    /// [`Error::Unbalanced`] for a unit of a panel without both periods; and
    /// otherwise as [`fit_data`](Self::fit_data).
    pub fn fit(&self, table: &Table<'_>) -> Result<TwoPeriodFit, FitError<TwoPeriodFit, Error>> {
        let bound = BoundTwoPeriods::read(&self.roles()?, table)?;
        bound.dropped.record(self.fit_bound(&bound))
    }

    /// The two-period ATT of a bound sample.
    fn fit_bound(
        &self,
        bound: &BoundTwoPeriods,
    ) -> Result<TwoPeriodFit, FitError<TwoPeriodFit, Error>> {
        with_data(bound, |data| self.fit_data(data))?
    }

    /// The panel's two nuisance models of the columns of `table` that the
    /// roles name, fitted as the doubly robust estimators fit them: the
    /// propensity score of every unit and the outcome regression among the
    /// comparators, with the [`nuisance`](Self::nuisance) options and the
    /// [`nuisance_policy`](Self::nuisance_policy). The table is read as
    /// [`fit`](Self::fit) reads it; [`engine::nuisance`](crate::engine::nuisance)
    /// has the same fit on a [`TwoPeriodData`].
    ///
    /// # Errors
    ///
    /// As [`fit`](Self::fit) for the roles and columns, [`Error::Unsupported`]
    /// for a repeated cross-section, and otherwise as
    /// [`engine::nuisance::fit`](crate::engine::nuisance::fit).
    pub fn nuisance_fit(&self, table: &Table<'_>) -> Result<nuisance::NuisanceFit, Error> {
        let bound = BoundTwoPeriods::read(&self.roles()?, table)?;
        with_data(&bound, |data| {
            nuisance::fit(data, &self.nuisance, self.nuisance_policy)
        })?
    }

    /// The two-period ATT of `data`; the roles are not read.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with:
    ///
    /// - [`Error::Input`] for a nuisance option outside its domain, or a
    ///   bootstrap without replicates.
    /// - [`Error::Unsupported`] for the traditional doubly robust estimator
    ///   on a panel, a propensity rule other than a symmetric truncation,
    ///   and a bootstrap with clusters.
    /// - [`Error::NoTreated`] and [`Error::NoComparison`] for an arm without
    ///   rows, or one that the trim leaves without weight, and
    ///   [`Error::EmptyCell`] for a repeated cross-section without rows in
    ///   one arm and period.
    /// - [`Error::PropensityFit`] for a propensity score that is not at the
    ///   maximum of its likelihood and [`Error::Separation`] for a separated
    ///   one, unless the nuisance policy accepts them. A propensity model
    ///   whose iterations fail is [`Error::PropensityFit`] under any policy.
    /// - [`Error::Singular`] for a nuisance model whose linear system cannot
    ///   be solved.
    pub fn fit_data(
        &self,
        data: &TwoPeriodData<'_>,
    ) -> Result<TwoPeriodFit, FitError<TwoPeriodFit, Error>> {
        Ok(estimate(data, self)?)
    }

    /// The doubly robust estimator's design and propensity score of a panel,
    /// which [`fit_on`](Self::fit_on) takes for every outcome of the same
    /// rows. `None` when this estimator is another or `data` is no panel.
    pub(crate) fn panel_nuisance(
        &self,
        data: &TwoPeriodData<'_>,
    ) -> Result<Option<PanelNuisance>, Error> {
        if self.estimator != TwoPeriodEstimator::DoublyRobust
            || !matches!(data.design(), Design::Panel { .. })
        {
            return Ok(None);
        }
        self.nuisance.validate()?;
        let config = self
            .nuisance
            .config(self.level, self.bootstrap, self.nuisance_policy)?;
        let (design, feature_count) = data.design_flat();
        let design = drdid::panel::PanelDesign::new(
            data.treated(),
            &data.weight_column(),
            &design,
            feature_count,
        )?;
        let score = drdid::panel::PanelScore::new(&design, config)?;
        Ok(Some(PanelNuisance { design, score }))
    }

    /// [`fit_data`](Self::fit_data) with the nuisance models already fitted
    /// on the rows of `data`.
    pub(crate) fn fit_on(
        &self,
        data: &TwoPeriodData<'_>,
        nuisance: Option<&PanelNuisance>,
    ) -> Result<TwoPeriodFit, Error> {
        let (Some(nuisance), Design::Panel { change }) = (nuisance, data.design()) else {
            return estimate(data, self);
        };
        let config = self.checked_config(data)?;
        let fit = drdid::panel::estimate_on(&nuisance.design, &nuisance.score, change, config)?;
        finish(data, self, fit)
    }

    /// The settings of a fit of `data`, checked.
    fn checked_config(&self, data: &TwoPeriodData<'_>) -> Result<DrDidConfig, Error> {
        self.nuisance.validate()?;
        if let Some(bootstrap) = self.bootstrap {
            if bootstrap.replicates == 0 {
                return Err(domain("bootstrap replicates", 0.0, "[1, inf)"));
            }
            if data.clusters().is_some() {
                return Err(Error::Unsupported {
                    what: "a two-period bootstrap with clusters",
                });
            }
        }
        self.nuisance
            .config(self.level, self.bootstrap, self.nuisance_policy)
    }
}

/// The design and the propensity score of [`TwoPeriod::panel_nuisance`].
pub(crate) struct PanelNuisance {
    design: drdid::panel::PanelDesign,
    score: drdid::panel::PanelScore,
}

/// The two-period ATT of `data` under `spec`.
fn estimate(data: &TwoPeriodData<'_>, spec: &TwoPeriod) -> Result<TwoPeriodFit, Error> {
    let config = spec.checked_config(data)?;
    let fit = match data.design() {
        Design::Panel { change } => panel(data, change, spec.estimator, config)?,
        Design::RepeatedCrossSection { post, outcome } => {
            repeated(data, (post, outcome), spec.estimator, config)?
        }
    };
    finish(data, spec, fit)
}

fn panel(
    data: &TwoPeriodData<'_>,
    change: &[f64],
    estimator: TwoPeriodEstimator,
    config: DrDidConfig,
) -> Result<DrDidEstimate, Error> {
    let weights = data.weight_column();
    let (design, feature_count) = data.design_flat();
    let input = drdid::panel::PanelFlatInput {
        treated: data.treated(),
        delta_outcome: change,
        weight: &weights,
        design_matrix_flat: &design,
        feature_count,
    };
    let fit = match estimator {
        TwoPeriodEstimator::DoublyRobust => drdid::panel::estimate_drdid_panel_flat(input, config),
        TwoPeriodEstimator::InverseProbabilityWeighting => {
            drdid::ipw_or::estimate_ipw_did_panel_flat(input, config)
        }
        TwoPeriodEstimator::OutcomeRegression => {
            drdid::ipw_or::estimate_or_did_panel_flat(input, config)
        }
        TwoPeriodEstimator::Improved => {
            let rows: Vec<DrDidObservation> = (0..data.len())
                .map(|i| DrDidObservation {
                    treated: data.treated()[i],
                    delta_outcome: change[i],
                    weight: weights[i],
                    covariates: design[i * feature_count..(i + 1) * feature_count].to_vec(),
                })
                .collect();
            drdid::improved::estimate_drdid_improved_panel(&rows, config)
        }
        TwoPeriodEstimator::TraditionalDoublyRobust => {
            return Err(Error::Unsupported {
                what: "the traditional doubly robust estimator on a panel",
            });
        }
    };
    fit.map_err(Error::from)
}

fn repeated(
    data: &TwoPeriodData<'_>,
    (post, outcome): (&[bool], &[f64]),
    estimator: TwoPeriodEstimator,
    config: DrDidConfig,
) -> Result<DrDidEstimate, Error> {
    let rows = repeated_rows(data, post, outcome);
    let fit = match estimator {
        TwoPeriodEstimator::Improved => {
            drdid::improved::estimate_drdid_improved_repeated_cross_section(&rows, config)
        }
        TwoPeriodEstimator::DoublyRobust => {
            drdid::repeated_efficient::estimate_drdid_repeated_efficient(&rows, config)
        }
        TwoPeriodEstimator::TraditionalDoublyRobust => {
            drdid::repeated::estimate_drdid_repeated_cross_section(&rows, config)
        }
        TwoPeriodEstimator::InverseProbabilityWeighting => {
            drdid::ipw_or::estimate_ipw_did_repeated_cross_section(&rows, config)
        }
        TwoPeriodEstimator::OutcomeRegression => {
            drdid::ipw_or::estimate_or_did_repeated_cross_section(&rows, config)
        }
    };
    fit.map_err(Error::from)
}

/// The rows of a repeated cross-section in the estimators' internal form,
/// covariates without the intercept, which they prepend.
pub(crate) fn repeated_rows(
    data: &TwoPeriodData<'_>,
    post: &[bool],
    outcome: &[f64],
) -> Vec<DrDidRepeatedObservation> {
    let (values, width) = data.covariates_flat();
    (0..data.len())
        .zip(RowCovariates::rows(values, width))
        .map(|(i, covariates)| DrDidRepeatedObservation {
            treated: data.treated()[i],
            post_period: post[i],
            outcome: outcome[i],
            weight: data.weight(i),
            covariates,
        })
        .collect()
}

/// The influence function of `data`'s rows, one column.
pub(crate) fn row_influence(values: Vec<f64>) -> Result<Influence, Error> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(Error::NotFinite);
    }
    let units = (0..check::fits_u32("rows of a two-period sample", values.len())?).collect();
    Ok(Influence::from_values(
        values,
        Keys::Units(units),
        1,
        InfluenceScale::PerUnit,
        ClusterRule::NoSmallSample,
    )?)
}

/// The standard error and interval of an estimate from its influence
/// function, clustered when `data` has clusters, else as the estimator gave
/// them.
pub(crate) fn clustered(
    data: &TwoPeriodData<'_>,
    att: f64,
    se: f64,
    ci: (f64, f64),
    influence: &[f64],
    level: Level,
) -> (f64, (f64, f64)) {
    match data.clusters() {
        Some(codes) => {
            let se = standard_error(influence, &Clusters::from_codes(codes));
            (se, normal_interval(att, se, level.confidence_value()))
        }
        None => (se, ci),
    }
}

fn finish(
    data: &TwoPeriodData<'_>,
    spec: &TwoPeriod,
    fit: DrDidEstimate,
) -> Result<TwoPeriodFit, Error> {
    let level = spec.level;
    let (se, ci) = clustered(
        data,
        fit.att,
        fit.se,
        (fit.ci_low, fit.ci_high),
        &fit.influence_function,
        level,
    );
    Ok(TwoPeriodFit {
        level,
        diagnostics: Diagnostics::new(Acceptances::none().with_policy(spec.nuisance_policy)),
        estimator: spec.estimator,
        estimate: estimate_from(fit.att, se, ci, level),
        n_treated: fit.treated_n,
        n_control: fit.control_n,
        total_weight: fit.total_weight,
        columns_dropped: fit.design_columns_dropped,
        influence: row_influence(fit.influence_function)?,
    })
}

impl From<DrDidError> for Error {
    fn from(error: DrDidError) -> Self {
        match error {
            DrDidError::EmptyInput => InputError::Empty { what: "rows" }.into(),
            DrDidError::NoTreated => Self::NoTreated,
            DrDidError::NoControl => Self::NoComparison,
            DrDidError::MissingCell { cell } => {
                let (treated, post) = cell.flags();
                Self::EmptyCell { treated, post }
            }
            DrDidError::InvalidWeight { value } => domain("weights", value, "(0, inf)"),
            DrDidError::InvalidOutcome { .. } => InputError::NotFinite {
                what: "outcome",
                row: 0,
                column: None,
            }
            .into(),
            DrDidError::InvalidCovariate { .. } => InputError::NotFinite {
                what: "covariates",
                row: 0,
                column: None,
            }
            .into(),
            DrDidError::InconsistentCovariateCount { expected, actual } => InputError::Length {
                what: "covariates",
                expected,
                found: actual,
            }
            .into(),
            DrDidError::InvalidConfig(_) => Self::NotFinite,
            DrDidError::PropensityFit => Self::PropensityFit { fold: None },
            DrDidError::Separation => Self::Separation,
            DrDidError::SingularSystem => Self::Singular,
        }
    }
}

two_period_estimator!(TwoPeriod, TwoPeriodFit);
