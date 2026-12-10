//! The engine forms of [`aipw`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// The models and the treatment of [`aipw_cox`].
#[derive(Debug, Clone, Copy)]
pub struct AipwSurvSpec<'a> {
    /// The treatment of each row.
    pub treatment: &'a [bool],
    /// The design the Cox model of the event is fitted on, with the treatment
    /// among its columns.
    pub outcome_x: MatRef<'a, f64>,
    /// The covariates of the event model with the treatment set to 0 and to 1.
    pub levels: [Counterfactual<'a>; 2],
    /// The design of the logistic model of the treatment, with an intercept.
    pub propensity_x: MatRef<'a, f64>,
    /// The model of the censoring hazard.
    pub censoring: AipwCensoring<'a>,
}

/// The options of [`aipw_cox`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AipwSurvOptions {
    /// The estimator.
    pub estimator: AipwEstimator,
    /// The ties of the Cox models.
    pub ties: CoxTies,
    /// The rule that makes times equal when they differ by rounding error.
    pub timefix: TimeFix,
    /// The confidence level of the limits.
    pub level: Level,
    /// Whether the weight of an event, $1 / G(T^-)$, takes the censoring survival
    /// of a Kaplan-Meier model as the product limit or, as `ate` of riskRegression
    /// does by default, as the exponential of minus the sum of the hazard
    /// increments. The integral of the augmentation always has the product limit
    /// in `ate`, and so here. Cox models of the censoring give the exponential of
    /// minus the cumulative hazard.
    pub product_limit: EventFree,
    /// The number of cells the censoring times are pooled into for the integral of
    /// the augmentation, `None` for the exact sum over every censoring time. See
    /// the module documentation.
    pub grid: Option<usize>,
    /// What is done to the propensities: [`PropensityRule::Truncate`] moves
    /// each into its limits, which changes the estimand. The default,
    /// [`PropensityRule::None`], leaves them as they are; trimming is not
    /// supported.
    pub propensity_rule: PropensityRule,
    /// Whether the standard errors add the estimation of the propensity and
    /// censoring models, for [`AipwEstimator::Iptw`] only. The default takes them
    /// as known.
    pub nuisance: Nuisance,
}

/// The risk by each time under each treatment from a Cox model of the event, a
/// logistic model of the treatment and a model of the censoring, by the
/// estimator in `opts`.
///
/// `data` has one row per person, with status 0 for censoring and 1 for the
/// event, and no entry times, case weights or strata. The models are fitted
/// inside: the Cox model of the event on `spec.outcome_x`, the logistic model on
/// `spec.propensity_x` and the censoring model of `spec.censoring`. A time after
/// the last exit has no risk.
///
/// # Errors
///
/// An input error for data that is not right-censored or has an entry time, a
/// case weight or strata, a status outside 0 and 1, columns of another length
/// than the data, times that are not finite, positive and increasing, a
/// treatment that is the same for every row, a model that has an aliased column
/// or does not converge, a propensity of exactly 0 or 1, a censoring survival of 0
/// before an event, censoring with `AipwCensoring::None`, truncation limits that
/// are not ordered probabilities.
pub fn aipw_cox(
    data: &SurvData<'_>,
    spec: &AipwSurvSpec<'_>,
    times: &[f64],
    opts: &AipwSurvOptions,
) -> Result<AipwSurv> {
    let model = Model::fit(data, spec, times, opts)?;
    model.estimate(opts, Route::ByCost)
}
