//! The engine forms of [`absrisk`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// The options of [`CauseSpecificCox::fit`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CscOptions {
    /// How tied events enter the partial likelihood, and which baseline
    /// hazard follows. `Efron`, as in `coxph`, which `CSC` calls.
    pub ties: CoxTies,
    /// The rule that makes times equal when they differ by rounding error,
    /// as in [`Cox`].
    pub timefix: TimeFix,
    /// What the models are, `surv.type`. `Hazard`, as in `CSC`.
    pub surv_type: SurvType,
}

/// The options of [`CauseSpecificCox::predict`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RiskOptions {
    /// Whether the event-free survival is the product limit of one minus the
    /// hazard, as `product.limit` of `predict.CauseSpecificCox`, whose default
    /// this is, or the exponential of minus the cumulative hazard.
    pub product_limit: EventFree,
    /// Whether to give standard errors, `se`, from the influence functions of
    /// the models, see the module documentation.
    pub se: StandardErrors,
    /// How the standard error takes the derivative of the product limit.
    /// `Exact`, the derivative of the estimate. `InfluenceForm::Exponential`
    /// is riskRegression's, see the module documentation. It is not read
    /// without `product_limit` or `se`.
    pub influence: InfluenceForm,
    /// The scale of the confidence limits, which exist with `se`.
    pub limits: RiskLimits,
    /// The confidence level.
    pub level: Level,
}
