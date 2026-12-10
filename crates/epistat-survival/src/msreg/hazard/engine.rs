//! The engine forms of [`hazard`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// The options of [`MsModel::msfit`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MsFitOptions {
    /// The form of the baseline hazard at tied events. `None` follows the ties
    /// of the fit, as `survfit.coxph` does and `msfit` with it.
    pub hazard: Option<CoxHazardType>,
    /// The covariance of the coefficients the variances use. The model-based
    /// matrix by default, which is the one `mstate` takes since it refuses a
    /// cluster term.
    pub variance: CoxVariance,
    /// Whether to give the variances and covariances, `variance` of `msfit`.
    pub se: StandardErrors,
    /// The form of the variance of the cumulative hazards, `vartype` of
    /// `msfit`.
    pub vartype: MsVarType,
    /// An offset of the profile, added to the linear predictor of every
    /// transition, as the offset of `newdata`.
    pub offset: f64,
}
