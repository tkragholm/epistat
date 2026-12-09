//! Cox regression: the partial likelihood fit, its tests, residuals and
//! predictions, as `survival::coxph` and its methods.
//!
//! [`Cox::fit`](crate::cox::Cox::fit) reads a table, and
//! [`Cox::fit_data`](crate::cox::Cox::fit_data) fits a design matrix on a
//! [`SurvData`](crate::engine::SurvData). Both fit with Breslow, Efron or
//! exact ties, delayed entry, strata, case weights, offsets and a
//! cluster-robust variance, following `coxph` in its iteration. The fit is
//! documented in the [`design`] module. [`residuals`](mod@residuals) and
//! [`zph`](mod@zph) give `residuals.coxph` and `cox.zph`, [`predict`](mod@predict)
//! gives `basehaz`, `predict.coxph` and `survfit.coxph`, and [`tt`] fits
//! time-transform covariates as `coxph(tt =)`.

// Rows, levels and strata are counted in `u32`; the entry point refuses more
// rows than that.
#![expect(
    clippy::cast_possible_truncation,
    reason = "the entry point checks that the row count fits in u32"
)]

pub mod anova;
pub mod design;
pub(crate) mod fitted;
pub(crate) mod moments;
pub mod predict;
pub mod residuals;
pub(crate) mod sweep;
mod table;
pub mod tt;
pub mod zph;
pub use anova::{AnovaRow, AnovaTable};
#[allow(unused_imports)]
pub(crate) use anova::{anova, anova_terms};
pub(crate) use design::fit;
#[allow(unused_imports)]
pub(crate) use design::score_residuals;
pub use design::{Cox, CoxModelFit, CoxTests};
pub use fitted::CoxModel;
#[allow(unused_imports)]
pub(crate) use predict::predict_expected_martingale;
pub use predict::{
    BaselineHazard, Centring, ConfType, CoxHazardType, CoxPredictType, CoxPrediction, CoxVariance,
    CurveTimes, CurveType, PathCurve, PathCurves, PredictReference, RowCurve, StratumBaseline,
    SurvCurves, TermsPrediction,
};
#[allow(unused_imports)]
pub(crate) use predict::{
    BaselineOptions, CoxPredictOptions, CoxSurvfitOptions, FittedModel, NewData, basehaz, predict,
    predict_terms, reference_means, reference_offset, survfit,
};
#[allow(unused_imports)]
pub(crate) use predict::{PathData, survfit_paths};
pub use residuals::{Collapse, CoxResidualKind, CoxResiduals};
#[allow(unused_imports)]
pub(crate) use residuals::{ResidualOptions, residuals};
pub use tt::{CoxTtFit, RiskSetTransform, TimeTransform, TtColumn};
#[allow(unused_imports)]
pub(crate) use tt::{TtOptions, fit_tt};
pub use zph::{CoxZph, ZphTransform};
#[allow(unused_imports)]
pub(crate) use zph::{ZphOptions, zph};

/// How events that share a time are placed in the partial likelihood, R's
/// `ties`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum CoxTies {
    /// Every event at a time has the whole risk set as its denominator.
    Breslow,
    /// Efron's approximation, with the weights of tied events averaged as in
    /// `survival::coxph`: the $k$-th of $d$ tied events has the risk set less
    /// $k / d$ of the weight of the tied events.
    Efron,
    /// The exact partial likelihood, the discrete-time conditional logistic
    /// likelihood: the $d$ tied events at a time are one of the equally
    /// likely sets of $d$ rows from the risk set, each weighted by the product
    /// of its risk scores. It is available in [`Cox::fit`](crate::cox::Cox::fit) only, for case weights
    /// of 1, without clusters, and without score residuals, as in `coxph`.
    /// The cost at a time with $d$ tied events among $n$ at risk is
    /// proportional to $d n$ times the square of the number of covariates.
    Exact,
}

/// Whether a fit made from a table keeps the baseline hazard that a
/// prediction of the risk or survival at a horizon needs, the curve
/// `survfit` computes from a `coxph` fit.
///
/// [`Cox`] keeps it by default: it costs one pass over the fitted rows.
/// [`FineGray`](crate::fine_gray::FineGray) omits it by default: its
/// baseline subdistribution hazard is a second Cox pass over the rows of
/// `survival::finegray`, with the rows of the competing events summed per
/// covariate value. With a continuous covariate that is up to one row per
/// competing event and later censoring time, which grows with the square of
/// the data and outweighs the fit itself on large data.
///
/// A fit without its baseline still gives the coefficients, the linear
/// predictor and the relative hazard; only
/// [`Prediction::Risk`](epistat_core::Prediction::Risk) and
/// [`Prediction::Survival`](epistat_core::Prediction::Survival) are refused.
/// The fits of a resampling and a cause-specific Cox fit keep no baseline
/// whichever is chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum Baseline {
    /// The fit keeps its baseline hazard, so it predicts at a horizon. A fit
    /// whose baseline is undefined, as one without an estimate, keeps none;
    /// [`CoxModelFit::has_baseline`] says which.
    Keep,
    /// The fit keeps no baseline hazard and refuses a prediction at a
    /// horizon.
    None,
}
