//! The engine forms of [`predict`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// The options of [`SurvregFit::predict`].
#[derive(Debug, Clone, PartialEq)]
pub struct SurvregPredictOptions {
    /// What to predict.
    pub kind: SurvregPredictType,
    /// Whether to return standard errors, by the delta method from the
    /// variance of the fit. For a quantile with an estimated scale the
    /// variance of the log scale and its covariance with the coefficients
    /// enter.
    pub se: StandardErrors,
    /// The dense stratum code (see [`SurvData::stratum`]) of each row, which
    /// gives the scale of a quantile. Needed for a quantile when the fit has
    /// more than one stratum, and not read otherwise.
    pub strata: Option<Vec<u32>>,
    /// The offset of each row of the design, added to the linear predictor
    /// of a linear predictor, response or quantile. `None` is zero.
    /// `predict.survreg` leaves the offset of new data out of a quantile,
    /// which it includes for the fitted data; here it is included.
    pub offset: Option<Vec<f64>>,
    /// The covariance the standard errors use: the fit's robust one for
    /// [`Vcov::Robust`] and [`Vcov::Cluster`], as `predict.survreg` does
    /// for a fit with `robust = TRUE`, and the model-based one for
    /// [`Vcov::ModelBased`].
    pub vcov: Vcov,
}

impl Default for SurvregPredictOptions {
    /// The linear predictor without standard errors, as `predict.survreg`.
    fn default() -> Self {
        Self {
            kind: SurvregPredictType::default(),
            se: StandardErrors::None,
            strata: None,
            offset: None,
            vcov: Vcov::ModelBased,
        }
    }
}

/// The options of [`SurvregFit::dfbeta`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DfbetaOptions {
    /// Divide each column by the model-based standard error of its
    /// parameter: `type = "dfbetas"` instead of `"dfbeta"`.
    pub standardise: bool,
    /// Multiply each row by its case weight, `weighted` of `residuals.survreg`.
    pub weighted: bool,
    /// Sum the rows within groups, `collapse` of `residuals.survreg`: within
    /// the clusters or the ids of the data, and the result has one row per
    /// distinct code, in ascending order of the caller's code. To sum within
    /// other groups, give their codes as the cluster or the id column of the
    /// data.
    pub collapse: Collapse,
}
