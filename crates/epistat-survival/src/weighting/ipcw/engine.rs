//! The engine forms of [`ipcw`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// The model of the censoring hazard.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum CensoringModel<'a> {
    /// The Kaplan-Meier curve of censoring, by the strata of the data.
    KaplanMeier,
    /// A Cox model of the censoring hazard on the columns of `x`, one row per
    /// row of the data, stratified by the strata of the data.
    Cox {
        /// The design of the censoring model, which may change between rows of
        /// a subject.
        x: MatRef<'a, f64>,
    },
}

/// What [`fit`] does besides the data and the model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IpcwOptions {
    /// With [`Stabilisation::Marginal`], multiply by the Kaplan-Meier
    /// censoring survival of the stratum. The default is unstabilised
    /// weights.
    pub stabilisation: Stabilisation,
    /// The ties of the Cox model of censoring, `Efron` as in `coxph`.
    pub ties: CoxTies,
    /// The rule that makes times equal when they differ by rounding error,
    /// applied to the times before anything is estimated.
    pub timefix: TimeFix,
    /// What the Cox model of censoring accepts of its own fit:
    /// non-convergence and a monotone likelihood are refused unless
    /// accepted here.
    pub policy: FitPolicy,
}

/// The censoring weights of the rows of `data` from `model`.
///
/// # Errors
///
/// [`FitError::Refused`] with the weights when the Cox model of censoring
/// did not converge or its likelihood is monotone, unless the policy of
/// `opts` accepts it. [`FitError::Failed`] with an input error for
/// interval-censored data, for a design with another number of rows than the
/// data or a value that is not finite, when a subject has two last rows at
/// the same stop, and when the censoring survival is 0 before a row.
pub fn fit(
    data: &SurvData<'_>,
    model: CensoringModel<'_>,
    opts: &IpcwOptions,
) -> core::result::Result<IpcwWeights, FitError<IpcwWeights, Error>> {
    let (weights, _) = fit_parts(data, model, opts)?;
    let diagnostics = weights.diagnostics.clone();
    FitError::check_with(weights, crate::error::ORIGIN, &diagnostics)
}
