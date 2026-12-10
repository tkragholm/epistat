//! The engine forms of [`residuals`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// What [`residuals`] takes besides the data, the design and the fit.
///
/// The kind has no default, so the options are made with [`new`](Self::new).
#[derive(Debug, Clone, PartialEq)]
pub struct ResidualOptions {
    /// Which residuals to compute.
    pub kind: CoxResidualKind,
    /// Multiply each residual by the case weight of its row. `None` takes the
    /// default of `residuals.coxph`: `true` for `dfbeta` and `dfbetas`, `false`
    /// for the other kinds.
    pub weighted: Option<bool>,
    /// The groups to sum the residuals over. The default is none.
    pub collapse: Collapse,
}

/// The residuals of a Cox fit.
///
/// `data` and `x` are those the fit was made with, and `fit` is its result,
/// which is checked: the fit records the data, the design and the options it
/// was made with, and the residuals use those options: the tie rule, the rule
/// for the times and the event code. The offset is that of the data. The residuals are those of the coefficients in
/// `fit`. See the module documentation for the kinds, `weighted` and
/// `collapse`.
///
/// # Errors
///
/// An input error when `data` or `x` are not those of the fit, for a fit
/// that keeps no record of its options, for a Fine-Gray fit, for the invalid
/// input of [`Cox::fit`](crate::cox::Cox::fit), for a fit
/// whose coefficients or covariance matrix do not have the shape of `x`, for a
/// fit without a coefficient, for ties other than Breslow and Efron, for
/// `collapse` of the Schoenfeld kinds, for `collapse` by cluster or id on data
/// without them, for codes of another length than the data, for `weighted` with
/// the deviance kind, and for coefficients at which a risk score or the
/// denominator of a term of the partial likelihood is not finite and positive.
pub fn residuals(
    data: &SurvData<'_>,
    x: MatRef<'_, f64>,
    fit: &CoxModelFit,
    opts: &ResidualOptions,
) -> Result<CoxResiduals> {
    let cox = fit.recorded_options()?;
    fit.check_input(data, x, Some(&cox))?;
    residuals_trusted(data, x, fit, &cox, opts)
}
