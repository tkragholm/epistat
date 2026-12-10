//! The engine forms of [`design`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// The score residual of every row at `coefficients`, one vector of `rows`
/// values per column, as `residuals(fit, type = "score")` of `survival`.
///
/// Row `i` of column `j` is the derivative of the log partial likelihood with
/// respect to the coefficient of column `j` through the case weight of row
/// `i`, on the scale of the columns given. The rows are in the order of the
/// input. A row whose weight is zero, and a row in a stratum without events,
/// has residuals of zero. A column whose coefficient is `None`, such as one
/// that is aliased, is `None`.
///
/// `coefficients` is normally `CoxModelFit::estimates`. Any other value is
/// the residual at that point, with a column left out where it is `None`. The
/// clusters of `data` are not used. `data`, `x` and `opts` are read as in
/// [`Cox::fit`](crate::cox::Cox::fit), so the residuals are those of the model that `fit` estimates.
///
/// The residuals contain the case weight; see the module documentation for
/// how they relate to `residuals(fit, "score")` of `survival`.
///
/// # Errors
///
/// An input error for the invalid input of [`Cox::fit`](crate::cox::Cox::fit), for `coefficients` of
/// another length than `x` has columns, for a coefficient that is not finite,
/// and for coefficients at which a risk score or the denominator of a
/// partial-likelihood term is not finite and positive.
pub fn score_residuals(
    data: &SurvData<'_>,
    x: MatRef<'_, f64>,
    coefficients: &[Option<f64>],
    opts: &Cox,
) -> Result<Vec<Option<Vec<f64>>>> {
    if *opts.get_ties() == CoxTies::Exact {
        return Err(Error::unsupported(
            "ties",
            "ties: score residuals are not available for the exact method",
        ));
    }
    with_input(data, x, opts, |input| {
        score_residuals_checked(input, coefficients)
    })?
}
