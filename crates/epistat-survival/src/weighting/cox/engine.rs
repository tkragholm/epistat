//! The engine forms of [`cox`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// Fit the Cox model of `data` on `x` weighted by the product of the estimated
/// weights of `weights`, and give the variance that accounts for each model of
/// the weights being estimated.
///
/// The weights are the propensity weights of the subject of each row and the
/// censoring weights of the row, see [`OutcomeWeights`]; the censoring weights of the
/// Kaplan-Meier and Cox models are fitted here to `data`. With propensity
/// weights alone, the variance is that of the stacked estimating equations, and
/// [`EstimatedCox::weight_covariance`] holds the covariance of the parameters
/// of the weights. Otherwise the variance adds to the influence of each unit
/// the influence of the weights through every model, see the [module
/// documentation of `weighting`](super), and treats the models as separate
/// estimating equations. The two agree up to rounding for propensity weights.
///
/// The influence of a unit sums the score residuals of its rows, and the units
/// are the clusters of `data`, the subjects of the propensity weights, the `id`
/// of `data` or the rows, in that order of preference. `data` must carry no
/// case weights.
///
/// # Errors
///
/// [`FitError::Refused`] with the estimate when the Cox fit did not converge,
/// unless the policy of `opts` accepts it. [`FitError::Failed`] with an input
/// error for the invalid input of [`Cox`] and of the models of the weights,
/// for data with case weights, for [`OutcomeWeights::known`], which [`Cox`]
/// fits with its robust variance, for `subject` without propensity weights or
/// with the wrong length or an unknown subject, for rows of one subject in
/// several clusters, and for exact ties; [`Error::Aliased`] for an aliased
/// column or a monotone likelihood, and the errors of a solve that fails.
pub fn fit(
    data: &SurvData<'_>,
    x: MatRef<'_, f64>,
    opts: &Cox,
    weights: &OutcomeWeights<'_>,
) -> core::result::Result<EstimatedCox, FitError<EstimatedCox, Error>> {
    if weights.is_known() {
        return Err(Error::not_applicable(
            "weights: no model of the weights is given; Cox takes case weights as known",
        )
        .into());
    }
    let estimated = match (weights.iptw, weights.censoring) {
        (Some(iptw), None) => fit_iptw(data, x, opts, iptw, weights.subject),
        _ => fit_general(data, x, opts, weights),
    }?;
    bind::settle(estimated, |e| &mut e.fit.diagnostics, *opts.get_policy())
}
