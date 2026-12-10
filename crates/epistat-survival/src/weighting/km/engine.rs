//! The engine forms of [`km`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// What [`estimate`] does besides the data.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct KmOptions {
    /// The rule that makes times equal when they differ by rounding error,
    /// applied before the estimate. The default is that of `survfit`.
    pub timefix: TimeFix,
    /// The event code when the status has several codes, which are then
    /// censoring for this estimate. It is `None` or `Some(1)` for one code.
    pub cause: Option<u32>,
}

/// The weighted curves of `data` at `times`, with the variance that accounts for
/// each model of the weights being estimated.
///
/// The groups are the strata of `data`, normally the treatment arm. With
/// [`OutcomeWeights::known`], the case weights of `data`, or none, are taken as known
/// and the variance is the infinitesimal jackknife of `survfit(robust = TRUE)`.
/// With propensity weights alone, the variance stacks the propensity model
/// with the curves. Otherwise each model of the weights adds its term to the
/// influence of a unit, as for [`Cox::fit`](crate::cox::Cox::fit); for propensity
/// weights the two agree up to rounding. The units are those of
/// [`Cox::fit`](crate::cox::Cox::fit). With estimated weights `data` must carry no
/// case weights.
///
/// # Errors
///
/// An input error for interval-censored data, for data with case weights and
/// estimated weights, for `subject` of another length than the data or naming
/// a subject that does not exist, for a status with several codes and no
/// `cause`, for a time that is not finite, for the invalid input of the models
/// of the weights, and the errors of a solve that fails.
pub fn estimate(
    data: &SurvData<'_>,
    times: &[f64],
    opts: &KmOptions,
    weights: &OutcomeWeights<'_>,
) -> Result<WeightedKm> {
    if weights.is_known() {
        return estimate_known_core(data, times, opts);
    }
    match (weights.iptw, weights.censoring) {
        (Some(iptw), None) => estimate_iptw(data, times, opts, iptw, weights.subject),
        _ => estimate_general(data, times, opts, weights),
    }
}
