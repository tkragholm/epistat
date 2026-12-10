//! The engine forms of [`sample_size`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;
use epistat_kernels::math;

/// The design of a self-controlled case series whose size [`sample_size`]
/// computes.
#[derive(Debug, Clone, Copy)]
pub struct SampleSizeSpec<'a> {
    /// The relative incidence to detect, positive and not 1.
    pub relative_incidence: f64,
    /// The length of the risk window, shorter than every age band.
    pub risk_length: f64,
    /// The start of observation, the same for every case.
    pub start: f64,
    /// The end of observation, exclusive.
    pub end: f64,
    /// The strictly increasing age cut points inside `(start, end)`.
    pub age_cuts: &'a [f64],
    /// The relative incidence of each age band after the first, positive.
    pub age_relative_incidence: &'a [f64],
    /// The probability that a case is exposed in each age band, one per band,
    /// not negative and with a sum in `(0, 1]`.
    pub exposed: &'a [f64],
    /// The level of the two-sided test. `Level::alpha(0.05)` is a test of
    /// size 5%, `alpha = 0.05` of `SCCS::samplesize`.
    pub level: Level,
    /// The power, in `(0, 1)`.
    pub power: f64,
}

/// The number of cases a self-controlled case series needs to detect
/// [`SampleSizeSpec::relative_incidence`], before rounding up. See the module
/// documentation for the formula.
///
/// # Errors
///
/// An input error when the relative incidence is not positive and finite or
/// is 1, the risk window is not positive or not shorter than every age band,
/// the observation period is empty, the age cuts are not strictly increasing
/// inside it, the age relative incidences or the exposure probabilities do not
/// have one entry per band (after the first, for the former), a probability is
/// negative or their sum is not in `(0, 1]`, or `power` is not in
/// `(0, 1)`.
#[expect(
    clippy::float_cmp,
    reason = "a relative incidence of exactly 1 has nothing to detect"
)]
pub fn sample_size(spec: &SampleSizeSpec<'_>) -> Result<f64> {
    let rho = spec.relative_incidence;
    if !(rho.is_finite() && rho > 0.0) || rho == 1.0 {
        return Err(Error::options(format!(
            "the relative incidence is {rho}, which is not positive, finite and other than 1"
        )));
    }
    if !(spec.start.is_finite() && spec.end.is_finite() && spec.start < spec.end) {
        return Err(Error::value(
            "the observation period is not a finite, non-empty interval",
        ));
    }
    let mut bounds = vec![spec.start];
    bounds.extend_from_slice(spec.age_cuts);
    bounds.push(spec.end);
    if bounds
        .windows(2)
        .any(|w| w[0].partial_cmp(&w[1]) != Some(std::cmp::Ordering::Less))
    {
        return Err(Error::order(
            "the age cuts must be strictly increasing and inside the observation period",
        ));
    }
    let bands = bounds.len() - 1;
    if spec.age_relative_incidence.len() + 1 != bands || spec.exposed.len() != bands {
        return Err(Error::mismatch(format!(
            "{bands} age bands need {} age relative incidences and {bands} exposure probabilities, found {} and {}",
            bands - 1,
            spec.age_relative_incidence.len(),
            spec.exposed.len()
        )));
    }
    if spec
        .age_relative_incidence
        .iter()
        .any(|&a| !(a.is_finite() && a > 0.0))
    {
        return Err(Error::value(
            "the age relative incidences must be positive and finite",
        ));
    }
    let total: f64 = spec.exposed.iter().sum();
    if spec.exposed.iter().any(|&p| !(p.is_finite() && p >= 0.0)) || !(total > 0.0 && total <= 1.0)
    {
        return Err(Error::value(
            "the exposure probabilities must not be negative and must sum to more than 0 and at most 1",
        ));
    }
    let length: Vec<f64> = bounds.windows(2).map(|w| w[1] - w[0]).collect();
    let r = spec.risk_length;
    if !(r.is_finite() && r > 0.0) || length.iter().any(|&e| r >= e) {
        return Err(Error::options(
            "the risk window must be positive and shorter than every age band",
        ));
    }
    if !(spec.power > 0.0 && spec.power < 1.0) {
        return Err(Error::options(format!(
            "power is {}, which is not in (0, 1)",
            spec.power
        )));
    }
    let age: Vec<f64> = std::iter::once(1.0)
        .chain(spec.age_relative_incidence.iter().copied())
        .collect();
    let weighted: f64 = age.iter().zip(&length).map(|(a, e)| a * e).sum();
    let share: Vec<f64> = age.iter().map(|a| a * r / weighted).collect();
    let odds: Vec<f64> = share.iter().map(|&s| s * rho + 1.0 - s).collect();
    let pi: Vec<f64> = share.iter().zip(&odds).map(|(s, o)| s * rho / o).collect();
    let denominator = 1.0 - total
        + epistat_stats::sum::compensated(spec.exposed.iter().zip(&odds).map(|(p, o)| p * o));
    let v: Vec<f64> = spec
        .exposed
        .iter()
        .zip(&odds)
        .map(|(p, o)| p * o / denominator)
        .collect();
    let log_rho = math::ln(rho);
    let a = 2.0
        * epistat_stats::sum::compensated(
            (0..bands).map(|j| v[j] * (pi[j] * log_rho - math::ln(odds[j]))),
        );
    let b = log_rho * log_rho / a
        * epistat_stats::sum::compensated((0..bands).map(|j| v[j] * pi[j] * (1.0 - pi[j])));
    let za = epistat_stats::dist::normal::quantile(spec.level.upper_probability());
    let zb = epistat_stats::dist::normal::quantile(spec.power);
    let root = za + zb * b.sqrt();
    Ok(root * root / a)
}
