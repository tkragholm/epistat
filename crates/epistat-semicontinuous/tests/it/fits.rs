//! The specifications fitted to engine data, as the tests call them: a fit
//! refused by its policy is the crate's error.

use epistat_semicontinuous::compare::{Compare, CrossValidate, CrossValidation, ModelComparison};
use epistat_semicontinuous::engine::{CostData, LongitudinalData};
use epistat_semicontinuous::lognormal::LogNormalFit;
use epistat_semicontinuous::mtp::{Mtp, MtpFit};
use epistat_semicontinuous::tweedie::TweedieFit;
use epistat_semicontinuous::two_part::{TwoPartFit, TwoPartWarmStart};
use epistat_semicontinuous::{Error, LogNormal, Tweedie, TwoPart};

/// The two-part fit of `spec` to `data`, from `warm` when given.
pub fn two_part(
    data: &CostData<'_>,
    spec: &TwoPart,
    warm: Option<&TwoPartWarmStart>,
) -> Result<TwoPartFit, Error> {
    let spec = match warm {
        Some(warm) => spec.clone().start(warm.clone()),
        None => spec.clone(),
    };
    Ok(spec.fit_data(data)?)
}

/// The Tweedie fit of `spec` at `power` to `data`, from `warm` when given.
pub fn tweedie(
    data: &CostData<'_>,
    power: f64,
    spec: &Tweedie,
    warm: Option<&[f64]>,
) -> Result<TweedieFit, Error> {
    let spec = spec.clone().power(power);
    let spec = match warm {
        Some(warm) => spec.start(warm.to_vec()),
        None => spec,
    };
    Ok(spec.fit_data(data)?)
}

/// The log-normal fit of `spec` to `data`.
pub fn lognormal(data: &CostData<'_>, spec: &LogNormal) -> Result<LogNormalFit, Error> {
    Ok(spec.fit_data(data)?)
}

/// The marginalised two-part fit of `spec` to `data`.
pub fn mtp(data: &LongitudinalData<'_>, spec: &Mtp) -> Result<MtpFit, Error> {
    Ok(spec.fit_data(data)?)
}

/// The comparison `spec` of the models of `data`.
pub fn compare(data: &CostData<'_>, spec: &Compare) -> Result<ModelComparison, Error> {
    spec.fit_data(data)
}

/// The cross-validation `spec` of `data` with the Tweedie powers `powers`.
pub fn cross_validate(
    data: &CostData<'_>,
    powers: &[f64],
    spec: &CrossValidate,
) -> Result<CrossValidation, Error> {
    spec.clone().tweedie_powers(powers.to_vec()).fit_data(data)
}
