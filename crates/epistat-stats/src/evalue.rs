//! Deprecated: this module moved to `epistat_epi::evalue` in 0.3.0, where its
//! documentation, explainer and tests are. The copy here keeps the items and
//! the results of 0.2 for one release and is removed in 0.4.0.

#![expect(deprecated, reason = "the copy of 0.2 calls its own deprecated items")]

use std::error::Error;
use std::fmt::{Display, Formatter};

/// What is wrong with an E-value input.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
#[doc(hidden)]
#[deprecated(
    since = "0.3.0",
    note = "moved to `epistat_epi::evalue::EValueError`; removed in 0.4.0"
)]
pub enum EValueError {
    /// A ratio that is not finite and positive.
    NotPositive {
        /// The argument.
        what: &'static str,
        /// Its value.
        value: f64,
    },
    /// A value that is not finite where a number is needed.
    NotFinite {
        /// The argument.
        what: &'static str,
    },
    /// A standard error that is negative.
    NegativeStandardError,
    /// A lower limit above the upper limit.
    LimitsReversed,
    /// An estimate outside its own confidence interval.
    EstimateOutsideInterval,
    /// A risk ratio of a confounder below 1, where at least 1 is needed.
    BelowOne {
        /// The argument.
        what: &'static str,
        /// Its value.
        value: f64,
    },
    /// A table that cannot be used.
    Table(&'static str),
    /// A level outside `(0, 1)`.
    Alpha(f64),
    /// A risk difference below zero, where the exposure groups should be
    /// exchanged.
    NegativeDifference,
    /// A true value at or above the estimate.
    TrueNotBelowEstimate,
}

impl Display for EValueError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotPositive { what, value } => {
                write!(f, "{what} must be finite and positive, got {value}")
            }
            Self::NotFinite { what } => write!(f, "{what} must be finite"),
            Self::NegativeStandardError => write!(f, "the standard error cannot be negative"),
            Self::LimitsReversed => {
                write!(f, "the lower limit is above the upper limit")
            }
            Self::EstimateOutsideInterval => {
                write!(f, "the estimate is outside its confidence interval")
            }
            Self::BelowOne { what, value } => {
                write!(f, "{what} must be at least 1, got {value}")
            }
            Self::Table(why) => write!(f, "invalid table: {why}"),
            Self::Alpha(alpha) => write!(f, "alpha must be in (0, 1), got {alpha}"),
            Self::NegativeDifference => write!(
                f,
                "the risk difference is negative; exchange the exposure groups"
            ),
            Self::TrueNotBelowEstimate => {
                write!(f, "the true value must be below the estimate")
            }
        }
    }
}

impl Error for EValueError {}

/// The E-values of an estimate and of its confidence limits.
#[derive(Debug, Clone, Copy, PartialEq)]
#[doc(hidden)]
#[deprecated(
    since = "0.3.0",
    note = "moved to `epistat_epi::evalue::EValues`; removed in 0.4.0"
)]
pub struct EValues {
    /// The risk ratio the E-values are for: the estimate, on the risk ratio
    /// scale.
    pub rr: f64,
    /// The risk ratio of the lower limit, when one was given.
    pub rr_lower: Option<f64>,
    /// The risk ratio of the upper limit, when one was given.
    pub rr_upper: Option<f64>,
    /// The E-value of the estimate.
    pub estimate: f64,
    /// The E-value of the lower limit. It is given when the estimate is above
    /// the true value, and 1 when the interval contains it.
    pub lower: Option<f64>,
    /// The E-value of the upper limit. It is given when the estimate is below
    /// the true value, and 1 when the interval contains it.
    pub upper: Option<f64>,
}

/// Whether the outcome is rare enough to treat an odds or hazard ratio as a
/// risk ratio.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)]
#[deprecated(
    since = "0.3.0",
    note = "moved to `epistat_epi::evalue::Outcome`; removed in 0.4.0"
)]
pub enum Outcome {
    /// Rare: the ratio is taken as the risk ratio.
    Rare,
    /// Common: the ratio is converted.
    Common,
}

fn positive(what: &'static str, value: f64) -> Result<f64, EValueError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(EValueError::NotPositive { what, value })
    }
}

/// The E-value of a risk ratio `x` for moving it to `true_rr`, which is 1 for
/// the null.
///
/// # Errors
///
/// [`EValueError::NotPositive`] when `x` or `true_rr` is not finite and
/// positive.
#[doc(hidden)]
#[deprecated(
    since = "0.3.0",
    note = "moved to `epistat_epi::evalue::evalue_threshold`; removed in 0.4.0"
)]
pub fn evalue_threshold(x: f64, true_rr: f64) -> Result<f64, EValueError> {
    let mut x = positive("risk ratio", x)?;
    let mut t = positive("true value", true_rr)?;
    if x <= 1.0 {
        x = 1.0 / x;
        t = 1.0 / t;
    }
    if t <= x {
        Ok((x + (x * (x - t)).sqrt()) / t)
    } else {
        let r = t / x;
        Ok(r + (r * (r - 1.0)).sqrt())
    }
}

/// The E-values of a risk ratio and its confidence limits, for moving the
/// estimate and the interval to `true_rr`.
///
/// # Errors
///
/// [`EValueError::NotPositive`] for a ratio that is not positive,
/// [`EValueError::LimitsReversed`] when `lower > upper` and
/// [`EValueError::EstimateOutsideInterval`] when the estimate is not between
/// the limits given.
#[doc(hidden)]
#[deprecated(
    since = "0.3.0",
    note = "moved to `epistat_epi::evalue::evalues_rr`; removed in 0.4.0"
)]
pub fn evalues_rr(
    estimate: f64,
    lower: Option<f64>,
    upper: Option<f64>,
    true_rr: f64,
) -> Result<EValues, EValueError> {
    interval_evalues(estimate, lower, upper, true_rr, evalue_threshold)
}

/// The E-values of an estimate and its limits by `threshold`, with the rules
/// for the limit nearer the true value: 1 when the interval contains it, and
/// none for the limit on the far side.
fn interval_evalues(
    estimate: f64,
    lower: Option<f64>,
    upper: Option<f64>,
    true_rr: f64,
    threshold: impl Fn(f64, f64) -> Result<f64, EValueError>,
) -> Result<EValues, EValueError> {
    positive("risk ratio", estimate)?;
    positive("true value", true_rr)?;
    if let Some(lo) = lower {
        positive("lower limit", lo)?;
    }
    if let Some(hi) = upper {
        positive("upper limit", hi)?;
    }
    if let (Some(lo), Some(hi)) = (lower, upper)
        && lo > hi
    {
        return Err(EValueError::LimitsReversed);
    }
    if lower.is_some_and(|lo| estimate < lo) || upper.is_some_and(|hi| estimate > hi) {
        return Err(EValueError::EstimateOutsideInterval);
    }
    let point = threshold(estimate, true_rr)?;
    let mut lower_e = lower.map(|v| threshold(v, true_rr)).transpose()?;
    let mut upper_e = upper.map(|v| threshold(v, true_rr)).transpose()?;
    let crosses = if estimate > true_rr {
        lower.map(|lo| lo < true_rr)
    } else if estimate < true_rr {
        upper.map(|hi| hi > true_rr)
    } else {
        None
    };
    if crosses == Some(true) {
        lower_e = lower_e.map(|_| 1.0);
        upper_e = upper_e.map(|_| 1.0);
    }
    if lower.is_some() || upper.is_some() {
        if estimate > true_rr {
            upper_e = None;
        } else if estimate < true_rr {
            lower_e = None;
        } else {
            lower_e = Some(1.0);
            upper_e = None;
        }
    }
    Ok(EValues {
        rr: estimate,
        rr_lower: lower,
        rr_upper: upper,
        estimate: point,
        lower: lower_e,
        upper: upper_e,
    })
}

/// The risk ratio an odds ratio stands for.
///
/// # Errors
///
/// [`EValueError::NotPositive`] for an odds ratio that is not positive.
#[doc(hidden)]
#[deprecated(
    since = "0.3.0",
    note = "moved to `epistat_epi::evalue::odds_ratio_to_rr`; removed in 0.4.0"
)]
pub fn odds_ratio_to_rr(odds_ratio: f64, outcome: Outcome) -> Result<f64, EValueError> {
    let or = positive("odds ratio", odds_ratio)?;
    Ok(match outcome {
        Outcome::Rare => or,
        Outcome::Common => or.sqrt(),
    })
}

/// The risk ratio a hazard ratio stands for.
///
/// # Errors
///
/// [`EValueError::NotPositive`] for a hazard ratio that is not positive.
#[doc(hidden)]
#[deprecated(
    since = "0.3.0",
    note = "moved to `epistat_epi::evalue::hazard_ratio_to_rr`; removed in 0.4.0"
)]
pub fn hazard_ratio_to_rr(hazard_ratio: f64, outcome: Outcome) -> Result<f64, EValueError> {
    let hr = positive("hazard ratio", hazard_ratio)?;
    Ok(match outcome {
        Outcome::Rare => hr,
        Outcome::Common => {
            (1.0 - 0.5_f64.powf(hr.sqrt())) / (1.0 - 0.5_f64.powf((1.0 / hr).sqrt()))
        }
    })
}

/// The risk ratio a standardised mean difference stands for, `exp(0.91 d)`.
///
/// # Errors
///
/// [`EValueError::NotFinite`] for a difference that is not finite.
#[doc(hidden)]
#[deprecated(
    since = "0.3.0",
    note = "moved to `epistat_epi::evalue::mean_difference_to_rr`; removed in 0.4.0"
)]
pub fn mean_difference_to_rr(difference: f64) -> Result<f64, EValueError> {
    if difference.is_finite() {
        Ok((0.91 * difference).exp())
    } else {
        Err(EValueError::NotFinite { what: "difference" })
    }
}

/// E-values for an odds ratio. The limits and the true value are converted
/// the same way as the estimate.
///
/// # Errors
///
/// As [`evalues_rr`] and [`odds_ratio_to_rr`].
#[doc(hidden)]
#[deprecated(
    since = "0.3.0",
    note = "moved to `epistat_epi::evalue::evalues_or`; removed in 0.4.0"
)]
pub fn evalues_or(
    estimate: f64,
    lower: Option<f64>,
    upper: Option<f64>,
    outcome: Outcome,
    true_or: f64,
) -> Result<EValues, EValueError> {
    let convert = |v: f64| odds_ratio_to_rr(v, outcome);
    evalues_rr(
        convert(estimate)?,
        lower.map(convert).transpose()?,
        upper.map(convert).transpose()?,
        convert(true_or)?,
    )
}

/// E-values for a hazard ratio. The limits and the true value are converted
/// the same way as the estimate.
///
/// # Errors
///
/// As [`evalues_rr`] and [`hazard_ratio_to_rr`].
#[doc(hidden)]
#[deprecated(
    since = "0.3.0",
    note = "moved to `epistat_epi::evalue::evalues_hr`; removed in 0.4.0"
)]
pub fn evalues_hr(
    estimate: f64,
    lower: Option<f64>,
    upper: Option<f64>,
    outcome: Outcome,
    true_hr: f64,
) -> Result<EValues, EValueError> {
    let convert = |v: f64| hazard_ratio_to_rr(v, outcome);
    evalues_rr(
        convert(estimate)?,
        lower.map(convert).transpose()?,
        upper.map(convert).transpose()?,
        convert(true_hr)?,
    )
}

/// E-values for a standardised mean difference with its standard error. The
/// interval is `exp(0.91 d -+ 1.78 se)` on the risk ratio scale. The true
/// value is a difference, 0 for the null.
///
/// # Errors
///
/// [`EValueError::NegativeStandardError`], [`EValueError::NotFinite`], and
/// those of [`evalues_rr`].
#[doc(hidden)]
#[deprecated(
    since = "0.3.0",
    note = "moved to `epistat_epi::evalue::evalues_md`; removed in 0.4.0"
)]
pub fn evalues_md(
    estimate: f64,
    standard_error: Option<f64>,
    true_difference: f64,
) -> Result<EValues, EValueError> {
    let rr = mean_difference_to_rr(estimate)?;
    let true_rr = mean_difference_to_rr(true_difference)?;
    let (lower, upper) = match standard_error {
        None => (None, None),
        Some(se) if !se.is_finite() => {
            return Err(EValueError::NotFinite {
                what: "standard error",
            });
        }
        Some(se) if se < 0.0 => return Err(EValueError::NegativeStandardError),
        Some(se) => (
            Some((0.91 * estimate - 1.78 * se).exp()),
            Some((0.91 * estimate + 1.78 * se).exp()),
        ),
    };
    evalues_rr(rr, lower, upper, true_rr)
}
