//! The choices the doubly robust estimators share: the population of the
//! estimate, what is done with extreme propensities, and what is done with
//! a given prediction outside the range of a binary outcome.

use core::fmt;

pub use epistat_core::PropensityRule;
use epistat_core::{Estimand, OpenProbability};
use epistat_stats::weighted::ProbabilityBounds;

use crate::error::{Error, Result};

/// The population of a doubly robust estimate: everyone, the treated or the
/// controls. It is the part of [`Estimand`] that augmented weighting,
/// targeted learning and g-computation estimate, so an estimand they do
/// not have is a compile error rather than a refusal at the fit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum DrEstimand {
    /// The average effect in the population, R's `"ATE"`.
    Ate,
    /// The average effect among the treated, R's `"ATT"`.
    Att,
    /// The average effect among the controls, R's `"ATC"`.
    Atc,
}

impl From<DrEstimand> for Estimand {
    fn from(estimand: DrEstimand) -> Self {
        match estimand {
            DrEstimand::Ate => Self::Ate,
            DrEstimand::Att => Self::Att,
            DrEstimand::Atc => Self::Atc,
        }
    }
}

impl TryFrom<Estimand> for DrEstimand {
    type Error = Error;

    /// The doubly robust estimand of `estimand`.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for an estimand other than the ATE, ATT and ATC.
    fn try_from(estimand: Estimand) -> Result<Self> {
        match estimand {
            Estimand::Ate => Ok(Self::Ate),
            Estimand::Att => Ok(Self::Att),
            Estimand::Atc => Ok(Self::Atc),
            _ => Err(Error::invalid(
                "estimand",
                "is not estimated; the estimands are ATE, ATT and ATC",
            )),
        }
    }
}

impl fmt::Display for DrEstimand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Ate => "ATE",
            Self::Att => "ATT",
            Self::Atc => "ATC",
        })
    }
}

/// The truncation bounds of `rule`, checked, or `None`.
pub(crate) fn truncation(rule: PropensityRule) -> Result<Option<ProbabilityBounds>> {
    match rule {
        PropensityRule::Truncate { lower, upper } => bounds("truncation", lower, upper).map(Some),
        _ => Ok(None),
    }
}

/// The trimming bounds of `rule`, checked, or `None`.
pub(crate) fn trimming(rule: PropensityRule) -> Result<Option<ProbabilityBounds>> {
    match rule {
        PropensityRule::Trim { lower, upper } => bounds("trim", lower, upper).map(Some),
        _ => Ok(None),
    }
}

/// The bounds `[lower, upper]` with `lower < upper`.
fn bounds(
    what: &'static str,
    lower: OpenProbability,
    upper: OpenProbability,
) -> Result<ProbabilityBounds> {
    if lower.value() >= upper.value() {
        return Err(Error::invalid(
            what,
            "the limits must have 0 < lower < upper < 1",
        ));
    }
    let probability = |p: OpenProbability| {
        epistat_core::Probability::new(p.value()).expect("an open probability is a probability")
    };
    ProbabilityBounds::new(probability(lower), probability(upper))
        .map_err(|_| Error::invalid(what, "the limits must have 0 < lower < upper < 1"))
}

/// What is done with a given prediction of a binary outcome's mean that is
/// outside `[0, 1]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum PredictionRange {
    /// Refused: such a prediction is usually a log odds or a percent, not a
    /// probability.
    #[default]
    Refuse,
    /// Moved to the nearer bound and counted.
    Clamp,
}

impl PredictionRange {
    /// Whether a prediction outside the range is moved into it.
    pub(crate) const fn clamps(self) -> bool {
        matches!(self, Self::Clamp)
    }
}

/// The persons a targeted estimate of the effect on the treated or on the
/// controls uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Support {
    /// The persons outside the support of the other arm left out, with the
    /// propensity recalibrated, as R's `tmle` does when each arm keeps more
    /// than ten persons.
    #[default]
    Restrict,
    /// Every person.
    All,
}
