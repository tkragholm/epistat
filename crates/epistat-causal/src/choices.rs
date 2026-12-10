//! The choices the doubly robust estimators share: what is done with extreme
//! propensities, and what is done with a given prediction outside the range
//! of a binary outcome.

use epistat_core::OpenProbability;
pub use epistat_core::PropensityRule;
use epistat_inference::sandwich::SandwichType;
use epistat_stats::weighted::ProbabilityBounds;

use crate::error::{Error, Result};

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

/// The small-sample form `sandwich` names, for the covariances of the
/// instrumental variable estimators. HC3 needs the leverage of each row and
/// is refused.
pub(crate) fn sandwich_form(sandwich: SandwichType) -> Result<SandwichType> {
    match sandwich {
        SandwichType::Hc3 => Err(Error::Unsupported {
            what: "the HC3 form of the sandwich in an instrumental variable estimator",
        }),
        other => Ok(other),
    }
}

/// The bounds `[lower, upper]` with $\text{lower} \lt \text{upper}$.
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
    Error,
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
