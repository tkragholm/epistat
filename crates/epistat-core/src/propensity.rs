//! What an estimator does with propensities near 0 or 1, and whether its
//! weights are stabilised.

use crate::OpenProbability;

/// What is done with propensities near 0 or 1 before they enter an
/// estimate.
///
/// Both rules change the estimand. Truncation keeps every person and moves
/// a propensity outside the bounds to the nearer bound, so the estimate is
/// consistent only when the outcome model is right. Trimming removes the
/// persons whose propensity is outside the bounds (Crump, Hotz, Imbens and
/// Mitnik 2009), and the estimate refers to the persons kept. The bounds
/// are $0 < \text{lower} < \text{upper} < 1$; a person is kept, or left
/// as it is, when $\text{lower} \le e \le \text{upper}$.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum PropensityRule {
    /// The propensities as they are.
    #[default]
    None,
    /// Each propensity moved into `[lower, upper]`.
    Truncate {
        /// The lower bound.
        lower: OpenProbability,
        /// The upper bound.
        upper: OpenProbability,
    },
    /// The persons with a propensity outside `[lower, upper]` removed.
    Trim {
        /// The lower bound.
        lower: OpenProbability,
        /// The upper bound.
        upper: OpenProbability,
    },
}

impl PropensityRule {
    /// Truncation at $[b, 1 - b]$ for the bound $b$.
    #[must_use]
    pub fn truncate_symmetric(bound: OpenProbability) -> Self {
        Self::Truncate {
            lower: bound,
            upper: bound.complement(),
        }
    }

    /// Trimming at $[b, 1 - b]$ for the bound $b$, `PSweight`'s `delta`.
    #[must_use]
    pub fn trim_symmetric(bound: OpenProbability) -> Self {
        Self::Trim {
            lower: bound,
            upper: bound.complement(),
        }
    }
}

/// Whether inverse probability weights are multiplied by the marginal
/// probability of the arm or state, `stabilize` of `WeightIt::weightit` and
/// of `ipw::ipwpoint`, the `stabilisation` setter of a specification.
///
/// Stabilised weights have mean near 1 and a smaller spread; for the ATE
/// they estimate the same quantity as the weights left as they are.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Stabilisation {
    /// The weights as the method defines them.
    #[default]
    None,
    /// The weights times the marginal probability, or density, of the arm
    /// or state each row is in.
    Marginal,
}
