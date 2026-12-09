//! The attributable fraction function of a time-to-event outcome from the
//! standardised risks of a model: $\mathrm{AF}(t) = 1 - F_0(t) / F(t)$.
//!
//! # The estimate
//!
//! $F(t)$ is the risk of the event by $t$ in the population as it is, and
//! $F_0(t)$ the risk had the exposure been removed, so $\mathrm{AF}(t)$ is the
//! proportion of the events by $t$ that the exposure causes under the model
//! \[1, 2\]. Both are standardised risks of
//! [`cox`](super::cox()) or
//! [`cause_specific`](super::cause_specific()): the level
//! `observed` has the covariates as they are and the level `unexposed` has the
//! exposure column, and every column that depends on it, set to the unexposed
//! value in every row. The caller makes that level, by
//! [`Counterfactual::Columns`](super::Counterfactual::Columns) or a full design
//! matrix when there is an interaction. Nothing here can check it: a level that
//! does not remove the exposure gives a fraction of 0, and one that is built
//! from the wrong column gives a number with no meaning. The model must
//! also be adjusted for what confounds the exposure and the outcome, or the
//! fraction is not the effect of the exposure.
//!
//! With competing risks the standardised risk of a cause by
//! [`cause_specific`](super::cause_specific()) gives the
//! fraction of the events of that cause, and the risk of the Cox model for the
//! cause as if the other events did not occur gives the fraction in the world
//! without them; the two answer different questions.
//!
//! # The variance
//!
//! $\mathrm{AF} = 1 - r$ with $r = F_0 / F$, and [`Standardised::contrast`] gives the
//! standard error of $r$ from the influence functions of the two standardised
//! risks, including the covariance between them, which is large because the
//! same persons and the same model give both. The standard error of $\mathrm{AF}$ is that
//! of $r$. The influence function is that of the standardised risk, so it
//! accounts for the estimated coefficients and baseline hazard and for the
//! sample over which the risks are averaged, as the sandwich of `AFcoxph` of the
//! R package AF does \[3\].
//!
//! The limits are $\mathrm{AF} \pm z \thinspace \mathrm{se}$, or on the scale of
//! $\log(1 - \mathrm{AF}) = \log r$, which keeps them below 1:
//! $1 - r \exp(\pm z \thinspace \mathrm{se} / r)$.
//!
//! # Results that are not numbers
//!
//! `AF(t)` is `None` where either risk is `None` or the risk as observed is 0.
//! The standard error is `None` without standard errors in the standardised
//! risks, and the limits on the log scale are also `None` where `r` is 0, that
//! is where the risk without the exposure is 0 and `AF` is 1.
//!
//! # Agreement with R
//!
//! The tests compare `AF(t)` and the two risks with `AFcoxph` of AF 0.1.5 at
//! relative `1e-9`, with continuous and with tied times. The variance is
//! compared with the delete-one jackknife of the risks and of `AF(t)` refitted
//! in R, to 3% relative, because the variance of `AFcoxph` is too small: its
//! score for the Breslow baseline leaves out the compensator term of the
//! influence function of the cumulative hazard. Its variances of the risks are
//! 9% to 40% below this code's and the jackknife's, and its variance of `AF(t)`
//! within 7%.
//!
//! # References
//!
//! 1. Chen L, Lin DY, Zeng D. Attributable fraction functions for censored event
//!    times. Biometrika 2010;97(3):713-26.
//! 2. Sjolander A, Vansteelandt S. Doubly robust estimation of attributable
//!    fractions in survival analysis. Stat Methods Med Res 2017;26(2):948-69.
//! 3. Dahlqwist E, Zetterqvist J, Pawitan Y, Sjolander A. Model-based
//!    estimation of the attributable fraction for cross-sectional, case-control
//!    and cohort studies using the R package AF. Eur J Epidemiol
//!    2016;31(6):575-82.

use epistat_core::{InputError, Level};
use epistat_glm::attributable::IntervalScale;
use epistat_stats::dist::normal;

use super::Standardised;
use crate::error::{Error, Result};

pub(crate) mod engine;
#[allow(unused_imports)]
pub(crate) use engine::*;

/// The attributable fraction at each time of a [`Standardised`] result.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct AfCurve {
    pub(crate) times: Vec<f64>,
    pub(crate) af: Vec<Option<f64>>,
    pub(crate) se: Vec<Option<f64>>,
    pub(crate) lower: Vec<Option<f64>>,
    pub(crate) upper: Vec<Option<f64>>,
    pub(crate) ratio: Vec<Option<f64>>,
}

impl AfCurve {
    /// The times, as given.
    #[must_use]
    pub fn times(&self) -> &[f64] {
        &self.times
    }

    /// `AF(t)`.
    #[must_use]
    pub fn af(&self) -> &[Option<f64>] {
        &self.af
    }

    /// The standard error of `AF(t)`.
    #[must_use]
    pub fn se(&self) -> &[Option<f64>] {
        &self.se
    }

    /// The lower confidence limit.
    #[must_use]
    pub fn lower(&self) -> &[Option<f64>] {
        &self.lower
    }

    /// The upper confidence limit.
    #[must_use]
    pub fn upper(&self) -> &[Option<f64>] {
        &self.upper
    }

    /// The ratio $F_0(t) / F(t)$ of the risks, the complement of $\mathrm{AF}(t)$.
    #[must_use]
    pub fn ratio(&self) -> &[Option<f64>] {
        &self.ratio
    }
}

#[cfg(test)]
mod tests;
