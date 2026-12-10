//! What every fit shares: the [`CostModel`] trait, the fit metadata, and the
//! relaxed strategy that retries a failed fit with a growing ridge.

use epistat_core::{Concern, Fitted, Refusal};
use epistat_linalg::MatRef;

use crate::Error;
use crate::error::ORIGIN;
use epistat_kernels::math;

mod sealed {
    /// Implemented by the fitted models of this crate only.
    pub trait Sealed {}
    impl Sealed for crate::two_part::TwoPartFit {}
    impl Sealed for crate::tweedie::TweedieFit {}
    impl Sealed for crate::lognormal::LogNormalFit {}
}

/// Predictions and diagnostics of a fitted cost model.
///
/// The trait is sealed: the models of this crate are the types it has.
pub trait CostModel: sealed::Sealed {
    /// The predictions, such as [`TwoPartPrediction`](crate::two_part::TwoPartPrediction).
    type Prediction;
    /// The diagnostics, such as [`TwoPartReport`](crate::two_part::TwoPartReport).
    type Report;

    /// The predictions at the rows of the design `x`, whose columns are
    /// those of the coefficients in their order. A fit made from a table
    /// predicts for a new table through [`Predict`](epistat_core::Predict).
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when `x` does not have one column per coefficient.
    fn predict_design(&self, x: MatRef<'_, f64>) -> Result<Self::Prediction, Error>;

    /// The diagnostics of the fit.
    fn report(&self) -> &Self::Report;
}

/// The algorithm that produced a fit.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolverKind {
    /// Iteratively reweighted least squares.
    Irls,
    /// Markov chain Monte Carlo.
    Mcmc,
}

/// What every fit reports about its iteration.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FitMetadata {
    /// Iterations taken.
    pub iterations: usize,
    /// Whether the fit met its convergence rule.
    pub converged: bool,
    /// The algorithm used.
    pub solver: SolverKind,
    /// The attempt that succeeded under [`Retry::Ridge`], 0 for the first.
    pub fallback_attempts: usize,
}

impl Default for FitMetadata {
    fn default() -> Self {
        Self {
            iterations: 0,
            converged: false,
            solver: SolverKind::Irls,
            fallback_attempts: 0,
        }
    }
}

/// Whether a fit that fails is retried with a ridge.
///
/// The default does not retry: a fit that does not converge is refused with
/// the fit inside, and one that ends at the bound of the log link or meets a
/// singular system returns the error.
/// [`Ridge`](Self::Ridge) is a repair and must be asked for; every attempt it
/// makes is reported in the fit's `attempts` and the attempt that succeeded
/// in [`FitMetadata::fallback_attempts`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Retry {
    /// Fail on the first failure.
    #[default]
    None,
    /// Retry a failed fit with a ridge of `lambda`, then ten times that, and
    /// so on, up to `max_retries` retries.
    Ridge {
        /// The ridge of the first retry.
        lambda: f64,
        /// The most retries. Each retry starts from the caller's starting
        /// values, not from the failed attempt.
        max_retries: usize,
    },
}

/// How one attempt of a retried fit ended.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttemptOutcome {
    /// The attempt failed to converge or its solve failed.
    Diverged,
}

/// One failed attempt of a fit under [`Retry::Ridge`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct AttemptDiagnostics {
    /// The attempt's index, 0 for the first.
    pub attempt: usize,
    /// The ridge penalty of the attempt.
    pub lambda_used: f64,
    /// How the attempt ended.
    pub outcome: AttemptOutcome,
}

/// A fit from [`run_with_retries`]: the fitted value, the failed attempts
/// before it, and the index of its attempt. The fit has converged unless
/// every attempt failed and the last one returned a fit that did not.
pub(crate) struct RetriedFit<T> {
    pub fit: T,
    pub attempts: Vec<AttemptDiagnostics>,
    pub attempt_idx: usize,
}

/// Run `fit` once under [`Retry::None`], or up to `1 + max_retries` times under
/// [`Retry::Ridge`].
///
/// Attempt $k > 0$ fits with the options `relax` makes from `base`, the ridge
/// of the first retry and the scale $10^{k-1}$. A fit that has not
/// `converged`, or a retryable failure ([`Error::is_retryable`]), is recorded
/// as `Diverged` with the ridge `lambda_used` reads from its options, and the
/// next attempt runs. Any other error is returned at once. If every attempt fails, the
/// last one's outcome is returned: its error, or its fit that has not
/// converged, without its own entry among the failed attempts.
pub(crate) fn run_with_retries<O: Copy, T>(
    base: O,
    strategy: Retry,
    relax: impl Fn(O, f64, f64) -> O,
    lambda_used: impl Fn(&O) -> f64,
    converged: impl Fn(&T) -> bool,
    mut fit: impl FnMut(O) -> Result<T, Error>,
) -> Result<RetriedFit<T>, Error> {
    let max_attempts = match strategy {
        Retry::None => 1,
        Retry::Ridge { max_retries, .. } => 1 + max_retries,
    };
    let mut current = base;
    let mut attempts = Vec::new();
    let mut last = None;

    for attempt_idx in 0..max_attempts {
        if attempt_idx > 0
            && let Retry::Ridge {
                lambda: fallback_lambda,
                ..
            } = strategy
        {
            let scale = math::powi(10.0f64, i32::try_from(attempt_idx - 1).unwrap_or(0));
            current = relax(base, fallback_lambda, scale);
        }

        let lambda = lambda_used(&current);
        let failed = AttemptDiagnostics {
            attempt: attempt_idx,
            lambda_used: lambda,
            outcome: AttemptOutcome::Diverged,
        };
        match fit(current) {
            Ok(fit) if converged(&fit) => {
                return Ok(RetriedFit {
                    fit,
                    attempts,
                    attempt_idx,
                });
            }
            Ok(fit) => {
                attempts.push(failed);
                last = Some(Ok((fit, attempt_idx)));
            }
            Err(err) if err.is_retryable() => {
                attempts.push(failed);
                last = Some(Err(err));
            }
            Err(err) => return Err(err),
        }
    }

    match last.expect("at least one attempt") {
        Ok((fit, attempt_idx)) => {
            attempts.pop();
            Ok(RetriedFit {
                fit,
                attempts,
                attempt_idx,
            })
        }
        Err(err) => Err(err),
    }
}

/// `fit`, or [`Error::Refused`] when it has not converged and its policy
/// does not accept that: for the fits a comparison, a selection or a
/// bootstrap makes inside, whose failure skips them. A separation the
/// policy refuses does not refuse such a fit.
pub(crate) fn converged<T: Fitted>(fit: T) -> Result<T, Error> {
    let diagnostics = fit.diagnostics();
    if diagnostics.flags(Concern::NonConvergence)
        && !diagnostics.accepted().accepts(Concern::NonConvergence)
    {
        return Err(Refusal::new(Concern::NonConvergence, ORIGIN, diagnostics.clone()).into());
    }
    Ok(fit)
}
