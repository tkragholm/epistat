//! The covariate balancing propensity score of Imai and Ratkovic \[1\], as
//! MatchIt's `distance = "cbps"` fits it with `CBPS::CBPS()`.
//!
//! The fit is [`epistat_causal::balancing::Cbps`] with the package's start of the
//! two-step estimator ([`TwoStepStart::Package`]): the logistic fit scaled by
//! the factor in $\lbrack 0.8, 1.1 \rbrack$ that minimises the continuously updated
//! objective fixes the weighting matrix, and the over-identified objective is
//! minimised from that start and from the just identified solution. The
//! module documentation of `epistat_causal::balancing::Cbps` gives the moment
//! conditions and the solvers.
//!
//! Before the fit, a column other than the intercept that has the same value
//! in every row is dropped, as it is aliased with the intercept, and its
//! coefficient is `None`. `CBPS()` stops `optim()` at a relative change of
//! the loss of 1.5e-8, which can be far from the minimum when the loss is
//! flat. This fit is solved to its tolerance, so its scores differ from the
//! package's by what the package's stopping rule leaves.
//!
//! # References
//!
//! 1. Imai K, Ratkovic M. Covariate balancing propensity score. J R Stat Soc
//!    Ser B. 2014;76(1):243-263. doi:10.1111/rssb.12027

use super::config::{CbpsConfig, CbpsMethod};
use super::encoding::CovariateMatrix;
use super::logistic::LogisticFit;
use crate::Error;
use epistat_causal::balancing::{Cbps, CbpsInput, Identification, TwoStepStart};
use epistat_core::{CaseWeights, Estimand};
use epistat_linalg::Mat;

/// A probability this close to 0 or 1 is reported as at the boundary, the
/// bound `CBPS()` applies to its scores.
const PROBABILITY_BOUND: f64 = 1e-6;

/// The statistics of a CBPS fit besides the scores.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct CbpsFit {
    j_statistic: f64,
    logistic_j_statistic: f64,
    start_scale: f64,
    newton_step: f64,
}

impl CbpsFit {
    /// `J`, the over-identified objective `gbar' W gbar` at the fitted
    /// coefficients, with the weight matrix `W` fixed at the starting value.
    /// Without the factor `n` of the test statistic. It is also reported for
    /// the exact estimator.
    #[must_use]
    pub const fn j_statistic(&self) -> f64 {
        self.j_statistic
    }

    /// `J` at the logistic fit, with the same weight matrix.
    #[must_use]
    pub const fn logistic_j_statistic(&self) -> f64 {
        self.logistic_j_statistic
    }

    /// The scale factor of the logistic fit that gave the starting value.
    #[must_use]
    pub const fn start_scale(&self) -> f64 {
        self.start_scale
    }

    /// The Euclidean norm of the change in the linear predictors that one more
    /// Newton step from the fit would make: the distance of the fit from the
    /// exact minimum, or from the root of the balance conditions for the
    /// exact estimator, to first order.
    #[must_use]
    pub const fn newton_step(&self) -> f64 {
        self.newton_step
    }
}

/// Fits the covariate balancing propensity score to the design `matrix` and
/// the treatment `labels` (1 for the cases), with prior weights `weights`
/// (1 when `None`).
///
/// # Errors
///
/// [`Error::CbpsNeedsIntercept`] when the design has no column named
/// `intercept`, [`Error::InvalidCbps`] for an unusable configuration, and
/// [`Error::Causal`] when the fit fails: a design not of full rank, a group
/// with no weight, a fitted probability of 0 or 1, or a solver that does not
/// converge.
pub(super) fn fit_cbps(
    matrix: &CovariateMatrix,
    labels: &[f64],
    weights: Option<&[f64]>,
    config: &CbpsConfig,
) -> Result<LogisticFit, Error> {
    let n = matrix.n_rows;
    if labels.len() != n
        || weights.is_some_and(|w| w.len() != n)
        || config.max_iterations == 0
        || !(config.gradient_tolerance.is_finite() && config.gradient_tolerance > 0.0)
    {
        return Err(Error::InvalidCbps);
    }
    let intercept = matrix
        .column_names
        .iter()
        .position(|name| name == "intercept")
        .ok_or(Error::CbpsNeedsIntercept)?;
    // A constant column is aliased with the intercept and is dropped.
    let columns: Vec<usize> = (0..matrix.n_cols)
        .filter(|&column| {
            column == intercept || {
                let first = matrix.values.get(column);
                (0..n).any(|row| Some(&matrix.values[row * matrix.n_cols + column]) != first)
            }
        })
        .collect();
    let design = Mat::from_fn(n, columns.len(), |row, j| {
        matrix.values[row * matrix.n_cols + columns[j]]
    });
    let treatment: Vec<bool> = labels.iter().map(|&label| label > 0.5).collect();
    let sample_weight = weights.map(CaseWeights::new).transpose()?;
    let estimand = match config.estimand {
        Estimand::Att => Estimand::Att,
        Estimand::Ate => Estimand::Ate,
        other => {
            return Err(Error::UnsupportedEstimand {
                estimand: other,
                method: "the covariate balancing propensity score",
            });
        }
    };
    let identification = match config.method {
        CbpsMethod::Over => Identification::Over,
        CbpsMethod::Exact => Identification::Exact,
    };
    let fit = Cbps::new(estimand)
        .identification(identification)
        .start(TwoStepStart::Package)
        .tolerance(config.gradient_tolerance)
        .max_iterations(config.max_iterations)
        .fit_data(&CbpsInput {
            treatment: &treatment,
            design: design.as_ref(),
            sample_weight,
        })
        .map_err(|error| Error::Causal(error.into_error()))?;
    let mut coefficients = vec![None; matrix.n_cols];
    for (&column, &value) in columns.iter().zip(fit.estimates()) {
        coefficients[column] = Some(value);
    }
    let linear_predictor: Vec<f64> = (0..n)
        .map(|row| {
            columns
                .iter()
                .zip(fit.estimates())
                .map(|(&column, &b)| matrix.values[row * matrix.n_cols + column] * b)
                .fold(0.0, |sum, term| sum + term)
        })
        .collect();
    let at_boundary = fit
        .propensity()
        .iter()
        .any(|&p| p <= PROBABILITY_BOUND || p >= 1.0 - PROBABILITY_BOUND);
    let aliased_columns = coefficients
        .iter()
        .zip(&matrix.column_names)
        .filter(|(c, _)| c.is_none())
        .map(|(_, name)| name.clone())
        .collect();
    let missing = || Error::InvalidCbps;
    Ok(LogisticFit {
        coefficients,
        linear_predictor,
        probabilities: fit.propensity().to_vec(),
        converged: true,
        iterations: fit.iterations(),
        aliased_columns,
        separated: Vec::new(),
        lambda: None,
        cross_validation: None,
        cbps: Some(CbpsFit {
            j_statistic: fit.objective_fixed().ok_or_else(missing)?,
            logistic_j_statistic: fit.objective_logistic().ok_or_else(missing)?,
            start_scale: fit.start_scale().ok_or_else(missing)?,
            newton_step: fit.newton_step().ok_or_else(missing)?,
        }),
        at_boundary,
    })
}
