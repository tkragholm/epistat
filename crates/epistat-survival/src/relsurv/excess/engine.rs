//! The engine forms of [`excess`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// The settings of [`excess_hazard`].
#[derive(Clone, Debug, PartialEq)]
pub struct ExcessOptions {
    /// The cut points of the follow-up intervals, finite and strictly
    /// increasing from 0, at least two. Interval `k` is $(c_k, c_{k+1}]$ for the cut points $c$
    /// and follow-up beyond the last cut is not used.
    pub cuts: Vec<f64>,
    /// Whether the records are summed into cells of the same interval and
    /// covariate values before the fit, as Dickman et al. (2004) fit grouped
    /// data. Without it each record, a stretch of follow-up in one interval and
    /// one cell of the rate table, is a cell of its own, as `popEpi::relpois`
    /// fits split data. The two likelihoods differ, since
    /// $\log\bigl(\sum d^{\ast} + \sum y e^{\eta}\bigr)$ is not a sum over the records.
    pub aggregate: bool,
    /// Convergence is declared when the decrement
    /// $U^\top J^{-1} U$ is at most `tolerance` times $1 + \lvert \ell \rvert$, with $U$ the score,
    /// $J$ the information of the step and $\ell$ the log likelihood.
    pub tolerance: f64,
    /// The most iterations.
    pub max_iterations: usize,
    /// What the fit accepts of a result it flags: a fit that did not
    /// converge is refused by default.
    pub policy: FitPolicy,
    /// The level of the intervals of the coefficient table.
    pub level: Level,
}

/// Fits the piecewise-constant excess hazard model of Dickman et al. (2004)
/// by Newton's method.
///
/// Each row of `data` is cut at the cut points of `opts` and at the cuts of
/// the rate table, and a record has person-time $y$, an event indicator $d$
/// and the expected events $d^{\ast} = y \lambda^{\ast}$ of its reference hazard. The
/// events of a cell are Poisson with mean
/// $\mu = d^{\ast} + y \exp(\eta)$ with $\eta = \alpha_k + x^\top \beta$, the log excess hazard
/// of the interval plus the covariates. $x$ is the design, one row for each
/// row of `data` and one column for each covariate, with no intercept, since
/// each interval has its own. The estimand is the log excess hazard $\alpha_k$ of
/// each interval and the log ratios $\beta$ of the covariates, with the
/// inverse of the Fisher information at the estimate as the covariance
/// (Esteve et al. 1990 and Dickman et al. 2004, references \[6\] and \[2\] of
/// [`crate::relsurv`]).
///
/// # Errors
///
/// An input error for cut points that are not finite and strictly
/// increasing from 0, columns of other lengths than the data, covariates that
/// are not finite, expected hazards for another number of rows, follow-up
/// beyond what `expected` covers, weights other than 0 and 1, a status with
/// several event codes, no person-time, and an information matrix that is
/// singular, as with a constant or collinear covariate, each as
/// [`FitError::Failed`]; [`FitError::Refused`] with the fit when it did not
/// converge and [`ExcessOptions::policy`] does not accept it.
pub fn excess_hazard(
    data: &SurvData<'_>,
    x: MatRef<'_, f64>,
    expected: &ExpectedHazard,
    opts: &ExcessOptions,
) -> core::result::Result<ExcessFit, FitError<ExcessFit, Error>> {
    let fit = excess_unchecked(data, x, expected, opts)?;
    crate::bind::settle(fit, |fit| &mut fit.diagnostics, opts.policy)
}
