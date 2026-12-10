//! Maximum-likelihood logistic regression, through `epistat_glm`.
//!
//! # Convergence
//!
//! The iterations are those of R's `glm`, which takes full Newton steps and
//! stops when the deviance $D$ changes by less than $\epsilon (\lvert D \rvert + 0.1)$.
//! When the covariates separate the arms, or nearly do, a step can overshoot
//! to coefficients of about `1e15`. Every fitted value is then 0 or 1, some of
//! them on the wrong side, the deviance cannot change any more, and `glm`
//! reports convergence far above the minimum. The inverse information at such
//! a point has entries of `1e6` to `1e15`, which an influence function formed
//! with it can take over.
//!
//! A fit is therefore converged here only if its score also allows it. The
//! second derivative of the log-likelihood along column $j$ is at most
//! $\sum_i w_i x_{ij}^2 / 4$ in size, because $\mu (1 - \mu) \le 1/4$ \[1\].
//! With $s_j = \sum_i w_i x_{ij} (y_i - \mu_i)$ the score of the column,
//! changing coefficient $j$ alone lowers the deviance by at least
//!
//! $$
//! \frac{4 s_j^2}{\sum_i w_i x_{ij}^2},
//! $$
//!
//! a lower bound on the distance to the minimum that needs no matrix inverse
//! and does not depend on the column's units. An iteration that has converged
//! by `glm`'s rule, and contracts the distance by a factor of two or more per
//! step, is within $\epsilon (\lvert D \rvert + 0.1)$ of the minimum. Newton
//! steps contract quadratically near a maximum and by the factor $e$ along a
//! separating direction. So a fit whose bound exceeds
//! $\epsilon (\lvert D \rvert + 0.1)$ for some column has not converged.
//! $\epsilon$ is taken as at least the machine
//! epsilon, the relative precision of the deviance.
//!
//! A separated fit that follows the likelihood to its limit passes: its
//! score goes to 0 with its deviance.
//!
//! # References
//!
//! 1. Böhning D, Lindsay BG. Monotonicity of quadratic-approximation
//!    algorithms. Ann Inst Stat Math. 1988;40(4):641-63.

use std::collections::HashMap;

use epistat_core::{
    CaseWeights, Classify, Concept, Concern, Diagnostics, FitPolicy, Refusal, Separation,
};
use epistat_glm::engine::GlmData;
use epistat_glm::{Error as GlmError, Glm, Link};
use epistat_kernels::math;
use epistat_linalg::{Attempt, solve};
use epistat_linalg::{Mat, MatRef};
use epistat_stats::sum::{compensated, lanes};

/// The coefficients of a logistic fit and how the iterations ended.
#[derive(Debug, Clone)]
pub struct LogitFit {
    /// One per column of the design. A column that is a combination of the
    /// columns before it is aliased and has coefficient 0, which leaves the
    /// fitted values as they are.
    pub coefficients: Vec<f64>,
    pub iterations: usize,
    /// Whether the relative change in the deviance fell below the tolerance
    /// at the maximum of the likelihood, by the rule of the
    /// [module documentation](self#convergence).
    pub converged: bool,
}

/// The logit fit of `treated` (0 or 1) on `design`, with optional prior
/// weights, as R's `glm(family = binomial)` does it with its `epsilon` set to
/// `tolerance` and `maxit` to `max_iterations`.
///
/// `separation` says whether a design that separates the arms is fitted, as
/// R does, or refused; the check runs before the fit only when it is
/// refused. Convergence is judged here, by the rule of the
/// [module documentation](self#convergence), so glm's own flag is read and
/// not refused.
///
/// # Errors
/// Returns the [`GlmError`] of the weights, of the data or of the fit, and
/// [`GlmError::Refused`] with [`Concept::Separation`] for a separated design
/// that `separation` refuses.
pub fn fit_logit(
    design: MatRef<'_, f64>,
    treated: &[f64],
    weights: Option<&[f64]>,
    tolerance: f64,
    max_iterations: usize,
    separation: Separation,
) -> Result<LogitFit, GlmError> {
    let model = Glm::binomial(Link::Logit)
        .tolerance(tolerance)
        .max_iterations(max_iterations)
        .policy(
            FitPolicy::strict()
                .accept_non_convergence()
                .separation(separation),
        );
    let builder = GlmData::builder(design, treated);
    let builder = match weights {
        Some(weights) => builder.weights(CaseWeights::new(weights)?),
        None => builder,
    };
    let fit = model.fit_data(&builder.build()?)?;
    let weight = |row: usize| weights.map_or(1.0, |weights| weights[row]);
    let estimates = fit.estimates();
    let fitted = fit.fitted();
    let converged = fit.converged()
        && score_allows_maximum(
            design,
            weight,
            |row| weight(row) * (treated[row] - fitted[row]),
            |col| estimates[col].is_some(),
            fit.deviance(),
            tolerance,
        );
    Ok(LogitFit {
        coefficients: estimates.iter().map(|value| value.unwrap_or(0.0)).collect(),
        iterations: fit.iterations(),
        converged,
    })
}

/// Whether an error of [`fit_logit`] is the refusal of a separated design.
pub fn is_separation(error: &GlmError) -> bool {
    error.code() == Concept::Separation
}

/// Whether no column's score shows that the deviance can still fall by more
/// than $\text{tolerance} \cdot (\lvert \text{deviance} \rvert + 0.1)$; see the
/// [module documentation](self#convergence).
///
/// `weight` is the weight of a row and `residual` its weighted residual
/// $w (y - \mu)$. Columns outside the model, `in_model` false, do not count.
fn score_allows_maximum(
    design: MatRef<'_, f64>,
    weight: impl Fn(usize) -> f64,
    residual: impl Fn(usize) -> f64,
    in_model: impl Fn(usize) -> bool,
    deviance: f64,
    tolerance: f64,
) -> bool {
    let p = design.ncols();
    let (mut score, mut squares) = (vec![0.0; p], vec![0.0; p]);
    for row in 0..design.nrows() {
        let (w, r) = (weight(row), residual(row));
        for col in 0..p {
            let x = design[(row, col)];
            score[col] += r * x;
            squares[col] += w * x * x;
        }
    }
    let allowed = tolerance.max(f64::EPSILON) * (deviance.abs() + 0.1);
    (0..p)
        .filter(|&col| in_model(col))
        .all(|col| 4.0 * score[col] * score[col] <= allowed * squares[col])
}

/// The unweighted logit fit of rows that repeat, with R's iterates.
///
/// Rows with the same design row are collapsed to one row with a count and a
/// number of successes. Grouped and ungrouped IRLS take the same steps, but
/// the grouped deviance lacks the saturated term of the ungrouped one, so
/// `glm`'s test
/// $\lvert D - D_{\text{old}} \rvert / (\lvert D \rvert + 0.1) < \epsilon$
/// would stop at another iteration. This fit takes the first step from R's
/// starting means $(y + 0.5) / 2$, then steps with [`Glm::fit`] from the
/// coefficients so far, and applies the test to the ungrouped deviance. It therefore stops at the
/// iteration `glm` stops at on the ungrouped rows, and gives the same
/// coefficients. Step halving in a step is limited to one halving.
///
/// # Errors
/// Returns the [`GlmError`] of a step, or of the ungrouped fit that replaces
/// this one when the first step cannot be solved.
pub fn fit_logit_collapsed(
    design: MatRef<'_, f64>,
    treated: &[f64],
    tolerance: f64,
    max_iterations: usize,
    separation: Separation,
) -> Result<LogitFit, GlmError> {
    if !separation.accepts() {
        let data = GlmData::builder(design, treated).build()?;
        let check = epistat_glm::separation::check(&data)?;
        if check.separated() {
            let diagnostics = Diagnostics::new(FitPolicy::strict().separation(separation).into())
                .with_separation(Vec::new());
            return Err(GlmError::from(Refusal::new(
                Concern::Separation,
                crate::error::ORIGIN,
                diagnostics,
            )));
        }
    }
    let (grouped, counts, successes) = group_rows(design, treated);
    let (groups, p) = (grouped.nrows(), grouped.ncols());
    let shares: Vec<f64> = (0..groups).map(|g| successes[g] / counts[g]).collect();
    let fallback = || {
        fit_logit(
            design,
            treated,
            None,
            tolerance,
            max_iterations,
            Separation::Accept,
        )
    };

    // The first step, from the starting means: W = 3/16 for every row and
    // z = +-(ln 3 + 4/3) by the response.
    let c = math::ln(3.0_f64) + 4.0 / 3.0;
    let w0 = 0.1875;
    let weights: Vec<f64> = counts.iter().map(|n| w0 * n).collect();
    let Ok(gram) = epistat_linalg::weighted_gram(grouped.as_ref(), &weights) else {
        return fallback();
    };
    let z: Vec<f64> = (0..groups)
        .map(|g| c * (2.0 * successes[g] - counts[g]) / counts[g])
        .collect();
    let Ok(rhs) = epistat_linalg::weighted_xtz(grouped.as_ref(), &weights, &z) else {
        return fallback();
    };
    let Ok(first) = solve(gram.as_ref(), rhs.as_ref(), &Attempt::SYMMETRIC) else {
        return fallback();
    };
    let mut beta: Vec<f64> = (0..p).map(|j| first.x[(j, 0)]).collect();

    let total: f64 = lanes::sum(&counts);
    let mut previous = total * 2.0 * math::ln(4.0_f64 / 3.0);
    // One IRLS step at a time; the loop judges convergence and the
    // separation was checked above, so each step accepts both.
    let model = Glm::binomial(Link::Logit).max_iterations(1_usize).policy(
        FitPolicy::strict()
            .accept_non_convergence()
            .accept_separation(),
    );
    for iteration in 1..=max_iterations {
        if iteration > 1 {
            let data = GlmData::builder(grouped.as_ref(), &shares)
                .weights(CaseWeights::new(&counts)?)
                .start(&beta)
                .build()?;
            let step = model.fit_data(&data)?;
            beta = step
                .estimates()
                .iter()
                .map(|value| value.unwrap_or(0.0))
                .collect();
        }
        let deviance = ungrouped_deviance(grouped.as_ref(), &beta, &counts, &successes);
        if !deviance.is_finite() {
            return fallback();
        }
        if (deviance - previous).abs() / (deviance.abs() + 0.1) < tolerance {
            let converged = score_allows_maximum(
                grouped.as_ref(),
                |g| counts[g],
                |g| successes[g] - counts[g] * fitted_mean(grouped.as_ref(), g, &beta),
                |_| true,
                deviance,
                tolerance,
            );
            return Ok(LogitFit {
                coefficients: beta,
                iterations: iteration,
                converged,
            });
        }
        previous = deviance;
    }
    Ok(LogitFit {
        coefficients: beta,
        iterations: max_iterations,
        converged: false,
    })
}

/// $-2 \sum_g \lbrace s_g \log \mu_g + (n_g - s_g) \log(1 - \mu_g) \rbrace$,
/// the deviance of the ungrouped rows, at the means of [`fitted_mean`].
fn ungrouped_deviance(grouped: MatRef<'_, f64>, beta: &[f64], n: &[f64], s: &[f64]) -> f64 {
    let mut total = 0.0;
    for g in 0..grouped.nrows() {
        let mu = fitted_mean(grouped, g, beta);
        total += s[g] * math::ln(mu) + (n[g] - s[g]) * math::ln(1.0 - mu);
    }
    -2.0 * total
}

/// The fitted mean of row `g`, kept off 0 and 1 by machine epsilon as R's
/// logit inverse does.
fn fitted_mean(grouped: MatRef<'_, f64>, g: usize, beta: &[f64]) -> f64 {
    let eta = compensated((0..grouped.ncols()).map(|j| grouped[(g, j)] * beta[j]));
    let odds = if eta < -30.0 {
        f64::EPSILON
    } else if eta > 30.0 {
        1.0 / f64::EPSILON
    } else {
        math::exp(eta)
    };
    (odds / (1.0 + odds)).clamp(f64::EPSILON, 1.0 - f64::EPSILON)
}

fn normalized_bits(value: f64) -> u64 {
    if value == 0.0 {
        0.0f64.to_bits()
    } else {
        value.to_bits()
    }
}

/// The distinct design rows, with the number of rows and of successes of each.
fn group_rows(design: MatRef<'_, f64>, treated: &[f64]) -> (Mat<f64>, Vec<f64>, Vec<f64>) {
    let p = design.ncols();
    let mut index = HashMap::<Vec<u64>, usize>::new();
    let mut rows = Vec::<Vec<f64>>::new();
    let (mut counts, mut successes) = (Vec::<f64>::new(), Vec::<f64>::new());
    let mut key = vec![0_u64; p];
    for row in 0..design.nrows() {
        for col in 0..p {
            key[col] = normalized_bits(design[(row, col)]);
        }
        let group = *index.entry(key.clone()).or_insert_with(|| {
            rows.push((0..p).map(|col| design[(row, col)]).collect());
            counts.push(0.0);
            successes.push(0.0);
            rows.len() - 1
        });
        counts[group] += 1.0;
        if treated[row] > 0.5 {
            successes[group] += 1.0;
        }
    }
    let grouped = Mat::from_fn(rows.len(), p, |row, col| rows[row][col]);
    (grouped, counts, successes)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOLERANCE: f64 = 1e-8;

    /// Both fits of four treated rows, then four comparison rows, on an
    /// intercept and `columns`.
    fn fits(columns: &[[f64; 8]]) -> [LogitFit; 2] {
        let design = Mat::from_fn(8, columns.len() + 1, |row, col| {
            if col == 0 { 1.0 } else { columns[col - 1][row] }
        });
        let treated = [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        [
            fit_logit(
                design.as_ref(),
                &treated,
                None,
                TOLERANCE,
                200,
                epistat_core::Separation::Accept,
            )
            .expect("fit"),
            fit_logit_collapsed(
                design.as_ref(),
                &treated,
                TOLERANCE,
                200,
                epistat_core::Separation::Accept,
            )
            .expect("fit"),
        ]
    }

    #[test]
    fn a_step_that_overshot_has_not_converged() {
        // R's `glm` reports convergence here at a deviance of 144, where the
        // intercept alone gives 11.1 and separation the infimum 0.
        for fit in fits(&[
            [4.0, 2.0, 7.0, 0.0, 6.0, 5.0, 5.0, 8.0],
            [2.0, 2.0, 2.0, 4.0, 3.0, 2.0, 5.0, 2.0],
            [9.0, 0.0, 1.0, 7.0, 5.0, 7.0, 4.0, 7.0],
        ]) {
            assert!(fit.iterations < 200);
            assert!(fit.coefficients.iter().any(|b| b.abs() > 1e12));
            assert!(!fit.converged);
        }
    }

    #[test]
    fn a_separated_fit_at_its_limit_has_converged() {
        for fit in fits(&[[5.0, 6.0, 7.0, 8.0, 1.0, 2.0, 3.0, 4.0]]) {
            assert!(fit.coefficients[1] > 10.0 && fit.coefficients[1] < 1e3);
            assert!(fit.converged);
        }
    }

    #[test]
    fn the_rule_does_not_depend_on_the_units_of_a_column() {
        for scale in [1e-6, 1.0, 1e6] {
            let x = [1.0, 4.0, 5.0, 7.0, 0.0, 2.0, 3.0, 6.0].map(|x| x * scale);
            for fit in fits(&[x]) {
                assert!(fit.converged, "{scale}");
            }
        }
    }
}
