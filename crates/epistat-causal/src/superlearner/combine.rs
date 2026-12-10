//! The combination of the learners' cross-validated predictions.

use epistat_core::CaseWeights;
use epistat_kernels::math;
use epistat_linalg::{Mat, MatRef};

use crate::error::{Error, Model, Result, domain, domain_at};
use crate::shared::{check_finite, check_len, compensated};

/// How the learners' cross-validated predictions are combined.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Combination {
    /// Non-negative least squares of the outcome on the predictions, the
    /// coefficients then scaled to sum to 1, `SuperLearner`'s `method.NNLS`.
    /// The risk is the mean squared error.
    LeastSquares,
    /// The non-negative coefficients of the logits of the predictions that
    /// minimise the binomial negative log-likelihood, then scaled to sum to 1,
    /// `SuperLearner`'s `method.NNloglik`. For an outcome in `[0, 1]`. The
    /// risk is the negative log-likelihood.
    LogLikelihood,
}

impl Combination {
    /// The default of an outcome, [`Self::LogLikelihood`] when it is binary
    /// and [`Self::LeastSquares`] otherwise.
    pub(crate) const fn for_binary(binary: bool) -> Self {
        if binary {
            Self::LogLikelihood
        } else {
            Self::LeastSquares
        }
    }
}

/// The weights of the learners and their cross-validated risks.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Combined {
    coefficients: Vec<f64>,
    risk: Vec<f64>,
    iterations: usize,
}

impl Combined {
    /// The coefficient of each learner, at least 0 and summing to 1.
    #[must_use]
    pub fn estimates(&self) -> &[f64] {
        &self.coefficients
    }

    /// The cross-validated risk of each learner: the weighted mean of its loss
    /// over the rows, $\sum w L / \sum w$.
    #[must_use]
    pub fn risk(&self) -> &[f64] {
        &self.risk
    }

    /// The iterations of the solver: the passive-set changes of the least
    /// squares, the Newton steps of the log-likelihood.
    #[must_use]
    pub const fn iterations(&self) -> usize {
        self.iterations
    }
}

/// The coefficients and risks of the learners whose cross-validated
/// predictions are the columns of `predictions`, one row per row of `y`, by
/// `combination`, with the predictions bounded to `[trim, 1 - trim]` before
/// their logits are taken under [`Combination::LogLikelihood`]
/// (`SuperLearner`'s `trimLogit`, by default 0.001). See the module
/// documentation of [`crate::superlearner`].
///
/// # Errors
///
/// [`Error::Input`] for a prediction or outcome that is not finite, lengths
/// that differ, no learners, a `trim` outside `(0, 0.5)`, and under
/// [`Combination::LogLikelihood`] an outcome or prediction outside `[0, 1]`;
/// [`Error::Infeasible`] when every coefficient is 0: for the least squares
/// when the outcome falls as every prediction rises, for the log-likelihood
/// when no learner's logits improve on a probability of 1/2 for everyone; [`Error::SearchFailed`] for
/// a log-likelihood whose Newton steps do not settle.
pub fn combine(
    predictions: MatRef<'_, f64>,
    y: &[f64],
    weight: Option<CaseWeights<'_>>,
    combination: Combination,
    trim: f64,
) -> Result<Combined> {
    let (n, k) = (predictions.nrows(), predictions.ncols());
    check_len("predictions", n, y.len())?;
    epistat_core::check::non_empty("learners", k)?;
    check_finite("outcome", y)?;
    crate::shared::finite_design("predictions", predictions)?;
    let w = crate::shared::case_weights("weight", weight, n)?;
    if !(trim > 0.0 && trim < 0.5) {
        return Err(domain("trim", trim, "(0, 0.5)"));
    }
    let log_likelihood = combination == Combination::LogLikelihood;
    if log_likelihood {
        if let Some(i) = y.iter().position(|&v| !(0.0..=1.0).contains(&v)) {
            return Err(domain_at("outcome", y[i], "[0, 1]", i));
        }
        for j in 0..k {
            if let Some(i) = (0..n).find(|&i| !(0.0..=1.0).contains(&predictions[(i, j)])) {
                return Err(domain_at("predictions", predictions[(i, j)], "[0, 1]", i));
            }
        }
    }
    let total = compensated(w.iter().copied());
    let risk = (0..k)
        .map(|j| {
            compensated((0..n).map(|i| {
                let (z, v) = (predictions[(i, j)], y[i]);
                w[i] * if log_likelihood {
                    cross_entropy(v, z)
                } else {
                    (z - v) * (z - v)
                }
            })) / total
        })
        .collect();
    let (beta, iterations) = if log_likelihood {
        let logits = trimmed_logits(predictions, trim);
        log_likelihood_weights(logits.as_ref(), y, &w)?
    } else {
        let root: Vec<f64> = w.iter().map(|&v| v.sqrt()).collect();
        let a = Mat::from_fn(n, k, |i, j| root[i] * predictions[(i, j)]);
        let b: Vec<f64> = (0..n).map(|i| root[i] * y[i]).collect();
        nnls(a.as_ref(), &b)?
    };
    let sum = compensated(beta.iter().copied());
    if sum.is_nan() || sum <= 0.0 {
        return Err(Error::Infeasible {
            model: Model::Outcome,
            why: "every learner has weight 0 in the combination",
        });
    }
    Ok(Combined {
        coefficients: beta.iter().map(|&b| b / sum).collect(),
        risk,
        iterations,
    })
}

/// $-(y \log z + (1 - y) \log(1 - z))$, with a term of weight 0 left out.
fn cross_entropy(y: f64, z: f64) -> f64 {
    let mut loss = 0.0;
    if y > 0.0 {
        loss -= y * math::ln(z);
    }
    if y < 1.0 {
        loss -= (1.0 - y) * math::ln(1.0 - z);
    }
    loss
}

/// The logits of the predictions bounded to `[trim, 1 - trim]`,
/// `SuperLearner`'s `trimLogit`.
pub(crate) fn trimmed_logits(predictions: MatRef<'_, f64>, trim: f64) -> Mat<f64> {
    let (n, k) = (predictions.nrows(), predictions.ncols());
    let mut out = Mat::zeros(n, k);
    let mut column = Vec::with_capacity(n);
    for j in 0..k {
        column.clear();
        column.extend((0..n).map(|i| {
            let p = predictions[(i, j)].clamp(trim, 1.0 - trim);
            p / (1.0 - p)
        }));
        math::ln_in_place(&mut column);
        for (i, &l) in column.iter().enumerate() {
            out[(i, j)] = l;
        }
    }
    out
}

/// The non-negative least-squares solution of $a x = b$ by the active-set
/// method of Lawson and Hanson, with the number of passive-set changes.
///
/// A column enters the passive set when the gradient $a^\top (b - a x)$ is largest
/// there and above the tolerance $10 \epsilon \max(m, k) \lVert a \rVert_1$; the least-squares
/// solution on the passive set, by QR with column pivoting, is taken when it
/// is positive, and otherwise the step towards it stops at the first
/// coefficient that reaches 0, which leaves the passive set.
pub(crate) fn nnls(a: MatRef<'_, f64>, b: &[f64]) -> Result<(Vec<f64>, usize)> {
    let (m, k) = (a.nrows(), a.ncols());
    let norm1 = (0..k)
        .map(|j| compensated((0..m).map(|i| a[(i, j)].abs())))
        .fold(0.0_f64, f64::max);
    #[expect(clippy::cast_precision_loss, reason = "a count of rows")]
    let tol = 10.0 * f64::EPSILON * m.max(k) as f64 * norm1;
    let mut x = vec![0.0; k];
    let mut passive = vec![false; k];
    let mut changes = 0;
    let limit = 3 * k + 10;
    loop {
        let gradient = gradient(a, b, &x);
        let entering = (0..k)
            .filter(|&j| !passive[j] && gradient[j] > tol)
            .max_by(|&i, &j| gradient[i].total_cmp(&gradient[j]).then(j.cmp(&i)));
        let Some(t) = entering else {
            break;
        };
        passive[t] = true;
        changes += 1;
        loop {
            let s = passive_solution(a, b, &passive)?;
            if (0..k).all(|j| !passive[j] || s[j] > 0.0) {
                x = s;
                break;
            }
            let step = (0..k)
                .filter(|&j| passive[j] && s[j] <= 0.0)
                .map(|j| x[j] / (x[j] - s[j]))
                .fold(f64::INFINITY, f64::min);
            for j in 0..k {
                x[j] += step * (s[j] - x[j]);
                if passive[j] && x[j] <= tol {
                    passive[j] = false;
                    x[j] = 0.0;
                }
            }
            changes += 1;
            if changes > limit {
                return Err(Error::SearchFailed {
                    model: Model::Outcome,
                    iterations: Some(changes),
                });
            }
        }
        if changes > limit {
            return Err(Error::SearchFailed {
                model: Model::Outcome,
                iterations: Some(changes),
            });
        }
    }
    Ok((x, changes))
}

/// $a^\top (b - a x)$.
fn gradient(a: MatRef<'_, f64>, b: &[f64], x: &[f64]) -> Vec<f64> {
    let (m, k) = (a.nrows(), a.ncols());
    let residual: Vec<f64> = (0..m)
        .map(|i| b[i] - compensated((0..k).map(|j| a[(i, j)] * x[j])))
        .collect();
    (0..k)
        .map(|j| compensated((0..m).map(|i| a[(i, j)] * residual[i])))
        .collect()
}

/// The least-squares solution on the passive columns, 0 elsewhere.
fn passive_solution(a: MatRef<'_, f64>, b: &[f64], passive: &[bool]) -> Result<Vec<f64>> {
    let columns: Vec<usize> = (0..passive.len()).filter(|&j| passive[j]).collect();
    let m = a.nrows();
    let sub = Mat::from_fn(m, columns.len(), |i, c| a[(i, columns[c])]);
    let rhs = Mat::from_fn(m, 1, |i, _| b[i]);
    let solution = epistat_linalg::solve::least_squares(sub.as_ref(), rhs.as_ref())
        .map_err(|e| Error::linalg(Model::Outcome, e))?;
    let mut s = vec![0.0; passive.len()];
    for (c, &j) in columns.iter().enumerate() {
        s[j] = solution[(c, 0)];
    }
    Ok(s)
}

/// The non-negative $\beta$ that minimises
/// $-\sum w [y \log p + (1 - y) \log(1 - p)]$,
/// $p = \operatorname{expit}(l \beta)$, by Newton's method from 0 whose steps solve the
/// weighted non-negative least squares of the working response, with the
/// step halved until the loss falls; and the number of steps.
fn log_likelihood_weights(l: MatRef<'_, f64>, y: &[f64], w: &[f64]) -> Result<(Vec<f64>, usize)> {
    const MAX_STEPS: usize = 100;
    const MAX_HALVINGS: usize = 60;
    let (n, k) = (l.nrows(), l.ncols());
    let eta_of = |beta: &[f64]| -> Vec<f64> {
        (0..n)
            .map(|i| compensated((0..k).map(|j| l[(i, j)] * beta[j])))
            .collect()
    };
    let loss_of = |eta: &[f64]| -> f64 {
        let mut p = eta.to_vec();
        math::expit_in_place(&mut p);
        compensated((0..n).map(|i| w[i] * cross_entropy(y[i], p[i])))
    };
    let mut beta = vec![0.0; k];
    let mut eta = vec![0.0; n];
    let mut loss = loss_of(&eta);
    for step in 1..=MAX_STEPS {
        let mut p = eta.clone();
        math::expit_in_place(&mut p);
        let mut root = Vec::with_capacity(n);
        let mut z = Vec::with_capacity(n);
        for i in 0..n {
            let v = p[i] * (1.0 - p[i]);
            if v > 0.0 && w[i] > 0.0 {
                root.push((w[i] * v).sqrt());
                z.push(eta[i] + (y[i] - p[i]) / v);
            } else {
                root.push(0.0);
                z.push(0.0);
            }
        }
        let a = Mat::from_fn(n, k, |i, j| root[i] * l[(i, j)]);
        let b: Vec<f64> = (0..n).map(|i| root[i] * z[i]).collect();
        let (target, _) = nnls(a.as_ref(), &b)?;
        let direction: Vec<f64> = (0..k).map(|j| target[j] - beta[j]).collect();
        let scale = beta.iter().fold(1.0_f64, |m, &b| m.max(b.abs()));
        let size = direction.iter().fold(0.0_f64, |m, &d| m.max(d.abs()));
        if size <= 1e-12 * scale {
            return Ok((beta, step));
        }
        let mut t = 1.0;
        let mut accepted = None;
        for _ in 0..=MAX_HALVINGS {
            let trial: Vec<f64> = (0..k).map(|j| beta[j] + t * direction[j]).collect();
            let trial_eta = eta_of(&trial);
            let trial_loss = loss_of(&trial_eta);
            if trial_loss <= loss {
                accepted = Some((trial, trial_eta, trial_loss));
                break;
            }
            t *= 0.5;
        }
        let Some((next, next_eta, next_loss)) = accepted else {
            // No step lowers the loss: the change is at its rounding.
            return if size <= 1e-8 * scale {
                Ok((beta, step))
            } else {
                Err(Error::SearchFailed {
                    model: Model::Outcome,
                    iterations: Some(step),
                })
            };
        };
        let moved = t * size;
        beta = next;
        eta = next_eta;
        loss = next_loss;
        if moved <= 1e-12 * scale {
            return Ok((beta, step));
        }
    }
    Err(Error::SearchFailed {
        model: Model::Outcome,
        iterations: Some(MAX_STEPS),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nnls_meets_its_optimality_conditions() {
        // Two collinear columns and one that the outcome opposes.
        let a = Mat::from_fn(6, 3, |i, j| {
            let t = i as f64;
            match j {
                0 => 1.0 + t,
                1 => 1.0 + t + 0.01 * (t * t - 2.0),
                _ => 6.0 - t,
            }
        });
        let b: Vec<f64> = (0..6_i32).map(|i| 2.0 + 1.5 * f64::from(i)).collect();
        let (x, _) = nnls(a.as_ref(), &b).unwrap();
        let g = gradient(a.as_ref(), &b, &x);
        for j in 0..3 {
            assert!(x[j] >= 0.0);
            if x[j] > 0.0 {
                assert!(g[j].abs() < 1e-10, "{g:?}");
            } else {
                assert!(g[j] <= 1e-10, "{g:?}");
            }
        }
    }
}
