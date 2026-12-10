//! Newton's method for a concave log likelihood with an analytic Hessian,
//! damped where the Hessian is not negative definite and with step halving.
//!
//! At $\theta$ with gradient $g$ and information $A = -H$, the step $d$ solves
//! $(A + \lambda D) d = g$, $D$ the diagonal of $A$ floored at 1, with
//! $\lambda = 0$ where $A$ has a Cholesky factor and otherwise the smallest of
//! $10^{-8}, 10^{-7}, \dots$ that gives one. The step is halved until the log
//! likelihood does not decrease. The iteration stops when the Newton decrement
//! $g^\top A^{-1} g$, the squared distance to the maximum in standard errors of a
//! quadratic model, is below the tolerance at an undamped step, after taking
//! that step. The covariance is $A^{-1}$ at the last point.
//!
//! # Rounding
//!
//! The log likelihood is a sum over rows, and its computed value is within
//! $\rho = m \varepsilon \sum_i \lvert t_i \rvert$ of the exact one for $m$
//! terms $t_i$ (see [`sum_rounding`]). Two computed values can therefore
//! differ by up to $2 \rho$ through rounding alone, which at $10^7$ rows is far
//! above the rise $g^\top A^{-1} g / 2$ that a step near the maximum makes.
//! Comparing values there
//! would halve good steps on noise and stall the iteration short of a
//! decrement the gradient, whose rounding is far smaller, can still reach.
//! So an undamped full step whose predicted rise is within $2 \rho$ and whose
//! value falls by no more than $2 \rho$ is taken on the quadratic model rather
//! than halved; when the decrement is already below the tolerance, the
//! iteration stops at the point before that step, as it does when no halved
//! step rises either. The comparison decides only where it can, and the
//! stopping rule is unchanged.

use epistat_linalg::cholesky::{Pivot, cholesky_lower_in_place};
use epistat_linalg::small::{cholesky_inverse, cholesky_solve};

use crate::Error;

/// The log likelihood, its gradient and the information $-H$, row-major.
pub(crate) struct Derivatives {
    pub value: f64,
    /// A bound on the rounding error of `value`, from [`sum_rounding`].
    pub rounding: f64,
    pub gradient: Vec<f64>,
    pub information: Vec<f64>,
}

/// The point Newton's method stopped at.
pub(crate) struct Maximum {
    pub parameters: Vec<f64>,
    pub value: f64,
    /// $A^{-1}$ at `parameters`, row-major, `None` where $A$ has no Cholesky
    /// factor.
    pub covariance: Option<Vec<f64>>,
    pub iterations: usize,
    pub converged: bool,
}

/// A bound on the rounding error of a computed sum of `terms` terms whose
/// absolute values add to `magnitude`: `terms` times $\varepsilon$ times
/// `magnitude`, with $\varepsilon$ the machine epsilon.
///
/// Added in any order, one by one or in blocks, a sum of $m$ computed terms
/// is within $(m - 1) u \sum_i \lvert t_i \rvert$ of their exact sum to first
/// order, with $u = \varepsilon / 2$ the unit roundoff, since each term passes
/// through at most $m - 1$ additions (Higham, Accuracy and Stability of
/// Numerical Algorithms, 2nd ed., 2002, section 4.2). The bound
/// $m \varepsilon \sum_i \lvert t_i \rvert$ leaves a further
/// $(m + 1) u \lvert t_i \rvert$ for the error of each term's own computation.
#[expect(
    clippy::cast_precision_loss,
    reason = "a count of terms, exact below 2^53"
)]
pub(crate) fn sum_rounding(terms: usize, magnitude: f64) -> f64 {
    terms as f64 * f64::EPSILON * magnitude
}

/// Whether two computed values, each within `rounding` of its exact value,
/// can differ by `change` through rounding alone.
pub(crate) fn within_rounding(change: f64, rounding: f64) -> bool {
    change.abs() <= 2.0 * rounding
}

/// Whether a step that changes the computed value by `change`, where the
/// quadratic model predicts a rise of `rise`, is taken: when the value does
/// not fall, or when the predicted rise and the fall are both within what
/// rounding explains, so that comparing the values cannot judge the step.
pub(crate) fn step_taken(change: f64, rise: f64, rounding: f64) -> bool {
    change >= 0.0 || (within_rounding(rise, rounding) && within_rounding(change, rounding))
}

/// The lower Cholesky factor of
/// $a + \lambda \operatorname{diag}(\max(a_{jj}, 1))$ for the smallest
/// $\lambda$ in $0, 10^{-8}, 10^{-7}, \dots, 10^{8}$ that has one, with whether
/// $\lambda$ was 0.
/// Each is factorised in place in a copy, by tiles when `k` is large.
fn damped_factor(a: &[f64], k: usize) -> Option<(Vec<f64>, bool)> {
    let mut l = a.to_vec();
    if cholesky_lower_in_place(&mut l, k, Pivot::Strict).is_some() {
        return Some((l, true));
    }
    let mut lambda = 1e-8;
    while lambda <= 1e8 {
        let mut damped = a.to_vec();
        for j in 0..k {
            damped[j * k + j] += lambda * a[j * k + j].max(1.0);
        }
        if cholesky_lower_in_place(&mut damped, k, Pivot::Strict).is_some() {
            return Some((damped, false));
        }
        lambda *= 10.0;
    }
    None
}

/// Maximises the function whose value `value` and derivatives `derivatives`
/// give, from `start`. Each returns `None` outside the function's domain, and
/// the value of `derivatives` is that of `value` to the bit.
///
/// Each step forms the derivatives at the full step and takes it on their
/// value, so an accepted full step costs one evaluation of `derivatives`;
/// `value` is called only for the halved steps, and `derivatives` again at
/// the one accepted.
pub(crate) fn newton(
    value: impl Fn(&[f64]) -> Option<f64>,
    derivatives: impl Fn(&[f64]) -> Option<Derivatives>,
    start: Vec<f64>,
    tolerance: f64,
    max_iterations: usize,
) -> Result<Maximum, Error> {
    let k = start.len();
    let mut theta = start;
    let mut current = derivatives(&theta).ok_or(Error::NoValidStart)?;
    let mut converged = false;
    let mut iterations = 0;
    while iterations < max_iterations {
        iterations += 1;
        let (factor, plain) = damped_factor(&current.information, k).ok_or(Error::Singular)?;
        let mut step = current.gradient.clone();
        cholesky_solve(&factor, k, &mut step)?;
        let decrement: f64 = step.iter().zip(&current.gradient).map(|(d, g)| d * g).sum();
        let last = plain && decrement <= tolerance;
        // The rise the quadratic model predicts for the full step, which a
        // damped step does not have.
        let rise = if plain {
            decrement / 2.0
        } else {
            f64::INFINITY
        };
        let mut scale = 1.0;
        let mut accepted = None;
        for halving in 0..60 {
            let trial: Vec<f64> = theta
                .iter()
                .zip(&step)
                .map(|(t, d)| t + scale * d)
                .collect();
            if halving == 0 {
                // The full step is usually taken, so its derivatives are
                // formed at once and its value read from them.
                if let Some(d) = derivatives(&trial) {
                    let change = d.value - current.value;
                    if step_taken(change, rise, current.rounding.max(d.rounding)) {
                        // A step that falls within rounding is taken short of
                        // the tolerance; at it the point is kept.
                        if change >= 0.0 || !last {
                            accepted = Some((trial, d));
                        }
                        break;
                    }
                } else if value(&trial).is_some_and(|v| v >= current.value) {
                    return Err(Error::StepHalving);
                }
            } else if value(&trial).is_some_and(|v| v >= current.value) {
                let d = derivatives(&trial).ok_or(Error::StepHalving)?;
                accepted = Some((trial, d));
                break;
            }
            scale /= 2.0;
        }
        // When no step increases the function, it is at the maximum to
        // rounding if the decrement is already below the tolerance.
        let Some((trial, next)) = accepted else {
            converged = last;
            break;
        };
        theta = trial;
        current = next;
        if last {
            converged = true;
            break;
        }
    }
    let mut information = current.information;
    let covariance = cholesky_lower_in_place(&mut information, k, Pivot::Strict)
        .map(|()| cholesky_inverse(&information, k))
        .transpose()?;
    Ok(Maximum {
        parameters: theta,
        value: current.value,
        covariance,
        iterations,
        converged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use epistat_kernels::math;

    #[test]
    fn a_quadratic_is_maximised_in_one_step() {
        // l = -(x - 1)^2 - 2 (y + 3)^2 - (x - 1)(y + 3)
        let value = |t: &[f64]| {
            let (a, b) = (t[0] - 1.0, t[1] + 3.0);
            Some(-a * a - 2.0 * b * b - a * b)
        };
        let derivatives = |t: &[f64]| {
            let (a, b) = (t[0] - 1.0, t[1] + 3.0);
            Some(Derivatives {
                value: -a * a - 2.0 * b * b - a * b,
                rounding: 0.0,
                gradient: vec![-2.0 * a - b, -4.0 * b - a],
                information: vec![2.0, 1.0, 1.0, 4.0],
            })
        };
        let max = newton(value, derivatives, vec![5.0, 5.0], 1e-12, 20).unwrap();
        assert!(max.converged);
        assert!((max.parameters[0] - 1.0).abs() < 1e-12);
        assert!((max.parameters[1] + 3.0).abs() < 1e-12);
        assert!(max.iterations <= 2);
        let cov = max.covariance.unwrap();
        assert!((cov[0] - 4.0 / 7.0).abs() < 1e-14);
    }

    #[test]
    fn a_step_that_overshoots_is_halved() {
        // l = -cosh(x) - y^2 from a start where the full Newton step in x
        // lands further from the maximum.
        let value = |t: &[f64]| Some(-math::cosh(t[0]) - t[1] * t[1]);
        let derivatives = |t: &[f64]| {
            Some(Derivatives {
                value: -math::cosh(t[0]) - t[1] * t[1],
                rounding: 0.0,
                gradient: vec![-math::sinh(t[0]), -2.0 * t[1]],
                information: vec![math::cosh(t[0]), 0.0, 0.0, 2.0],
            })
        };
        let max = newton(value, derivatives, vec![4.0, 1.0], 1e-14, 50).unwrap();
        assert!(max.converged);
        assert!(max.parameters[0].abs() < 1e-7);
    }

    #[test]
    fn steps_within_the_rounding_of_the_value_are_taken() {
        // l = -(x - 1)^2 - (y - 2)^2 computed with an error of up to 1e-6,
        // as a sum of many rows has, here +1e-6 at the start and -1e-6
        // elsewhere, and exact derivatives. Every step from the start lowers
        // the computed value, but by no more than the error explains, so the
        // full step is taken on the quadratic model.
        let start = [1.0001, 2.0001];
        let computed = |t: &[f64]| {
            let error = if t == start { 1e-6 } else { -1e-6 };
            -(t[0] - 1.0) * (t[0] - 1.0) - (t[1] - 2.0) * (t[1] - 2.0) + error
        };
        let value = |t: &[f64]| Some(computed(t));
        let derivatives = |t: &[f64]| {
            Some(Derivatives {
                value: computed(t),
                rounding: 1e-6,
                gradient: vec![-2.0 * (t[0] - 1.0), -2.0 * (t[1] - 2.0)],
                information: vec![2.0, 0.0, 0.0, 2.0],
            })
        };
        let max = newton(value, derivatives, start.to_vec(), 1e-20, 10).unwrap();
        assert!(max.converged);
        assert!((max.parameters[0] - 1.0).abs() < 1e-12);
        assert!((max.parameters[1] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn a_step_whose_derivatives_fail_is_an_error() {
        // l = -(x - 1)^2, whose derivatives are refused beyond x = 0.5 while
        // its value is not: the full step from 0 reaches 1.
        let value = |t: &[f64]| Some(-(t[0] - 1.0) * (t[0] - 1.0));
        let derivatives = |t: &[f64]| {
            (t[0] <= 0.5).then(|| Derivatives {
                value: -(t[0] - 1.0) * (t[0] - 1.0),
                rounding: 0.0,
                gradient: vec![-2.0 * (t[0] - 1.0)],
                information: vec![2.0],
            })
        };
        let result = newton(value, derivatives, vec![0.0], 1e-12, 20);
        assert!(matches!(result, Err(Error::StepHalving)));
    }
}
