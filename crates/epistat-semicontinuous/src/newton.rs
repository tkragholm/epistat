//! Newton's method for the Tweedie model with log link, $1 \le p \le 2$, the
//! gamma model at $p = 2$ among them.
//!
//! # Algorithm
//!
//! Fisher scoring solves with the expected information. Where the observed
//! curvature of the deviance along some direction is $k$ times the expected
//! one, a step multiplies the distance from the maximum in that direction by
//! $1 - k$. With few rows and dispersed outcomes $k$ can be near 2 or above it,
//! and the iteration swings around the maximum without settling. Newton's
//! method solves with the observed information
//!
//! $$
//! \begin{aligned}
//! H &= X^\top \operatorname{diag}(h) X + R, & h_i &= w_i \left[ (p - 1) y_i \mu_i^{1 - p} + (2 - p) \mu_i^{2 - p} \right], \cr
//! d &= H^{-1} (X^\top u - R b), & u_i &= w_i (y_i - \mu_i) \mu_i^{1 - p},
//! \end{aligned}
//! $$
//!
//! with $R$ the ridge $\lambda$ on the diagonal but the intercept's, and
//! converges quadratically. Every $h_i$ is at least 0, so the deviance is
//! convex in the coefficients and $d$ lowers it. A step is halved until the
//! deviance, ridge penalty $\lambda \sum_{j \ge 1} b_j^2$ included, falls by at
//! least [`SUFFICIENT_DECREASE`] of what its slope promises, up to rounding.
//! The deviance is computed up to a constant that does not depend on the
//! coefficients, as
//!
//! $$
//! 2 \sum_i w_i \left[ g(2 - p, \eta_i) - y_i \thinspace g(1 - p, \eta_i) \right], \qquad g(a, e) = \frac{\exp(a e) - 1}{a},
//! $$
//!
//! with $g(0, e) = e$, which holds for every $p$ from 1 to 2.
//!
//! Both methods have the same maximum. Fisher scoring comes first because its
//! information does not change between iterations for the gamma model, and it
//! settles in a few steps on most data.
//!
//! # References
//!
//! - Nocedal J, Wright SJ. Numerical Optimization. 2nd ed. Springer; 2006.
//!   Sections 3.1 and 3.3.

use epistat_glm::fit::{coefficient_change, promised_decrease};
use epistat_linalg::{Attempt, MatRef, matvec_into, row_scaled_gram, xtv};

use crate::data::column;
use crate::glm_part::SUFFICIENT_DECREASE;
use epistat_kernels::math;

/// The change of a deviance that rounding can make, relative to the sum of the sizes
/// of its terms.
const ROUNDING: f64 = 1e-12;

/// The most halvings of one step.
const MAX_HALVINGS: usize = 60;

/// $(\exp(a e) - 1) / a$, and its limit $e$ at $a = 0$.
fn power_term(a: f64, e: f64) -> f64 {
    if a == 0.0 { e } else { math::exp_m1(a * e) / a }
}

/// The linear predictor of some coefficients, with the penalised deviance up to a
/// constant and the sum of the sizes of its terms.
struct Point {
    eta: Vec<f64>,
    criterion: f64,
    size: f64,
}

/// The model Newton's method fits, on a design of full rank whose column 0 is the
/// intercept when there is a ridge.
#[derive(Clone, Copy)]
pub(crate) struct Problem<'a> {
    pub x: MatRef<'a, f64>,
    pub y: &'a [f64],
    pub weights: &'a [f64],
    pub power: f64,
    /// The ridge on every coefficient but the first.
    pub ridge: f64,
    /// The root mean square of each column ([`epistat_glm::fit::column_scales`]).
    pub scales: &'a [f64],
}

impl Problem<'_> {
    fn at(&self, beta: &[f64]) -> Point {
        let mut eta = vec![0.0; self.y.len()];
        matvec_into(&mut eta, self.x, column(beta));
        let (mut criterion, mut size) = (0.0, 0.0);
        for ((&e, &y), &w) in eta.iter().zip(self.y).zip(self.weights) {
            if w == 0.0 {
                continue;
            }
            let mean = 2.0 * w * power_term(2.0 - self.power, e);
            let outcome = 2.0 * w * y * power_term(1.0 - self.power, e);
            criterion += mean - outcome;
            size += mean.abs() + outcome.abs();
        }
        let penalty = self.ridge * beta.iter().skip(1).map(|b| b * b).sum::<f64>();
        Point {
            eta,
            criterion: criterion + penalty,
            size: size + penalty,
        }
    }

    /// The coefficients at the maximum from `start`, and the steps taken, or `None`
    /// when the observed information is singular or `max_iterations` steps do not
    /// bring the coefficient change below `tolerance`.
    pub(crate) fn solve(
        &self,
        start: &[f64],
        tolerance: f64,
        max_iterations: usize,
    ) -> Option<(Vec<f64>, usize)> {
        let p = self.x.ncols();
        let mut beta = start.to_vec();
        let mut point = self.at(&beta);
        for iteration in 1..=max_iterations {
            if !point.criterion.is_finite() {
                return None;
            }
            let (score, curvature): (Vec<f64>, Vec<f64>) = point
                .eta
                .iter()
                .zip(self.y)
                .zip(self.weights)
                .map(|((&e, &y), &w)| {
                    let outcome = y * math::exp((1.0 - self.power) * e);
                    let mean = math::exp((2.0 - self.power) * e);
                    let curvature = (self.power - 1.0) * outcome + (2.0 - self.power) * mean;
                    (w * (outcome - mean), w * curvature)
                })
                .unzip();
            let mut information = row_scaled_gram(self.x, |i| curvature[i].sqrt());
            let mut gradient = xtv(self.x, &score);
            for j in 1..p {
                information[(j, j)] += self.ridge;
                gradient[(j, 0)] -= self.ridge * beta[j];
            }
            let step =
                epistat_linalg::solve(information.as_ref(), gradient.as_ref(), &Attempt::SYMMETRIC)
                    .ok()?;
            let mut next: Vec<f64> = (0..p).map(|j| beta[j] + step.x[(j, 0)]).collect();
            let mut required =
                SUFFICIENT_DECREASE * promised_decrease(information.as_ref(), &next, &beta);
            let mut reached = self.at(&next);
            let mut halvings = 0;
            while !reached.criterion.is_finite()
                || reached.criterion - point.criterion + required > ROUNDING * point.size
            {
                halvings += 1;
                if halvings > MAX_HALVINGS {
                    return None;
                }
                for (b, &old) in next.iter_mut().zip(&beta) {
                    *b = f64::midpoint(*b, old);
                }
                required /= 2.0;
                reached = self.at(&next);
            }
            let change = coefficient_change(&next, &beta, self.scales);
            (beta, point) = (next, reached);
            if halvings == 0 && change < tolerance {
                return Some((beta, iteration));
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use epistat_kernels::math;
    use epistat_linalg::Mat;

    /// One indicator: each group's fitted mean is its weighted mean outcome, for every
    /// power, also from a start far on either side of it.
    #[test]
    fn a_saturated_model_has_the_group_means() {
        let x = Mat::from_fn(60, 2, |i, j| f64::from(j == 0 || i < 4));
        let y: Vec<f64> = (0..60)
            .map(|i| if i < 4 { 5000.0 } else { 1.0 } * f64::from(i % 4))
            .collect();
        let weights: Vec<f64> = (0..60).map(|i| 0.5 + f64::from(i % 3)).collect();
        let scales = epistat_glm::fit::column_scales(x.as_ref(), Some(&weights));
        let mean = |rows: std::ops::Range<usize>| {
            let total: f64 = weights[rows.clone()].iter().sum();
            rows.map(|i| weights[i] * y[i]).sum::<f64>() / total
        };
        let expected = [math::ln(mean(4..60)), math::ln(mean(0..4) / mean(4..60))];
        for power in [1.0, 1.3, 1.5, 1.999, 2.0] {
            let problem = Problem {
                x: x.as_ref(),
                y: &y,
                weights: &weights,
                power,
                ridge: 0.0,
                scales: &scales,
            };
            for start in [[expected[0], 0.0], [expected[0] + 2.0, expected[1] + 3.0]] {
                let (beta, steps) = problem.solve(&start, 1e-8, 50).expect("settles");
                for (b, e) in beta.iter().zip(expected) {
                    assert!((b - e).abs() < 1e-9, "power {power}: {b} against {e}");
                }
                assert!(steps < 40, "power {power}: {steps}");
            }
            assert!(problem.solve(&[0.0, 0.0], 1e-8, 1).is_none());
        }
    }
}
