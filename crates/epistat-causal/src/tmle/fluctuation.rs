//! The one-coefficient logistic fluctuation as a root of its score equation.
//!
//! A logistic regression of $y$ on one covariate $x$ with offset $o$, case
//! weights $c$ and no intercept has the score
//!
//! $$
//! \begin{aligned}
//! U(e) &= \textstyle\sum_i c_i x_i \bigl(y_i - \operatorname{expit}(o_i + e x_i)\bigr), \cr
//! U^{\prime}(e) &= -\textstyle\sum_i c_i x_i^2 Q_i (1 - Q_i), \qquad Q_i = \operatorname{expit}(o_i + e x_i),
//! \end{aligned}
//! $$
//!
//! which falls in $e$ wherever it moves at all, so it has at most one root.
//! The covariate form of the fluctuation has $x = H$ and $c = w$; the weighted
//! form has $x = 1$ and $c = w H$. As $e$ goes to $+\infty$ the score tends to
//! $\sum_{x > 0} c x (y - 1) + \sum_{x \lt 0} c x y$, and as $e$ goes to
//! $-\infty$ to $\sum_{x > 0} c x y + \sum_{x \lt 0} c x (y - 1)$; with $y$ in
//! $[0, 1]$ the first is at most 0 and the second at least 0, and the root is
//! finite when the limit on the side of the root is not 0.
//!
//! [`root`] starts at $e = 0$, the predictions as given, and steps away from
//! it in the direction of the root by $1 / \max \lvert x \rvert$, doubling the
//! step until the score changes sign. That brackets the root, and the ITP
//! method of [`Itp`] then narrows the bracket to a width of
//! $2 \epsilon / \max \lvert x \rvert$, $\epsilon$ the machine epsilon: a
//! change of the coefficient that moves no linear predictor by more than
//! $2 \epsilon$. ITP never takes more
//! than one step beyond the count of bisection, and on a smooth score with a
//! simple root it converges superlinearly.

use epistat_kernels::math;
use epistat_optim::root::Itp;

use crate::error::{Error, Model, Result};
use crate::shared::compensated;

/// The data of a one-coefficient logistic fluctuation: one entry per row.
pub(crate) struct Logistic<'a> {
    /// The case weights `c`, at least 0.
    pub weight: &'a [f64],
    /// The covariate `x`.
    pub covariate: &'a [f64],
    /// The offset `o`, the logits of the predictions before the fluctuation.
    pub offset: &'a [f64],
    /// The response `y`, in `[0, 1]`.
    pub response: &'a [f64],
}

impl Logistic<'_> {
    /// $U(e)$, and the rounding bound
    /// $m \epsilon \sum \lvert c x (y - Q) \rvert$ of its sum of $m$ terms.
    pub fn score(&self, e: f64, buffer: &mut Vec<f64>) -> (f64, f64) {
        buffer.clear();
        buffer.extend(
            self.offset
                .iter()
                .zip(self.covariate)
                .map(|(&o, &x)| o + e * x),
        );
        math::expit_in_place(buffer);
        let terms = || {
            (0..buffer.len())
                .map(|i| self.weight[i] * self.covariate[i] * (self.response[i] - buffer[i]))
        };
        let value = compensated(terms());
        let magnitude = compensated(terms().map(f64::abs));
        #[expect(
            clippy::cast_precision_loss,
            reason = "a count of rows, far below 2^53"
        )]
        let rounding = buffer.len() as f64 * f64::EPSILON * magnitude;
        (value, rounding)
    }

    /// The limit of $U(e)$ as $e$ goes to $+\infty$ (`up`) or $-\infty$.
    fn limit(&self, up: bool) -> f64 {
        compensated((0..self.covariate.len()).map(|i| {
            let x = self.covariate[i];
            let q = if (x > 0.0) == up { 1.0 } else { 0.0 };
            if x == 0.0 {
                0.0
            } else {
                self.weight[i] * x * (self.response[i] - q)
            }
        }))
    }
}

/// The root of the score of a fluctuation, found as the module documentation
/// describes, and the number of evaluations of the score it took.
///
/// # Errors
///
/// [`Error::Infeasible`] for a score with no finite root, as when every
/// response on one side is at its bound.
pub(crate) fn root(data: &Logistic<'_>, model: Model) -> Result<(f64, usize)> {
    let mut buffer = Vec::with_capacity(data.covariate.len());
    let (at_zero, _) = data.score(0.0, &mut buffer);
    if at_zero == 0.0 {
        return Ok((0.0, 1));
    }
    let up = at_zero > 0.0;
    let limit = data.limit(up);
    let scale = data.covariate.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
    if (limit > 0.0) == up || limit == 0.0 || scale == 0.0 {
        return Err(Error::Infeasible {
            model,
            why: "the score equation of the fluctuation has no finite root",
        });
    }
    // Step away from 0 until the score changes sign; it reaches its limit, of
    // the other sign, as the step grows, so this ends before the step
    // overflows unless the score approaches the limit too slowly to resolve.
    let direction = if up { 1.0 } else { -1.0 };
    let mut inner = 0.0;
    let mut step = 1.0 / scale;
    let mut evaluations = 1;
    let outer = loop {
        let e = direction * step;
        if !e.is_finite() {
            return Err(Error::Infeasible {
                model,
                why: "the score equation of the fluctuation has no finite root",
            });
        }
        let (value, _) = data.score(e, &mut buffer);
        evaluations += 1;
        if value == 0.0 {
            return Ok((e, evaluations));
        }
        if (value > 0.0) != up {
            break e;
        }
        inner = e;
        step *= 2.0;
    };
    let (lower, upper) = if up { (inner, outer) } else { (outer, inner) };
    let found = Itp::new()
        .tolerance(f64::EPSILON / scale)
        .solve(|e| data.score(e, &mut buffer).0, lower, upper)
        // The bracket is finite and ordered and its ends differ in sign, and the
        // score is finite, so the search cannot fail.
        .map_err(|_| Error::SearchFailed {
            model,
            iterations: None,
        })?;
    Ok((found.x, evaluations + found.evaluations))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_root_solves_the_score_and_no_root_is_refused() {
        let weight = [1.0, 2.0, 1.0, 0.5, 3.0];
        let covariate = [0.5, 300.0, 2.0, 40.0, 1.0];
        let offset = [-2.0, 1.0, 0.0, 3.0, -1.0];
        let response = [0.0, 0.0, 1.0, 1.0, 0.25];
        let data = Logistic {
            weight: &weight,
            covariate: &covariate,
            offset: &offset,
            response: &response,
        };
        let (e, _) = root(&data, Model::Fluctuation).unwrap();
        let mut buffer = Vec::new();
        let (value, rounding) = data.score(e, &mut buffer);
        // At the root the score is the rounding of its sum, plus the slope
        // times the half width `eps / max |x|` of ITP's last bracket.
        let slope = (0..5)
            .map(|i| weight[i] * covariate[i] * covariate[i] * buffer[i] * (1.0 - buffer[i]))
            .sum::<f64>();
        assert!(
            value.abs() <= rounding + slope * f64::EPSILON / 300.0,
            "{value}"
        );
        let ones = [1.0; 5];
        let all = Logistic {
            response: &ones,
            ..data
        };
        assert!(matches!(
            root(&all, Model::Fluctuation),
            Err(Error::Infeasible { .. })
        ));
    }
}
