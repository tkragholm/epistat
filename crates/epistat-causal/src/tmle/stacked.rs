//! The influence functions of the targeted means with the estimating
//! equations of the fitted models stacked under those of the fluctuation and
//! the means.
//!
//! The parameters are the coefficients `alpha` of the propensity model, `beta`
//! of the outcome models, the fluctuation coefficients `e_0`, `e_1` and the
//! scaled means `m_0`, `m_1`. With `x_a` the covariate of the fluctuation and
//! `c` its case weight (`H_a` and `w` for the covariate form, `1` and `w H_a`
//! for the weighted form), `Q*_a = expit(logit Q_a + e_a x_a)` and `v = Q*_a
//! (1 - Q*_a)`, the equations of arm `a` are
//!
//! ```text
//! F_a = sum 1(A = a) c x_a (Y* - Q*_a) = 0,        M_a = sum w (Q*_a - m_a) = 0,
//! ```
//!
//! below the score equations of the models. The influence of a person on each
//! parameter is that of M-estimation, `-(dPsi / dtheta)^-1 psi_i`, which for
//! the block lower triangular derivative of the stack is formed stage by
//! stage, each stage's own score plus the derivatives of its summed equation
//! with respect to the earlier parameters times their influences:
//!
//! ```text
//! IF(e_a) = [ 1(A = a) c x_a (Y* - Q*_a) + dF_a/dbeta IF(beta) + dF_a/dalpha IF(alpha) ] / I_a
//! IF(m_a) = [ w (Q*_a - m_a) + dM_a/de_a IF(e_a) + dM_a/dbeta IF(beta) + dM_a/dalpha IF(alpha) ] / sum w
//! I_a          = sum 1(A = a) c x_a^2 v
//! dF_a/dbeta   = - sum 1(A = a) c x_a v dl_a/dbeta,       dl_a = d logit Q_a
//! dF_a/dalpha  = sum 1(A = a) [ w (Y* - Q*_a) - c x_a v e_a 1(covariate form) ] dH_a/dalpha
//! dM_a/de_a    = sum w v x_a
//! dM_a/dbeta   = sum w v dl_a/dbeta
//! dM_a/dalpha  = sum w v e_a dH_a/dalpha 1(covariate form)
//! ```
//!
//! with `dH_1/dalpha = -(1 - g) / g z`, `dH_0/dalpha = g / (1 - g) z`, 0 for a
//! person whose `g` or `1 - g` is at the propensity bound, and `dl_a/dbeta`
//! the design row of the arm's prediction times `1` for a logistic outcome
//! model and `1 / (Q (1 - Q))` for a linear one, 0 for a prediction at the
//! outcome bound. The influences of the models' coefficients are `H^-1 U_i`
//! with the working weights of their last iteration, as `sandwich::estfun`
//! and `bread` take them and as [`crate::aipw::Aipw::fit`] stacks its models.

use epistat_linalg::{Mat, MatRef};

use super::{Fluctuated, Prepared};
use crate::shared::compensated;
use crate::stack::{Correction, corrected_influence};

/// The fitted outcome models of [`super::Tmle::fit_data`] and the influences of
/// their coefficients, one row per person.
pub(super) enum Outcome<'a> {
    /// One model on the design with the treatment as its last column.
    Pooled {
        x: MatRef<'a, f64>,
        influence: Mat<f64>,
    },
    /// A model in each arm, the controls' first, on the same design.
    ByArm {
        x: MatRef<'a, f64>,
        influence: [Mat<f64>; 2],
    },
}

/// The fitted models of [`super::Tmle::fit_data`].
pub(super) struct Models<'a> {
    /// The design of the propensity model.
    pub z: MatRef<'a, f64>,
    /// The fitted propensity, before the bound.
    pub propensity: &'a [f64],
    /// The influences of the propensity model's coefficients.
    pub alpha: Mat<f64>,
    pub outcome: Outcome<'a>,
    /// `d logit Q_a / d eta` of each person for the controls and the treated,
    /// 0 where the prediction is at the outcome bound.
    pub slope: [Vec<f64>; 2],
}

/// The stacked influence functions of the means of the treated and of the
/// controls on the outcome's scale and the dfbeta scale, in that order.
pub(super) fn influence(
    p: &Prepared<'_>,
    f: &Fluctuated,
    m: &Models<'_>,
    weighted: bool,
) -> [Vec<f64>; 2] {
    let n = p.w.len();
    let w = &p.w;
    let total = compensated(w.iter().copied());
    let kz = m.z.ncols();
    let g = m.propensity;
    // The covariate and the case weight of the fluctuation, and dH / d eta of
    // the propensity, for arm `j` and person `i`.
    let clever = |j: usize, i: usize| 1.0 / f.g[j][i];
    let x_of = |j: usize, i: usize| if weighted { 1.0 } else { clever(j, i) };
    let c_of = |j: usize, i: usize| if weighted { w[i] * clever(j, i) } else { w[i] };
    let dh = |j: usize, i: usize| -> f64 {
        if j == 1 {
            if g[i] < p.bound {
                0.0
            } else {
                -(1.0 - g[i]) / g[i]
            }
        } else if 1.0 - g[i] < p.bound0 {
            0.0
        } else {
            g[i] / (1.0 - g[i])
        }
    };
    let own = |j: usize, i: usize| p.treatment[i] == (j == 1);
    let q = &f.targeted;
    let v = |j: usize, i: usize| q[j][i] * (1.0 - q[j][i]);
    let means: [f64; 2] = [0, 1].map(|j| compensated((0..n).map(|i| w[i] * q[j][i])) / total);

    // The fluctuation's equations.
    let info: [f64; 2] = [0, 1].map(|j| {
        compensated(
            (0..n)
                .filter(|&i| own(j, i))
                .map(|i| c_of(j, i) * x_of(j, i) * x_of(j, i) * v(j, i)),
        )
    });
    let eps_scores = Mat::from_fn(n, 2, |i, j| {
        if own(j, i) {
            c_of(j, i) * x_of(j, i) * (p.ystar[i] - q[j][i])
        } else {
            0.0
        }
    });
    let f_alpha = Mat::from_fn(2, kz, |j, col| {
        compensated((0..n).filter(|&i| own(j, i)).map(|i| {
            let moved = if weighted {
                0.0
            } else {
                c_of(j, i) * x_of(j, i) * v(j, i) * f.epsilon[j]
            };
            (w[i] * (p.ystar[i] - q[j][i]) - moved) * dh(j, i) * m.z[(i, col)]
        }))
    });
    let f_beta_rate = |j: usize, i: usize| {
        if own(j, i) {
            -c_of(j, i) * x_of(j, i) * v(j, i) * m.slope[j][i]
        } else {
            0.0
        }
    };
    let f_beta = beta_derivatives(&m.outcome, n, f_beta_rate);
    let bread = Mat::from_fn(2, 2, |a, b| if a == b { 1.0 / info[a] } else { 0.0 });
    let mut corrections = Vec::new();
    push_outcome(&mut corrections, &m.outcome, &f_beta);
    corrections.push(Correction::new(f_alpha.as_ref(), m.alpha.as_ref()));
    let eps = corrected_influence(bread.as_ref(), eps_scores.as_ref(), &corrections);

    // The means' equations.
    let mu_scores = Mat::from_fn(n, 2, |i, j| w[i] * (q[j][i] - means[j]));
    let m_eps = Mat::from_fn(2, 2, |a, b| {
        if a == b {
            compensated((0..n).map(|i| w[i] * v(a, i) * x_of(a, i)))
        } else {
            0.0
        }
    });
    let m_alpha = Mat::from_fn(2, kz, |j, col| {
        if weighted {
            0.0
        } else {
            compensated((0..n).map(|i| w[i] * v(j, i) * f.epsilon[j] * dh(j, i) * m.z[(i, col)]))
        }
    });
    let m_beta = beta_derivatives(&m.outcome, n, |j, i| w[i] * v(j, i) * m.slope[j][i]);
    let eps_influence = eps.as_ref();
    let mut corrections = vec![Correction::new(m_eps.as_ref(), eps_influence)];
    push_outcome(&mut corrections, &m.outcome, &m_beta);
    corrections.push(Correction::new(m_alpha.as_ref(), m.alpha.as_ref()));
    let identity = Mat::from_fn(2, 2, |a, b| if a == b { 1.0 / total } else { 0.0 });
    let mu = corrected_influence(identity.as_ref(), mu_scores.as_ref(), &corrections);
    [1, 0].map(|j| mu.column(j).iter().map(|&d| d * p.width).collect())
}

/// The derivatives of the two summed equations with respect to the
/// coefficients of each outcome model, `sum_i rate(a, i) dl_a,i / dbeta` in
/// row `a`, with `rate` holding the slope `d logit Q / d eta`.
fn beta_derivatives(
    outcome: &Outcome<'_>,
    n: usize,
    rate: impl Fn(usize, usize) -> f64,
) -> Vec<Mat<f64>> {
    match outcome {
        Outcome::Pooled { x, .. } => {
            let k = x.ncols();
            vec![Mat::from_fn(2, k + 1, |j, col| {
                compensated((0..n).map(|i| {
                    let row = if col < k {
                        x[(i, col)]
                    } else {
                        f64::from(u8::from(j == 1))
                    };
                    rate(j, i) * row
                }))
            })]
        }
        Outcome::ByArm { x, .. } => (0..2)
            .map(|model| {
                Mat::from_fn(2, x.ncols(), |j, col| {
                    if j == model {
                        compensated((0..n).map(|i| rate(j, i) * x[(i, col)]))
                    } else {
                        0.0
                    }
                })
            })
            .collect(),
    }
}

/// The corrections of the outcome models, with their derivatives `b`.
fn push_outcome<'a>(
    corrections: &mut Vec<Correction<'a>>,
    outcome: &'a Outcome<'_>,
    b: &'a [Mat<f64>],
) {
    match outcome {
        Outcome::Pooled { influence, .. } => {
            corrections.push(Correction::new(b[0].as_ref(), influence.as_ref()));
        }
        Outcome::ByArm { influence, .. } => {
            for (b, phi) in b.iter().zip(influence) {
                corrections.push(Correction::new(b.as_ref(), phi.as_ref()));
            }
        }
    }
}
