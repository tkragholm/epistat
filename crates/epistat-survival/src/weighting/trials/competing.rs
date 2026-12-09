//! The outcome model of the stacked trials with a competing event, and the
//! cumulative incidence it implies.
//!
//! # Models
//!
//! A row of the trials (a person in a trial in one period) ends in the event
//! $Y$, in the competing event $D$, or in neither. The competing event is taken
//! to come first in a period, as in the g-formula: the hazard of $D$ is a
//! weighted logistic model on every row,
//!
//! $$
//! \operatorname{logit} \Pr(D_t = 1 \mid x_t) = x_t^\top \gamma,
//! $$
//!
//! and the hazard of $Y$ a weighted logistic model on the rows without $D$,
//!
//! $$
//! \operatorname{logit} \Pr(Y_t = 1 \mid D_t = 0, x_t) = x_t^\top \beta,
//! $$
//!
//! both with the design and the weights of [`MsmInput`]. Each is the model of
//! [`fit_msm`] on its rows, with its covariance clustered by person.
//!
//! # The covariance of the two models
//!
//! The coefficients of the two models are estimated from the rows of the same
//! persons, so their clustered covariance has a cross block. With $w_i$ the
//! weight, $p_i$ and $q_i$ the fitted hazards of $Y$ and $D$ of row $i$, the
//! scores of person $g$ are
//!
//! $$
//! \begin{aligned}
//! U_g &= \sum_{i \in g,\thinspace d_i = 0} w_i (y_i - p_i) x_i, \cr
//! V_g &= \sum_{i \in g} w_i (d_i - q_i) x_i,
//! \end{aligned}
//! $$
//!
//! the information matrices
//!
//! $$
//! A = \sum_{i:\thinspace d_i = 0} w_i p_i (1 - p_i) x_i x_i^\top, \qquad
//! B = \sum_i w_i q_i (1 - q_i) x_i x_i^\top
//! $$
//!
//! over the rows of each model, and the cross block of the stacked
//! sandwich
//!
//! $$
//! \operatorname{Cov}(\hat\beta, \hat\gamma) = \frac{G}{G - 1} A^{-1}
//! \Bigl( \sum_g U_g V_g^\top \Bigr) B^{-1}
//! $$
//!
//! for $G$ persons. The diagonal blocks of the same sandwich are the
//! covariances of [`fit_msm`] (`sandwich::vcovCL(type = "HC0")`).
//!
//! # Cumulative incidence
//!
//! For a row of the population, with $p_s$ and $q_s$ its hazards at follow-up
//! time $s$, the probability of being free of both events through $s$ and the
//! cumulative incidence of $Y$ by $t$ are
//!
//! $$
//! \begin{aligned}
//! S_s &= \prod_{k \le s} (1 - p_k)(1 - q_k), \cr
//! F_t &= \sum_{s \le t} p_s (1 - q_s) S_{s-1}, \qquad S_{-1} = 1,
//! \end{aligned}
//! $$
//!
//! the risk of the event in the presence of the competing event (the total
//! effect of Young et al. \[1\]), and the risk is the mean of $F_t$ over the
//! rows. The incidence of $D$ is $\sum_{s \le t} q_s S_{s-1}$. The delta-method standard
//! error uses the derivatives
//!
//! $$
//! \frac{\partial p_s}{\partial \beta} = p_s (1 - p_s) x_s, \qquad
//! \frac{\partial q_s}{\partial \gamma} = q_s (1 - q_s) x_s,
//! $$
//!
//! carried through the recursions of $S$ and $F$, and the stacked covariance
//! of $(\beta, \gamma)$ with its cross block. The variance of the risk is
//! $g^\top \widehat{V} g$ for the derivative $g$ of the mean of $F_t$ with respect to
//! $(\beta, \gamma)$ and the stacked covariance $\widehat{V}$.
//!
//! # References
//!
//! 1. Young JG, Stensrud MJ, Tchetgen Tchetgen EJ, Hernán MA. A causal framework
//!    for classical statistical estimands in failure-time settings with
//!    competing events. Stat Med 2020;39(8):1199-236.
//! 2. Zeileis A, Koll S, Graham N. Various versatile variances: an
//!    object-oriented implementation of clustered covariances in R. J Stat Softw
//!    2020;95(1):1-36.

use epistat_core::{Covariance, FitPolicy, InputError};
use epistat_inference::Clusters;
use epistat_inference::sandwich::SandwichType;
use epistat_linalg::{Attempt, Mat, inverse};

use super::{Msm, MsmInput, Population, check_design, dense, fit_msm, quadratic_form};
use crate::check::check_lengths;
use crate::covariance;
use crate::error::{Error, Result};

pub(crate) mod engine;
pub(crate) use engine::*;

/// The two outcome models of the stacked trials with a competing event.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct MsmCompeting {
    pub(crate) event: Msm,
    pub(crate) competing: Msm,
    pub(crate) covariance: Covariance,
}

impl MsmCompeting {
    /// The model of the event, fitted on the rows without the competing event.
    #[must_use]
    pub const fn event(&self) -> &Msm {
        &self.event
    }

    /// The model of the competing event, fitted on every row.
    #[must_use]
    pub const fn competing(&self) -> &Msm {
        &self.competing
    }

    /// The clustered covariance of the coefficients of both models,
    /// $(\beta, \gamma)$, $2p \times 2p$: the event model's $p$ coefficients, then
    /// the competing model's. Its diagonal blocks are the covariances of
    /// `event` and `competing`, entry $(i, p + j)$ the covariance of the
    /// event model's coefficient $i$ with the competing model's coefficient
    /// $j$.
    #[must_use]
    pub const fn covariance(&self) -> &Covariance {
        &self.covariance
    }
}

/// $a b$ by sums in the order of the inner index, without fused operations.
fn product(a: &Mat<f64>, b: &Mat<f64>) -> Mat<f64> {
    Mat::from_fn(a.nrows(), b.ncols(), |i, j| {
        epistat_stats::sum::compensated((0..a.ncols()).map(|k| a[(i, k)] * b[(k, j)]))
    })
}

/// The probability of the pooled logistic model at the covariates `x`.
fn probability(x: &[f64], coefficients: &[f64]) -> f64 {
    let eta: f64 = x.iter().zip(coefficients).map(|(a, b)| a * b).sum();
    epistat_stats::logistic::expit(eta)
}

fn add_score(score: &mut [f64], x: &[f64], scale: f64) {
    for (s, xj) in score.iter_mut().zip(x) {
        *s += scale * xj;
    }
}

fn add_information(m: &mut Mat<f64>, x: &[f64], scale: f64) {
    for i in 0..x.len() {
        for j in 0..x.len() {
            m[(i, j)] += scale * x[i] * x[j];
        }
    }
}

/// The cumulative incidence of the event and of the competing event at each
/// follow-up time, with their standard errors.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct CompetingIncidence {
    pub(crate) risk: Vec<f64>,
    pub(crate) se: Vec<Option<f64>>,
    pub(crate) competing_risk: Vec<f64>,
    pub(crate) competing_se: Vec<Option<f64>>,
}

impl CompetingIncidence {
    /// The risk of the event by each time, in the presence of the competing
    /// event.
    #[must_use]
    pub fn risk(&self) -> &[f64] {
        &self.risk
    }

    /// The delta-method standard error of `risk`.
    #[must_use]
    pub fn se(&self) -> &[Option<f64>] {
        &self.se
    }

    /// The risk of the competing event by each time.
    #[must_use]
    pub fn competing_risk(&self) -> &[f64] {
        &self.competing_risk
    }

    /// The delta-method standard error of `competing_risk`.
    #[must_use]
    pub fn competing_se(&self) -> &[Option<f64>] {
        &self.competing_se
    }
}

/// The $2p \times 2p$ covariance of $(\beta, \gamma)$ in row order, from the
/// covariances of the two models and the $p \times p$ cross-covariance `cross` of
/// the event model's coefficients (rows) with the competing model's
/// (columns).
fn stacked_covariance(event: &Msm, competing: &Msm, cross: &[f64]) -> Result<Vec<f64>> {
    let p = event.coefficients.len();
    let k = 2 * p;
    let event = dense(&event.covariance, "event model")?;
    let competing = dense(&competing.covariance, "competing model")?;
    let mut v = vec![0.0; k * k];
    for i in 0..p {
        for j in 0..p {
            v[i * k + j] = event[i * p + j];
            v[(p + i) * k + p + j] = competing[i * p + j];
            v[i * k + p + j] = cross[i * p + j];
            v[(p + j) * k + i] = cross[i * p + j];
        }
    }
    Ok(v)
}
