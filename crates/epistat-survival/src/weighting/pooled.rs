//! Inverse probability weights from a pooled logistic model of censoring, or of
//! treatment, on person-period data.
//!
//! # Algorithm
//!
//! The data has one row per subject and interval, as follow-up split at fixed
//! cut points with [`crate::split::split`] or written as discrete time. Each row
//! is an observation of a binary variable, censored in this interval or not.
//! A row is a censoring event when its status is 0 and it is the last row of
//! its subject, the rule of [`ipcw`](super::ipcw), or where the caller says so.
//!
//! The probability of censoring `d_i = P(C_i = 1 | z_i)` is the fit of a logistic
//! regression of the censoring indicator on the design `z`, with `glm(family =
//! binomial)`, on the rows from the subject's first up to and including its
//! first censoring event. The probability of remaining uncensored in row `i` is
//! `1 - d_i`. The weight of row `i` is the product, over the rows of its subject
//! up to and including `i`, of the probability of remaining uncensored under the
//! numerator model over that under the denominator model:
//!
//! ```text
//! w_i = prod over j <= i of (1 - n_j) / (1 - d_j)
//! ```
//!
//! The numerator model is a second logistic regression, on its own design, which
//! stabilises the weights (Robins, Hernan and Brumback 2000); without it the
//! numerator is 1. This is `ipw::ipwtm(type = "cens", family = "binomial")`, which
//! fits both models on the same rows and takes the product through the censoring
//! row. A row after the first censoring event of its subject, which the weights
//! of `ipwtm` also allow, carries the weight of the censoring row.
//!
//! Two weights are returned for each row: `weight`, through the row as above,
//! and `weight_before`, the product over the rows before it. Which one an outcome
//! model takes depends on whether the outcome of an interval is observed given
//! that the subject stays uncensored in the interval (`weight`, as in target
//! trial emulation) or at its start.
//!
//! # Treatment weights
//!
//! For a treatment that changes over time (Robins, Hernan and Brumback 2000) the
//! binary variable of each row is the treatment `a_j` of the interval. The factor
//! of a row is the probability of the value that was observed, `p_j` if `a_j = 1`
//! and `1 - p_j` otherwise, under the denominator model, which holds the
//! covariates that change over time, and under the numerator model of
//! stabilised weights:
//!
//! ```text
//! w_i = prod over j <= i of f_n(a_j) / f_d(a_j)
//! ```
//!
//! The probability of censoring above is the case where the observed value is
//! always "not censored". [`TreatmentHistory::First`] is `ipw::ipwtm(type =
//! "first", family = "binomial")`, for a treatment that is absorbing: the fit and
//! the product run from the first row of a subject up to and including its first
//! treated row, and the later rows carry the weight of that row.
//! [`TreatmentHistory::All`] is `type = "all"`, where every row is in the fit and
//! the product.
//!
//! Truncation, `trunc` of `ipwtm`, sets the weights of all rows below the
//! `lower` quantile and above the `upper` quantile (type 7, over every row) to
//! those quantiles. It is applied to the final weights, after the cumulative
//! product, and the weights before it are in [`PooledIpcw::untruncated`]. The
//! weight of a row before its own factor is truncated with the same limits.
//!
//! A truncated weight is its limit, and a limit moves with the parameters of
//! the models through the two order statistics it interpolates: with the type 7
//! position `1 + (N - 1) p = j + h` over the `N` sorted weights,
//!
//! ```text
//! q = (1 - h) w_(j) + h w_(j+1),     dq / dtheta = (1 - h) dw_(j) / dtheta + h dw_(j+1) / dtheta,
//! ```
//!
//! and the variance that accounts for the estimated models takes this
//! derivative for every truncated row. The ranks themselves are held fixed, as
//! they are under the infinitesimal jackknife with case weights, so the
//! sampling variation of the quantile from the ranks is not in the variance.
//! Where rows tie at an order statistic, the first in the sort of the weights
//! is taken.
//!
//! # Edge cases
//!
//! A design column that is a combination of the earlier ones, a model that does
//! not converge, and a fitted probability of censoring of exactly 0 or 1 are
//! errors, since a weight would be undefined or infinite. Two rows of a subject
//! with the same stop are an error: their order is not known. Without an `id` in
//! the data every row is a subject of its own.
//!
//! # References
//!
//! 1. Robins JM, Hernan MA, Brumback B. Marginal structural models and causal
//!    inference in epidemiology. Epidemiology 2000;11(5):550-60.
//! 2. Hernan MA, Robins JM. Using big data to emulate a target trial when a
//!    randomized trial is not available. Am J Epidemiol 2016;183(8):758-64.
//! 3. van der Wal WM, Geskus RB. ipw: an R package for inverse probability
//!    weighting. J Stat Softw 2011;43(13):1-23.

use epistat_core::InputError;
use epistat_glm::{Family, Glm, Link};
use epistat_linalg::{Mat, MatRef};
use epistat_stats::weighted::{
    ProbabilityBounds, QuantileLimit, quantile_limits, running_products,
};

use super::summary::WeightSummary;
use crate::check::refuse_non_finite_matrix;
use crate::error::{Error, Result};
use crate::surv::SurvData;

pub(crate) mod engine;
#[allow(unused_imports)]
pub(crate) use engine::*;

/// The weights of a pooled logistic model of censoring, and what the variance of
/// an outcome fitted with them needs.
///
/// It keeps the designs, which the variance reads again.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PooledIpcw {
    /// The weight of each row through the row: the product over the rows of its
    /// subject up to and including it.
    pub weight: Vec<f64>,
    /// The weight of each row before it: the product over the earlier rows of
    /// its subject, 1 for the first.
    pub weight_before: Vec<f64>,
    /// Whether each row is a censoring event. All false for treatment weights.
    pub censored: Vec<bool>,
    /// The treatment of each row, for treatment weights, otherwise `None`.
    pub treated: Option<Vec<bool>>,
    /// The weight through the row before truncation, `None` without truncation.
    pub untruncated: Option<Vec<f64>>,
    /// Whether each row is in the fit: not after the first censoring event of its
    /// subject.
    pub active: Vec<bool>,
    /// The fitted probability of censoring, or of treatment, in each row under the
    /// denominator model.
    pub probability: Vec<f64>,
    /// The coefficients of the denominator model.
    pub coefficients: Vec<f64>,
    /// The coefficients of the numerator model, `None` without one.
    pub numerator_coefficients: Option<Vec<f64>>,
    /// The summary of `weight` over the active rows.
    pub summary: Option<WeightSummary>,
    pub(super) numerator_probability: Option<Vec<f64>>,
    /// Whether the weight through each row, and before it, was set to a limit of
    /// the truncation.
    pub(super) clamped: Option<(Vec<bool>, Vec<bool>)>,
    /// The lower and upper limit of the truncation.
    pub(super) limits: Option<[QuantileLimit; 2]>,
    pub(super) subject: Vec<u32>,
    /// The rows in the order of their subject and stop.
    pub(super) order: Vec<u32>,
    pub(super) design: Mat<f64>,
    pub(super) numerator_design: Option<Mat<f64>>,
}

impl PooledIpcw {
    /// The number of rows.
    #[must_use]
    pub fn len(&self) -> usize {
        self.weight.len()
    }

    /// Whether there are no rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.weight.is_empty()
    }

    /// The binary variable the models are fitted to in a row.
    pub(super) fn response(&self, row: usize) -> bool {
        self.treated.as_ref().map_or(self.censored[row], |t| t[row])
    }

    /// The value whose probability is the factor of a row: treatment as
    /// observed, and not censored for the weights of censoring.
    pub(super) fn observed(&self, row: usize) -> bool {
        self.treated.as_ref().is_some_and(|t| t[row])
    }

    /// The number of parameters of the models, the denominator's then the
    /// numerator's.
    pub(super) fn n_params(&self) -> usize {
        self.design.ncols() + self.numerator_design.as_ref().map_or(0, Mat::ncols)
    }

    /// The derivative of the log of the weight through `row`, before truncation,
    /// with respect to the parameters of the models: the sum over the active rows
    /// of its subject up to it of `(p - o) z` for the denominator and `(o - p) z`
    /// for the numerator, with `o` the value observed.
    pub(super) fn log_weight_gradient_into(&self, row: usize, out: &mut [f64]) {
        out.fill(0.0);
        let qd = self.design.ncols();
        let id = self.subject[row];
        let Some(pos) = self.order.iter().position(|&r| r as usize == row) else {
            return;
        };
        for &r in self.order[..=pos].iter().rev() {
            let r = r as usize;
            if self.subject[r] != id {
                break;
            }
            if !self.active[r] {
                continue;
            }
            let o = f64::from(u8::from(self.observed(r)));
            let pd = self.probability[r] - o;
            for (j, g) in out.iter_mut().enumerate().take(qd) {
                *g += pd * self.design[(r, j)];
            }
            if let (Some(zn), Some(pn)) = (&self.numerator_design, &self.numerator_probability) {
                let v = o - pn[r];
                for j in 0..zn.ncols() {
                    out[qd + j] += v * zn[(r, j)];
                }
            }
        }
    }
}

/// Fit the model of one design on the active rows, and give its coefficients and
/// the probability for every row.
fn fit_model(
    design: MatRef<'_, f64>,
    y: &[f64],
    active: &[bool],
    what: &str,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let kept: Vec<usize> = (0..design.nrows()).filter(|&i| active[i]).collect();
    let subset;
    let x = if kept.len() == design.nrows() {
        design
    } else {
        subset = Mat::from_fn(kept.len(), design.ncols(), |i, j| design[(kept[i], j)]);
        subset.as_ref()
    };
    let ys: Vec<f64> = kept.iter().map(|&i| y[i]).collect();
    let glm = crate::logistic::accept_all(Glm::new(Family::Binomial, Link::Logit));
    let model = glm
        .fit_data(&crate::logistic::data(x, &ys, None, None, None)?)
        .map_err(Error::model(format!("{what} model")))?;
    let coefficients = model
        .full_rank()
        .map_err(Error::model(format!("{what} model")))?;
    let probability = model
        .mean_at(design, None)
        .map_err(Error::model(format!("{what} model")))?;
    if let Some(i) = probability.iter().position(|&p| !(p > 0.0 && p < 1.0)) {
        return Err(Error::value(format!(
            "{what} model: row {i} has fitted probability {}",
            probability[i]
        )));
    }
    Ok((coefficients, probability))
}





