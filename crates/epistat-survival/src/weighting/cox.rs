//! A Cox model weighted by estimated propensity weights, with the variance that
//! accounts for the estimation.
//!
//! # Algorithm
//!
//! The estimand is the log hazard ratio $\beta$ of the marginal structural Cox
//! model, the coefficients of a Cox model in the population reweighted by the
//! estimated treatment weights, and the hazard ratio $\exp(\beta)$.
//!
//! [`fit`] gives every row the weight of its subject and fits the weighted Cox
//! model with [`Cox::fit`](crate::cox::Cox::fit). The coefficients $\beta$ solve the weighted
//! score equation $U(\beta; w) = 0$. With $V$ the inverse of the information,
//! $r_k$ the score residuals of the rows (they contain the case weight, see
//! [`crate::cox::score_residuals`]), and a unit being a subject or, with a
//! cluster column, a cluster:
//!
//! - The variance that ignores the estimation of the weights is
//!   $V \bigl( \sum_u s_u s_u^\top \bigr) V$ with $s_u = \sum_{k \in u} r_k$, the sum of
//!   the residuals over the rows of unit $u$.
//!   With one row per subject this is `vcov(coxph(weights =, robust = TRUE))`.
//! - The variance that accounts for it stacks the propensity score equations
//!   under the Cox score. With $\theta = (\alpha, \beta)$, $A$ the derivative of
//!   the stacked equations and $B$ the sum over units of the outer products of
//!   the stacked estimating functions $(\psi_u, s_u)$, it is the $\beta$ block of
//!   $A^{-1} B A^{-\top}$. $A$ is block lower triangular, with $A_\alpha$ from the
//!   propensity model, $-V^{-1}$ for $\beta$, and the block
//!
//!   $$
//!   \frac{\partial U}{\partial \alpha} = \sum_k \frac{r_k}{w_k}
//!   \frac{\partial w_k}{\partial \alpha}
//!   $$
//!
//!   over the rows $k$, which is where the Cox equation depends on the weights.
//!   $r_k / w_k$ is
//!   the derivative of the score with respect to the weight of row $k$: the
//!   score is linear in the case weights through the sums over events, and
//!   through the risk-set averages and the baseline hazard, whose dependence on
//!   the weight of row $k$ the residual contains.
//!
//! The ties are Breslow or Efron as in [`Cox::fit`](crate::cox::Cox::fit); the derivative of the
//! score with respect to a weight is that of the likelihood the fit maximises.
//!
//! # Where it differs from `coxph_weightit`
//!
//! `WeightIt::coxph_weightit` (2.1.0) forms the block $\partial U / \partial \alpha$ as the
//! Cox score residuals at unit weights times $\partial w / \partial \alpha$, a shortcut that is
//! exact for a model whose score of one subject depends on that subject's weight
//! only, such as a generalised linear model. The Cox score of a subject depends
//! on the weights of everyone in its risk sets, so with weights that vary
//! the shortcut gives a variance that is a little off: on the lalonde data with
//! simulated survival, between 0.5 and 3 per cent of the variance of the
//! treatment coefficient. The block here is exact, and agrees with the numerical
//! Jacobian of the stacked equations and with finite differences of refits. The
//! tests reproduce WeightIt's number from its own shortcut. WeightIt also fits
//! and differentiates the Breslow likelihood whatever ties are asked for, so only
//! the Breslow fits are compared with it.
//!
//! The stacked matrix is block lower triangular, so its sandwich is taken with
//! the LU attempts of `stack::GENERAL`. The Cox information alone is symmetric
//! and is taken with the symmetric attempts.
//!
//! # Memory
//!
//! The stacked estimating functions are held as one row per unit and one
//! column per parameter of the propensity model and of the outcome model.
//!
//! # References
//!
//! 1. Shu D, Young JG, Toh S, Wang R. Variance estimation in inverse probability
//!    weighted Cox models. Biometrics 2021;77(3):1101-12.
//! 2. Lin DY, Wei LJ. The robust inference for the Cox proportional hazards
//!    model. J Am Stat Assoc 1989;84:1074-8.

use epistat_core::{Coefficients, Covariance, FitError};
use epistat_inference::Clusters;
use epistat_inference::sandwich::{meat, sandwich};
use epistat_linalg::{Attempt, Mat, MatRef, inverse};

use super::estimated::{OutcomeWeights, Prepared, prepare};
use super::stack::{GENERAL, Stacked, check_subjects, stackable, units, with_weights};
use crate::bind;
use crate::covariance;
use crate::cox::design::diagnostics_of;
use crate::cox::{Cox, CoxModelFit, fit as cox_fit, score_residuals};
use crate::error::{Error, Result};
use crate::surv::SurvData;
use epistat_glm::PropensityWeights;

pub(crate) mod engine;

/// The weighted Cox fit with its diagnostics, which [`fit`] settles
/// against the policy of `opts` once the variance is formed.
fn cox_model(data: &SurvData<'_>, x: MatRef<'_, f64>, opts: &Cox) -> Result<CoxModelFit> {
    let mut model = cox_fit(data, x, opts)?;
    let names = Coefficients::positional_names(x.ncols());
    model.diagnostics = diagnostics_of(&model, *opts.get_max_iterations(), &names);
    Ok(model)
}
#[allow(unused_imports)]
pub(crate) use engine::*;

/// The fit weighted by the propensity weights of `iptw` alone, with the
/// stacked variance.
fn fit_iptw(
    data: &SurvData<'_>,
    x: MatRef<'_, f64>,
    opts: &Cox,
    iptw: &PropensityWeights,
    subject: Option<&[u32]>,
) -> Result<EstimatedCox> {
    let n = data.n_rows();
    let n_subjects = iptw.n_subjects();
    stackable(iptw)?;
    check_subjects(n, n_subjects, subject)?;
    let subj = |row: usize| subject.map_or(row, |s| s[row] as usize);
    let weight: Vec<f64> = (0..n).map(|row| iptw.weights()[subj(row)]).collect();
    let buf = with_weights(data, weight)?;
    let weighted = buf.as_data();
    let model = cox_model(&weighted, x, opts)?;
    let p = x.ncols();
    let coefficients: Vec<f64> = model
        .coefficients
        .iter()
        .enumerate()
        .map(|(j, c)| c.ok_or(Error::Aliased { column: j }))
        .collect::<Result<_>>()?;
    let v: Vec<f64> = model
        .covariance
        .as_slice()
        .iter()
        .map(|c| {
            c.ok_or_else(|| {
                Error::undefined("covariance", "the covariance of the fit is undefined")
            })
        })
        .collect::<Result<_>>()?;
    let residuals = score_residuals(&weighted, x, &model.coefficients, opts)?;
    let residuals: Vec<Vec<f64>> = residuals
        .into_iter()
        .map(|r| {
            r.ok_or_else(|| Error::undefined("score residual", "a score residual is undefined"))
        })
        .collect::<Result<_>>()?;

    let k = iptw.n_params();
    let (unit, n_units) = units(n_subjects, &subj, data.cluster(), data.n_clusters())?;
    let mut psi = Mat::<f64>::zeros(n_units, k + p);
    let mut cross = Mat::<f64>::zeros(p, k);
    let mut buffer = vec![0.0; k];
    for i in 0..n_subjects {
        iptw.score_into(i, &mut buffer);
        for (j, &b) in buffer.iter().enumerate() {
            psi[(unit[i], j)] += b;
        }
    }
    for row in 0..n {
        let i = subj(row);
        iptw.weight_gradient_into(i, &mut buffer);
        let w = weighted.weight().map_or(1.0, |w| w[row]);
        for j in 0..p {
            let r = residuals[j][row];
            psi[(unit[i], k + j)] += r;
            for (m, &g) in buffer.iter().enumerate() {
                cross[(j, m)] += r / w * g;
            }
        }
    }

    let vmat = Mat::from_fn(p, p, |i, j| v[i * p + j]);
    let information = inverse(vmat.as_ref(), &Attempt::SYMMETRIC)?.x;
    let bread_ps = iptw.bread()?;
    let size = k + p;
    let a = Mat::from_fn(size, size, |i, j| {
        if i < k && j < k {
            bread_ps[(i, j)]
        } else if i >= k && j >= k {
            -information[(i - k, j - k)]
        } else if i >= k {
            cross[(i - k, j)]
        } else {
            0.0
        }
    });
    let ones = Clusters::singletons(n_units)?;
    let b = meat(psi.as_ref(), |_| 1.0, Some(&ones))?;
    let stacked = sandwich(a.as_ref(), b.as_ref(), &GENERAL)?;
    let b_beta = Mat::from_fn(p, p, |i, j| b[(k + i, k + j)]);
    let minus_information = Mat::from_fn(p, p, |i, j| -information[(i, j)]);
    let ignoring = sandwich(
        minus_information.as_ref(),
        b_beta.as_ref(),
        &Attempt::SYMMETRIC,
    )?;

    let flat = |m: &Mat<f64>, offset: usize, size: usize| -> Vec<f64> {
        (0..size)
            .flat_map(|i| (0..size).map(move |j| (i, j)))
            .map(|(i, j)| m[(offset + i, offset + j)])
            .collect()
    };
    let covariance = flat(&stacked, k, p);
    let known_weights_covariance = flat(&ignoring, 0, p);
    let se = |c: &[f64]| {
        (0..p)
            .map(|i| Some(c[i * p + i]).filter(|v| *v >= 0.0).map(f64::sqrt))
            .collect()
    };
    Ok(EstimatedCox {
        coefficients: coefficients.iter().copied().map(Some).collect(),
        se: se(&covariance),
        known_weights_se: se(&known_weights_covariance),
        covariance: covariance::from_values(p, &covariance)?,
        known_weights_covariance: covariance::from_values(p, &known_weights_covariance)?,
        weight_covariance: Some(covariance::from_values(k, &flat(&stacked, 0, k))?),
        n_units,
        fit: model,
    })
}

/// A Cox fit weighted by estimated weights and its two variances.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct EstimatedCox {
    pub(crate) fit: CoxModelFit,
    pub(crate) coefficients: Vec<Option<f64>>,
    pub(crate) covariance: Covariance,
    pub(crate) se: Vec<Option<f64>>,
    pub(crate) known_weights_covariance: Covariance,
    pub(crate) known_weights_se: Vec<Option<f64>>,
    pub(crate) weight_covariance: Option<Covariance>,
    pub(crate) n_units: usize,
}

impl EstimatedCox {
    /// The estimated coefficients, on the scale of the linear predictor,
    /// `None` for an aliased column.
    #[must_use]
    pub fn estimates(&self) -> &[Option<f64>] {
        &self.coefficients
    }

    /// The weighted fit of [`Cox::fit`](crate::cox::Cox::fit).
    #[must_use]
    pub const fn fit(&self) -> &CoxModelFit {
        &self.fit
    }

    /// The covariance of the coefficients that accounts for the estimation of
    /// every model of the weights, $p \times p$. This is the variance to report.
    #[must_use]
    pub const fn covariance(&self) -> &Covariance {
        &self.covariance
    }

    /// The standard errors from `covariance`, `None` for a negative variance.
    #[must_use]
    pub fn se(&self) -> &[Option<f64>] {
        &self.se
    }

    /// The covariance that takes the weights as known, over the same units:
    /// the sandwich of the weighted Cox fit alone, which is smaller.
    #[must_use]
    pub const fn known_weights_covariance(&self) -> &Covariance {
        &self.known_weights_covariance
    }

    /// The standard errors from `known_weights_covariance`.
    #[must_use]
    pub fn known_weights_se(&self) -> &[Option<f64>] {
        &self.known_weights_se
    }

    /// For propensity weights alone, the covariance of the parameters of the
    /// weights from the stacked sandwich: the propensity coefficients, then
    /// the marginal probability of treatment for stabilised weights.
    /// `None` otherwise.
    #[must_use]
    pub const fn weight_covariance(&self) -> Option<&Covariance> {
        self.weight_covariance.as_ref()
    }

    /// The number of units the estimating functions were summed over.
    #[must_use]
    pub const fn n_units(&self) -> usize {
        self.n_units
    }
}

/// The fit weighted by the weights of `estimated`, with the terms of every model
/// of the weights.
fn fit_general(
    data: &SurvData<'_>,
    x: MatRef<'_, f64>,
    opts: &Cox,
    estimated: &OutcomeWeights<'_>,
) -> Result<EstimatedCox> {
    fit_prepared(data, x, opts, &prepare(data, estimated)?)
}

/// The fit weighted by the weights of `prepared`, with the term of each of
/// its models of the weights.
pub(super) fn fit_prepared(
    data: &SurvData<'_>,
    x: MatRef<'_, f64>,
    opts: &Cox,
    prepared: &Prepared<'_>,
) -> Result<EstimatedCox> {
    let n = data.n_rows();
    let buf = with_weights(data, prepared.weight.clone())?;
    let weighted = buf.as_data();
    let model = cox_model(&weighted, x, opts)?;
    let p = x.ncols();
    let coefficients: Vec<f64> = model
        .coefficients
        .iter()
        .enumerate()
        .map(|(j, c)| c.ok_or(Error::Aliased { column: j }))
        .collect::<Result<_>>()?;
    let v: Vec<f64> = model
        .covariance
        .as_slice()
        .iter()
        .map(|c| {
            c.ok_or_else(|| {
                Error::undefined("covariance", "the covariance of the fit is undefined")
            })
        })
        .collect::<Result<_>>()?;
    let residuals = score_residuals(&weighted, x, &model.coefficients, opts)?;
    let residuals: Vec<Vec<f64>> = residuals
        .into_iter()
        .map(|r| {
            r.ok_or_else(|| Error::undefined("score residual", "a score residual is undefined"))
        })
        .collect::<Result<_>>()?;
    let a = Mat::from_fn(n, p, |row, j| residuals[j][row]);
    let mut known = Mat::<f64>::zeros(prepared.n_units, p);
    for row in 0..n {
        for j in 0..p {
            known[(prepared.unit_of_row[row], j)] += a[(row, j)];
        }
    }
    let mut influence = known.clone();
    for nuisance in &prepared.nuisances {
        nuisance.add(a.as_ref(), &mut influence)?;
    }
    let vmat = Mat::from_fn(p, p, |i, j| v[i * p + j]);
    let information = inverse(vmat.as_ref(), &Attempt::SYMMETRIC)?.x;
    let minus_information = Mat::from_fn(p, p, |i, j| -information[(i, j)]);
    let ones = Clusters::singletons(prepared.n_units)?;
    let form = |psi: &Mat<f64>| -> Result<Mat<f64>> {
        let b = meat(psi.as_ref(), |_| 1.0, Some(&ones))?;
        sandwich(minus_information.as_ref(), b.as_ref(), &Attempt::SYMMETRIC).map_err(Error::from)
    };
    let adjusted = form(&influence)?;
    let ignoring = form(&known)?;
    let flat = |m: &Mat<f64>| -> Vec<f64> {
        (0..p)
            .flat_map(|i| (0..p).map(move |j| (i, j)))
            .map(|(i, j)| m[(i, j)])
            .collect()
    };
    let covariance = flat(&adjusted);
    let known_weights_covariance = flat(&ignoring);
    let se = |c: &[f64]| {
        (0..p)
            .map(|i| Some(c[i * p + i]).filter(|v| *v >= 0.0).map(f64::sqrt))
            .collect()
    };
    Ok(EstimatedCox {
        coefficients: coefficients.iter().copied().map(Some).collect(),
        se: se(&covariance),
        known_weights_se: se(&known_weights_covariance),
        covariance: covariance::from_values(p, &covariance)?,
        known_weights_covariance: covariance::from_values(p, &known_weights_covariance)?,
        weight_covariance: None,
        n_units: prepared.n_units,
        fit: model,
    })
}
