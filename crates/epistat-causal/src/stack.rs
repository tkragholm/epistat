//! Influence functions of stacked estimating equations: those of a fitted
//! generalised linear model, and those of an estimator whose rows carry weights
//! estimated by another model.
//!
//! An estimator `theta` with per-person scores `U_i(theta)` that carry a weight
//! `w_i(phi)`, where `phi` has the influence functions `phi_i`, has on the
//! dfbeta scale
//!
//! ```text
//! IF_i = H^-1 ( U_i + B phi_i ),    B = sum_j U_j dlog_j',    dlog_j = d log w_j / d phi
//! ```
//!
//! with `H^-1` the inverse of the derivative of `sum U_i` (Newey and McFadden
//! 1994, section 6). The term `B phi_i` is what the estimation of the weights
//! adds; a row whose scores are all 0, such as a row of weight 0, adds nothing
//! and is skipped, so its derivative is never formed.

use epistat_glm::{Family, Fit, Glm, GlmData, Link};
use epistat_inference::{Influence, InfluenceScale, Keys};
use epistat_linalg::design::independent_columns;
use epistat_linalg::{Attempt, Mat, MatRef, inverse, weighted_gram, weighted_xtz};

use epistat_core::check;

use crate::aipw::canonical;
use crate::balance::{WeightVariance, WeightedRegression};
use crate::error::{Error, Model, Result};
use crate::shared::{
    check_finite, check_len, clusters, compensated, finite_design, fit_glm, glm_data, row_keys,
    rule,
};

/// The influence of the parameters of the weights and the derivative of the
/// log weights with respect to them, one row per person.
#[derive(Debug, Clone)]
pub(crate) struct Nuisance {
    pub influence: Mat<f64>,
    pub dlog: Mat<f64>,
}

/// The coefficients of a weighted least squares stage and their influence
/// functions, `influence[j][i]` for coefficient `j` and person `i`, on the
/// dfbeta scale.
pub(crate) struct Stage {
    pub theta: Vec<f64>,
    pub influence: Vec<Vec<f64>>,
}

/// The influence functions `H^-1 (U_i + B phi_i)` of the module documentation,
/// from `bread = H^-1` and the scores `scores[j][i]` of parameter `j` and
/// person `i`; `H^-1 U_i` when `nuisance` is `None`, the weights taken as
/// given.
pub(crate) fn estimated_influence(
    bread: MatRef<'_, f64>,
    scores: &[Vec<f64>],
    nuisance: Option<&Nuisance>,
) -> Vec<Vec<f64>> {
    let k = scores.len();
    let n = scores.first().map_or(0, Vec::len);
    let d = nuisance.map_or(0, |u| u.influence.ncols());
    let mut b = Mat::<f64>::zeros(k, d);
    if let Some(u) = nuisance {
        for i in 0..n {
            if scores.iter().all(|s| s[i] == 0.0) {
                continue;
            }
            for (a, score) in scores.iter().enumerate() {
                let za = score[i];
                for e in 0..d {
                    b[(a, e)] += za * u.dlog[(i, e)];
                }
            }
        }
    }
    match nuisance {
        Some(u) => corrected_influence(bread, scores, &[(b.as_ref(), u.influence.as_ref())]),
        None => corrected_influence(bread, scores, &[]),
    }
}

/// The influence functions `H^-1 (U_i + sum_t B_t phi_ti)` from `bread =
/// H^-1`, the scores `scores[j][i]` and correction terms `(B_t, phi_t)`, each
/// the derivative of the summed scores with respect to an estimated parameter
/// and that parameter's influence functions, one row per person.
pub(crate) fn corrected_influence(
    bread: MatRef<'_, f64>,
    scores: &[Vec<f64>],
    corrections: &[(MatRef<'_, f64>, MatRef<'_, f64>)],
) -> Vec<Vec<f64>> {
    let k = scores.len();
    let n = scores.first().map_or(0, Vec::len);
    let mut influence = vec![vec![0.0; n]; k];
    let mut v = vec![0.0; k];
    for i in 0..n {
        for (a, va) in v.iter_mut().enumerate() {
            let mut x = scores[a][i];
            for (b, phi) in corrections {
                for e in 0..phi.ncols() {
                    x += b[(a, e)] * phi[(i, e)];
                }
            }
            *va = x;
        }
        for (a, column) in influence.iter_mut().enumerate() {
            column[i] = (0..k).map(|c| bread[(a, c)] * v[c]).sum();
        }
    }
    influence
}

/// The weighted least squares fit of `outcome` on `design` with the weights
/// `s w`, and the influence functions of its coefficients, with the term of
/// the estimated weights for [`WeightVariance::Estimated`].
pub(crate) fn least_squares(
    sample_weight: &[f64],
    weights: &[f64],
    nuisance: &Nuisance,
    outcome: &[f64],
    design: MatRef<'_, f64>,
    variance: WeightVariance,
) -> Result<Stage> {
    let n = weights.len();
    check_len("outcome", outcome.len(), n)?;
    check_len("design", design.nrows(), n)?;
    check_finite("outcome", outcome)?;
    let k = design.ncols();
    check::non_empty("design", k)?;
    finite_design("design", design)?;
    let total: Vec<f64> = (0..n).map(|i| sample_weight[i] * weights[i]).collect();
    let model = Model::Regression;
    let keep =
        independent_columns(design, &total, None, 1e-8).map_err(|e| Error::linalg(model, e))?;
    if let Some(column) = keep.iter().position(|&x| !x) {
        return Err(Error::Aliased { model, column });
    }
    let h = weighted_gram(design, &total).map_err(|e| Error::linalg(model, e))?;
    let rhs = weighted_xtz(design, &total, outcome).map_err(|e| Error::linalg(model, e))?;
    let hinv = inverse(h.as_ref(), &Attempt::SYMMETRIC)
        .map_err(|_| Error::Singular { model })?
        .x;
    let theta: Vec<f64> = (0..k)
        .map(|a| compensated((0..k).map(|b| hinv[(a, b)] * rhs[(b, 0)])))
        .collect();
    let resid: Vec<f64> = (0..n)
        .map(|i| outcome[i] - (0..k).map(|j| design[(i, j)] * theta[j]).sum::<f64>())
        .collect();
    let scores: Vec<Vec<f64>> = (0..k)
        .map(|a| {
            (0..n)
                .map(|i| total[i] * resid[i] * design[(i, a)])
                .collect()
        })
        .collect();
    let estimated = (variance == WeightVariance::Estimated).then_some(nuisance);
    let influence = estimated_influence(hinv.as_ref(), &scores, estimated);
    Ok(Stage { theta, influence })
}

/// The influence function of the columns `columns`, one value per person, on
/// the per-unit scale with the persons as units and the crate's rule.
pub(crate) fn row_influence(columns: &[&[f64]], n: usize, clustered: bool) -> Result<Influence> {
    let values: Vec<f64> = columns.iter().flat_map(|c| c.iter().copied()).collect();
    Influence::from_values(
        values,
        Keys::Rows(row_keys(0..n)?),
        columns.len(),
        InfluenceScale::Dfbeta,
        rule(clustered),
    )
    .map_err(Error::from)
}

/// The weighted least squares regression of `outcome` on `design` with the
/// weights `s w` and the covariance of its influence functions, clustered
/// when clusters are given.
pub(crate) fn weighted_regression(
    sample_weight: &[f64],
    weights: &[f64],
    nuisance: &Nuisance,
    outcome: &[f64],
    design: MatRef<'_, f64>,
    cluster: Option<&[u32]>,
    variance: WeightVariance,
) -> Result<WeightedRegression> {
    let n = weights.len();
    let clusters = clusters(cluster, n)?;
    let st = least_squares(sample_weight, weights, nuisance, outcome, design, variance)?;
    let columns: Vec<&[f64]> = st.influence.iter().map(Vec::as_slice).collect();
    let influence = row_influence(&columns, n, cluster.is_some())?;
    let covariance = influence.variance(clusters.as_ref()).map_err(Error::from)?;
    Ok(WeightedRegression {
        coefficients: st.theta,
        covariance,
        influence,
        variance,
    })
}

/// A generalised linear model of `outcome` on `design`, `family` with its
/// canonical link, fitted with the weights `s w`, and the covariance of the
/// influence functions of its coefficients, with the term of the estimated
/// weights for [`WeightVariance::Estimated`]; clustered when clusters are
/// given.
#[expect(
    clippy::too_many_arguments,
    reason = "the weights, the model and the variance"
)]
pub(crate) fn weighted_glm(
    sample_weight: &[f64],
    weights: &[f64],
    nuisance: &Nuisance,
    outcome: &[f64],
    design: MatRef<'_, f64>,
    family: Family,
    cluster: Option<&[u32]>,
    variance: WeightVariance,
) -> Result<WeightedRegression> {
    let n = weights.len();
    check_len("outcome", outcome.len(), n)?;
    check_len("design", design.nrows(), n)?;
    check_finite("outcome", outcome)?;
    let k = design.ncols();
    check::non_empty("design", k)?;
    finite_design("design", design)?;
    let clusters = clusters(cluster, n)?;
    let (link, _) = canonical(family)?;
    let total: Vec<f64> = (0..n).map(|i| sample_weight[i] * weights[i]).collect();
    let model = Model::Regression;
    let data = glm_data(design, outcome, Some(&total), None, model)?;
    let (fit, theta) = fit_glm(&root_glm(family, link), &data, model)?;
    let (scores, bread) = scores_and_bread(&fit, &data, model)?;
    let estimated = (variance == WeightVariance::Estimated).then_some(nuisance);
    let st = estimated_influence(bread.as_ref(), &scores, estimated);
    let columns: Vec<&[f64]> = st.iter().map(Vec::as_slice).collect();
    let influence = row_influence(&columns, n, cluster.is_some())?;
    let covariance = influence.variance(clusters.as_ref()).map_err(Error::from)?;
    Ok(WeightedRegression {
        coefficients: theta,
        covariance,
        influence,
        variance,
    })
}

/// A model fitted by R's rule and on until its coefficients stop moving, a
/// change below `1e-10` relative to the size of each column's part of the
/// linear predictor: the variance of stacked estimating equations holds at
/// their root, which R's rule on the deviance alone leaves about the size of
/// the last step away.
pub(crate) fn root_glm(family: Family, link: Link) -> Glm {
    Glm {
        coefficient_tolerance: Some(1e-10),
        ..Glm::new(family, link)
    }
}

/// The scores of a fit's coefficients, `scores[j][i]` for coefficient `j`
/// and row `i`, and the inverse of the derivative of their sum, `H^-1`:
/// `sandwich::estfun` and `sandwich::bread / N` of a `glm`, from
/// [`Fit::scores`] and [`Fit::bread`]. Both take the working weights of the
/// last iteration.
fn scores_and_bread(
    fit: &Fit,
    data: &GlmData<'_>,
    model: Model,
) -> Result<(Vec<Vec<f64>>, Mat<f64>)> {
    let scores = fit.scores(data).map_err(|e| Error::fit(model, e))?;
    let bread = fit.bread(data).map_err(|e| Error::fit(model, e))?;
    #[expect(
        clippy::cast_precision_loss,
        reason = "a count of rows, far below 2^53"
    )]
    let total = (fit.rank + fit.residual_df) as f64;
    let k = bread.n_rows();
    let columns = (0..k).map(|j| scores.column(j).collect()).collect();
    let inverse = Mat::from_fn(k, k, |a, b| bread.get(a, b).unwrap_or(f64::NAN) / total);
    Ok((columns, inverse))
}

/// The influence functions of a fit's coefficients on the dfbeta scale,
/// `influence[j][i]` for coefficient `j` and row `i`: `H^-1 U_i` of
/// [`estimated_influence`] with the scores and bread of `sandwich` for a
/// `glm`, [`Fit::influence_functions`]. `data` are the data of the fit.
pub(crate) fn fit_influence(fit: &Fit, data: &GlmData<'_>, model: Model) -> Result<Vec<Vec<f64>>> {
    let influence = fit
        .influence_functions(data)
        .map_err(|e| Error::fit(model, e))?;
    Ok((0..influence.n_columns())
        .map(|j| influence.column(j).collect())
        .collect())
}
