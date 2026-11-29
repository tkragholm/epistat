//! Model-based and sandwich covariance of the two parts.

use epistat_linalg::{Mat, MatRef};

use super::TwoPartOptions;
use super::irls::{logistic, ridge_from_regularization};
use crate::Error;
use crate::covariance::{sandwich, score_meat};
use crate::matrix_ops::map_mat;
use crate::utils::{
    add_ridge_to_diagonal, linear_predictor, solve_linear_system, weighted_xtx_ref,
};

/// Logit-part covariance: model-based, or the sandwich when `robust` is set, with
/// cluster-robust meat when `clusters` is given; `None` when the information matrix
/// is singular.
pub(super) fn covariance_logit(
    x: MatRef<'_, f64>,
    y: MatRef<'_, f64>,
    weights: MatRef<'_, f64>,
    beta: &Mat<f64>,
    clusters: Option<&[u32]>,
    options: TwoPartOptions,
    robust: bool,
) -> Result<Option<Mat<f64>>, Error> {
    let eta = linear_predictor(x, beta);
    let p = logistic(&eta);
    let irls_weights = Mat::from_fn(p.nrows(), 1, |i, _| {
        let value = p[(i, 0)] * (1.0 - p[(i, 0)]);
        (value.max(options.min_weight)) * weights[(i, 0)]
    });

    let mut xtwx = weighted_xtx_ref(x, irls_weights.as_ref())?;
    if let Some((lambda, exclude_intercept)) = ridge_from_regularization(options.regularization)
        && lambda > 0.0
    {
        add_ridge_to_diagonal(&mut xtwx, lambda, exclude_intercept);
    }
    if !robust {
        return Ok(covariance_from_information(&xtwx));
    }

    // The logit score under the canonical link is `x_i (y_i - p_i)` times the prior
    // weight. The variance p(1 - p) belongs in the bread only.
    let residuals = Mat::from_fn(y.nrows(), 1, |i, _| {
        (y[(i, 0)] - p[(i, 0)]) * weights[(i, 0)]
    });
    let (meat, _) = score_meat(x, |i| residuals[(i, 0)], clusters)?;
    Ok(sandwich(xtwx.as_ref(), meat.as_ref()))
}

/// Gamma-part covariance: the inverse information at unit dispersion, or the
/// sandwich when `robust` is set, with cluster-robust meat when `clusters` is
/// given; `None` when the information matrix is singular.
pub(super) fn covariance_gamma(
    x: MatRef<'_, f64>,
    y: MatRef<'_, f64>,
    weights: MatRef<'_, f64>,
    beta: &Mat<f64>,
    clusters: Option<&[u32]>,
    options: TwoPartOptions,
    robust: bool,
) -> Result<Option<Mat<f64>>, Error> {
    let eta = linear_predictor(x, beta);
    let mu = map_mat(&eta, f64::exp);

    let mut xtx = weighted_xtx_ref(x, weights)?;
    if let Some((lambda, exclude_intercept)) = ridge_from_regularization(options.regularization)
        && lambda > 0.0
    {
        add_ridge_to_diagonal(&mut xtx, lambda, exclude_intercept);
    }
    if !robust {
        return Ok(covariance_from_information(&xtx));
    }

    let residuals = Mat::from_fn(y.nrows(), 1, |i, _| {
        ((y[(i, 0)] - mu[(i, 0)]) / mu[(i, 0)]) * weights[(i, 0)]
    });
    let (meat, _) = score_meat(x, |i| residuals[(i, 0)], clusters)?;
    Ok(sandwich(xtx.as_ref(), meat.as_ref()))
}

/// The inverse of `information`, `None` when it is singular.
fn covariance_from_information(information: &Mat<f64>) -> Option<Mat<f64>> {
    let identity = Mat::<f64>::identity(information.nrows(), information.ncols());
    solve_linear_system(information, &identity).ok()
}
