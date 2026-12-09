//! Weighted least squares with the elastic-net penalty, fitted by
//! [`epistat_glm::ElasticNet`] with the Gaussian family.

use epistat_core::{CaseWeights, FitPolicy};
use epistat_glm::engine::GlmData;
use epistat_glm::{ElasticNet, Family, PenaltyFactors, ResponseScaling};
use epistat_linalg::{Mat, MatRef};

use super::Regularisation;
use crate::Error;

/// The bound on the largest variance-weighted squared coefficient change.
const TOLERANCE: f64 = 1e-14;

/// Minimises
///
/// $$
/// \frac{1}{2} \sum_i w_i (z_i - x_i^\top b)^2 + \lambda \sum_{j \ge 1} \left( \alpha \lvert b_j \rvert + \frac{1 - \alpha}{2} b_j^2 \right)
/// $$
///
/// over the columns of `x` as given, with the first column, the intercept
/// $b_0$, unpenalised.
///
/// The penalty is on the sum scale of the weights. The fit is `ElasticNet`'s, whose
/// penalty is per unit of weight, so it is run with $\lambda / \sum_i w_i$,
/// [`ResponseScaling::None`], which leaves the response unscaled, and
/// [`PenaltyFactors::AsGiven`], which leaves the factors as written. glmnet's own Gaussian
/// objective divides the ridge term by the weighted standard deviation of `z`.
/// A fit that reaches the pass limit without meeting the tolerance is returned as it
/// stands.
pub(super) fn elastic_net_wls(
    x: MatRef<'_, f64>,
    weights: MatRef<'_, f64>,
    z: MatRef<'_, f64>,
    regularisation: Regularisation,
) -> Result<Mat<f64>, Error> {
    let Regularisation::ElasticNet { lambda, alpha } = regularisation else {
        return Err(Error::Singular);
    };

    let n = x.nrows();
    let p = x.ncols();
    let w: Vec<f64> = (0..n).map(|i| weights[(i, 0)]).collect();
    let target: Vec<f64> = (0..n).map(|i| z[(i, 0)]).collect();
    let total_weight = epistat_stats::sum::lanes::sum(&w);
    if !(total_weight.is_finite() && total_weight > 0.0) {
        return Err(Error::Singular);
    }
    let penalty_factor = super::irls::penalty_factors(p);

    // A fit that reaches the pass limit is used as it stands.
    let model = ElasticNet::new(Family::Gaussian, lambda / total_weight, alpha)
        .tolerance(TOLERANCE)
        .scaling(ResponseScaling::None)
        .penalty_factor(penalty_factor)
        .penalty_scaling(PenaltyFactors::AsGiven)
        .policy(FitPolicy::strict().accept_non_convergence());
    let weights = CaseWeights::new(&w).map_err(|_| Error::Singular)?;
    let data = GlmData::builder(x, &target)
        .weights(weights)
        .build()
        .map_err(|_| Error::Singular)?;
    let fit = model.fit_data(&data).map_err(|_| Error::Singular)?;
    Ok(Mat::from_fn(p, 1, |j, _| fit.estimates()[j]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[derive(Deserialize)]
    struct Case {
        alpha: f64,
        lambda: f64,
        exclude_intercept: bool,
        beta: Vec<f64>,
    }

    #[derive(Deserialize)]
    struct Fixture {
        x: Vec<Vec<f64>>,
        z: Vec<f64>,
        weights: Vec<f64>,
        cases: Vec<Case>,
    }

    /// The fit against `glmnet(family = "gaussian", weights = w, standardize = FALSE)` on
    /// the same design, with $\lambda$ and $\alpha$ mapped to glmnet's scaling as described in
    /// `tests/r/elastic_net_reference.R`.
    #[test]
    fn matches_glmnet() {
        let text = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/reference/elastic_net_glmnet.json"
        ))
        .expect("fixture");
        let fixture: Fixture = serde_json::from_str(&text).expect("fixture parses");
        let n = fixture.z.len();
        let p = fixture.x[0].len();
        let x = Mat::from_fn(n, p, |i, j| fixture.x[i][j]);
        let z = Mat::from_fn(n, 1, |i, _| fixture.z[i]);
        let weights = Mat::from_fn(n, 1, |i, _| fixture.weights[i]);

        let mut worst = 0.0_f64;
        let mut worst_kkt = 0.0_f64;
        // The intercept is never penalised, so the fixture's cases with a
        // penalised intercept do not apply.
        for case in fixture.cases.iter().filter(|case| case.exclude_intercept) {
            let beta = elastic_net_wls(
                x.as_ref(),
                weights.as_ref(),
                z.as_ref(),
                Regularisation::ElasticNet {
                    lambda: case.lambda,
                    alpha: case.alpha,
                },
            )
            .expect("elastic net fit");
            let reference = &case.beta;
            let deviation = (0..p)
                .map(|j| (beta[(j, 0)] - reference[j]).abs())
                .fold(0.0, f64::max);
            worst = worst.max(deviation);
            worst_kkt = worst_kkt.max(kkt_violation(&x, &z, &weights, &beta, case));
        }
        assert!(worst < 1e-9, "worst deviation {worst}");
        assert!(worst_kkt < 1e-5, "worst KKT violation {worst_kkt}");
    }

    /// Largest violation of the subgradient conditions of the penalised objective: for
    /// each penalised coefficient $b_j$ the gradient
    /// $-\sum_i w_i x_{ij} (z_i - x_i^\top b) + \lambda (1 - \alpha) b_j$ must equal
    /// $-\lambda \alpha \operatorname{sign}(b_j)$ at a non-zero $b_j$ and lie within
    /// $[-\lambda \alpha, \lambda \alpha]$ at zero. An unpenalised coefficient has zero
    /// gradient.
    fn kkt_violation(
        x: &Mat<f64>,
        z: &Mat<f64>,
        weights: &Mat<f64>,
        beta: &Mat<f64>,
        case: &Case,
    ) -> f64 {
        let (n, p) = (x.nrows(), x.ncols());
        let mut worst = 0.0_f64;
        for j in 0..p {
            let mut gradient = 0.0;
            for i in 0..n {
                let fitted: f64 = (0..p).map(|k| x[(i, k)] * beta[(k, 0)]).sum();
                gradient -= weights[(i, 0)] * x[(i, j)] * (z[(i, 0)] - fitted);
            }
            let b = beta[(j, 0)];
            let violation = if j == 0 {
                gradient.abs()
            } else {
                let g = gradient + case.lambda * (1.0 - case.alpha) * b;
                let l1 = case.lambda * case.alpha;
                if b == 0.0 {
                    (g.abs() - l1).max(0.0)
                } else {
                    (g + l1 * b.signum()).abs()
                }
            };
            worst = worst.max(violation);
        }
        worst
    }
}
