//! The super learner checked against `SuperLearner` 2.0.42 on the same folds.
//! See `data/superlearner.R`.
//!
//! # The tolerances
//!
//! The learners. R records for each learner a bound `b_k` on the difference
//! of its predictions from a fit by the same algorithm, over the fits to each
//! fold's training rows and to every row: for the glm learners the
//! coefficients of two IRLS runs with one stopping rule differ by `8 kappa
//! eps max(|beta|, 1)`, `kappa` the condition number of the information
//! matrix on scaled columns (as in `r_tmle.rs`), carried to a prediction by
//! the absolute design row; the natural spline basis adds `1e-13 sum |beta|`
//! for its values, which epistat-linalg's comparison with `splines` keeps
//! within 1e-14; the mean adds the rounding of its sum; the elastic net, run
//! to glmnet's `thresh = 1e-20` on both sides, adds twice the change of a last
//! pass, `sqrt(thresh / v_j)` on the standardised scale, for the passes that
//! would follow when each halves the error. The cross-validated predictions
//! and the predictions of the learners fitted to every row agree within
//! `b_k`.
//!
//! The weights. On R's cross-validated predictions both sides solve the same
//! problem. The least squares are solved exactly by both (Lawson and Hanson),
//! so the coefficients `b` differ by the rounding of a least-squares solve,
//! `16 eps (kappa + kappa^2 tan theta) |b|`, with `kappa` the condition number
//! of the weighted predictions of the positive coefficients and `theta` the
//! angle of the residual. For the log-likelihood R records the minimiser and
//! a bound on its distance from the exact one, `|g_P| / lambda_min(H)`, and
//! the Rust solver stops within `1e-12 max(1, |b|)` of it, plus the rounding
//! `16 kappa eps |b|` of the Hessian's condition number. The scaling to a sum
//! of 1 at most doubles an error relative to `sum b`. From the learners' own
//! predictions the weights move further by `L_k = sum_{i, m} |d alpha_k /
//! d Z_im| b_m`, the derivatives by the implicit function theorem on the
//! equations of the positive coefficients, which R records. `SuperLearner`'s
//! L-BFGS-B stops within about `1e-4` of the minimiser of the
//! log-likelihood, and its weights are compared with the distance R
//! recorded between them and the minimiser added.
//!
//! The risks move by `sum w |dL/dz| b_k / sum w`, and the super learner's
//! predictions by the weights' tolerance times the learners' predictions (on
//! the logit scale for the log-likelihood, with slope at most 1/4) and the
//! learners' bounds times the weights.

use epistat_causal::superlearner::{
    Combination, ElasticNetLearner, FoldAssignment, GlmLearner, Learner, LearnerData, MeanLearner,
    Predictor, SplineLearner, SuperLearner, combine,
};
use epistat_causal::{CaseWeights, Model};
use epistat_glm::Family;
use epistat_kernels::math;
use epistat_linalg::Mat;
use epistat_testkit::load_json;
use serde::Deserialize;

const EPS: f64 = f64::EPSILON;
const TRIM: f64 = 0.001;

#[derive(Deserialize)]
struct Versions {
    r: String,
    #[serde(rename = "SuperLearner")]
    superlearner: String,
    glmnet: String,
    nnls: String,
}

#[derive(Deserialize)]
struct SlScenario {
    name: String,
    outcome: String,
    method: String,
    y: Vec<f64>,
    weights: Vec<f64>,
    z: Vec<Vec<f64>>,
    risk: Vec<f64>,
    coef: Vec<f64>,
    sl_predict: Vec<f64>,
    library_predict: Vec<Vec<f64>>,
    bound: Vec<f64>,
    exact: Vec<f64>,
    beta: Vec<f64>,
    kappa: f64,
    tan_theta: f64,
    distance: f64,
    lip: Vec<f64>,
}

#[derive(Deserialize)]
struct Reference {
    versions: Versions,
    x1: Vec<f64>,
    x2: Vec<f64>,
    treatment: Vec<u8>,
    fold: Vec<usize>,
    superlearner: Vec<SlScenario>,
}

fn load() -> Reference {
    let r: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/superlearner.json"
    ));
    assert!(r.versions.r.starts_with("R version 4.6"));
    assert_eq!(r.versions.superlearner, "2.0.42");
    assert_eq!(r.versions.glmnet, "5.2");
    assert_eq!(r.versions.nnls, "1.6");
    r
}

/// The library of the R script, in its order.
fn library() -> Vec<Box<dyn Learner>> {
    vec![
        Box::new(MeanLearner),
        Box::new(GlmLearner::default()),
        Box::new(GlmLearner { interactions: true }),
        Box::new(SplineLearner::default()),
        Box::new(ElasticNetLearner {
            lambda: 0.01,
            mixing: 0.5,
            tolerance: 1e-20,
            ..ElasticNetLearner::default()
        }),
    ]
}

/// `None` for weights that are all 1, so that the path without weights runs.
#[expect(clippy::float_cmp, reason = "R writes weights of exactly 1")]
fn weights(w: &[f64]) -> Option<CaseWeights<'_>> {
    (!w.iter().all(|&v| v == 1.0)).then(|| CaseWeights::new(w).unwrap())
}

fn logit(p: f64) -> f64 {
    let p = p.clamp(TRIM, 1.0 - TRIM);
    math::ln(p / (1.0 - p))
}

#[test]
fn super_learner_matches_superlearner() {
    let r = load();
    let n = r.x1.len();
    let nf = n as f64;
    let a: Vec<f64> = r.treatment.iter().map(|&t| f64::from(t)).collect();
    let x = Mat::from_fn(n, 3, |i, j| [r.x1[i], r.x2[i], a[i]][j]);
    for s in &r.superlearner {
        let log_likelihood = s.method == "method.NNloglik";
        let combination = if log_likelihood {
            Combination::LogLikelihood
        } else {
            Combination::LeastSquares
        };
        let family = if s.outcome == "binary" {
            Family::Binomial
        } else {
            Family::Gaussian
        };
        let weight = weights(&s.weights);
        let data = LearnerData {
            x: x.as_ref(),
            y: &s.y,
            weight,
            cluster: None,
            family,
            model: Model::Outcome,
        };
        let learner = SuperLearner {
            folds: FoldAssignment::Given(r.fold.clone()),
            combination: Some(combination),
            ..SuperLearner::new(library(), epistat_causal::Seed(1))
        };
        let fit = learner.train(&data).unwrap();
        assert_eq!(fit.fold(), r.fold);
        let k = s.z.len();
        let total: f64 = s.weights.iter().sum();
        // The learners' cross-validated predictions and risks.
        for j in 0..k {
            let got: Vec<f64> = fit.out_of_fold().column(j).collect();
            for i in 0..n {
                assert!(
                    (got[i] - s.z[j][i]).abs() <= s.bound[j],
                    "{} learner {j} row {i}: {} against {}, bound {:e}",
                    s.name,
                    got[i],
                    s.z[j][i],
                    s.bound[j]
                );
            }
            let slope: f64 = (0..n)
                .map(|i| {
                    let (z, y) = (s.z[j][i], s.y[i]);
                    let d = if log_likelihood {
                        (y / z - (1.0 - y) / (1.0 - z)).abs()
                    } else {
                        2.0 * (z - y).abs()
                    };
                    s.weights[i] * d
                })
                .sum::<f64>()
                / total;
            let tol = slope * s.bound[j] + 16.0 * nf * EPS * s.risk[j].max(1.0);
            assert!(
                (fit.risk()[j] - s.risk[j]).abs() <= tol,
                "{} risk {j}: {} against {}",
                s.name,
                fit.risk()[j],
                s.risk[j]
            );
        }
        // The weights on R's cross-validated predictions.
        let norm = s.beta.iter().map(|b| b * b).sum::<f64>().sqrt();
        let scale = s.beta.iter().fold(1.0_f64, |m, &b| m.max(b.abs()));
        let sum: f64 = s.beta.iter().sum();
        let solve = if log_likelihood {
            s.distance + 1e-12 * scale + 16.0 * s.kappa * EPS * norm
        } else {
            16.0 * EPS * (s.kappa + s.kappa * s.kappa * s.tan_theta) * norm
        };
        let tol_weight = 2.0 * solve / sum;
        let z = Mat::from_fn(n, k, |i, j| s.z[j][i]);
        let on_r = combine(z.as_ref(), &s.y, weight, combination, TRIM).unwrap();
        for j in 0..k {
            assert!(
                (on_r.estimates()[j] - s.exact[j]).abs() <= tol_weight,
                "{} weight {j} on R's predictions: {} against {}, tolerance {tol_weight:e}",
                s.name,
                on_r.estimates()[j],
                s.exact[j]
            );
            assert!(
                (on_r.risk()[j] - s.risk[j]).abs() <= 16.0 * nf * EPS * s.risk[j].max(1.0),
                "{} risk {j} on R's predictions",
                s.name
            );
        }
        // The weights from the learners' own predictions, against the
        // minimiser and against SuperLearner's.
        let tol_own: Vec<f64> = (0..k).map(|j| tol_weight + s.lip[j]).collect();
        for j in 0..k {
            let got = fit.estimates()[j];
            assert!(
                (got - s.exact[j]).abs() <= tol_own[j],
                "{} weight {j}: {got} against {}, tolerance {:e}",
                s.name,
                s.exact[j],
                tol_own[j]
            );
            let gap = (s.coef[j] - s.exact[j]).abs();
            assert!(
                (got - s.coef[j]).abs() <= gap + tol_own[j],
                "{} weight {j} against SuperLearner",
                s.name
            );
        }
        // The learners fitted to every row, and the super learner.
        let library = fit.predict_library(x.as_ref()).unwrap();
        for j in 0..k {
            for i in 0..n {
                assert!(
                    (library[j][i] - s.library_predict[j][i]).abs() <= s.bound[j],
                    "{} learner {j} on every row, row {i}",
                    s.name
                );
            }
        }
        let predicted = fit.predict(x.as_ref()).unwrap();
        for i in 0..n {
            let f: Vec<f64> = (0..k).map(|j| s.library_predict[j][i]).collect();
            let tol = if log_likelihood {
                let inside = |p: f64| p > TRIM && p < 1.0 - TRIM;
                0.25 * (0..k)
                    .map(|j| {
                        let moved = if inside(f[j]) {
                            s.bound[j] / (f[j] * (1.0 - f[j]))
                        } else {
                            0.0
                        };
                        s.exact[j] * moved
                            + logit(f[j]).abs() * (tol_own[j] + (s.coef[j] - s.exact[j]).abs())
                    })
                    .sum::<f64>()
            } else {
                (0..k)
                    .map(|j| {
                        s.exact[j] * s.bound[j]
                            + f[j].abs() * (tol_own[j] + (s.coef[j] - s.exact[j]).abs())
                    })
                    .sum::<f64>()
            } + 16.0 * EPS * s.sl_predict[i].abs().max(1.0);
            assert!(
                (predicted[i] - s.sl_predict[i]).abs() <= tol,
                "{} prediction {i}: {} against {}, tolerance {tol:e}",
                s.name,
                predicted[i],
                s.sl_predict[i]
            );
        }
    }
}
