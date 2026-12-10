//! Inverse probability weighting for a missing covariate checked against the
//! analysis written out in R 4.6 (`data/ipw_missing.R`): the response model,
//! the outcome model on the complete persons with the weights, and the
//! covariance of the stacked estimating equations of both, for a logistic
//! outcome, a linear outcome with stabilised weights, sample weights and
//! clusters, and a Poisson outcome with 30 per cent complete.
//!
//! # The tolerances
//!
//! Both sides fit by IRLS to the root of the estimating equations (R to a
//! relative change of the deviance of `1e-14`, the crate until the
//! coefficients move by less than `1e-10`, after which the next step is below
//! the rounding), so the coefficients agree to the rounding of the weighted
//! solves, `16 p kappa eps`
//! relative to `max(|b|, 1)` (Higham 2002, 19.3), with `kappa` the larger
//! condition number of the two information matrices, recorded by R, `p` the
//! number of parameters of both models and the factor 16 for the sums over the
//! rows. The probabilities move by the same relative amount. The covariance is
//! a product of the inverse of the stacked derivative and the scores, so it
//! moves by `4` times that, plus four times the relative difference between
//! the numerical Jacobians of R at steps `1e-4` and `1e-3`.

use epistat_causal::CaseWeights;
use epistat_causal::balancing::WeightVariance;
use epistat_causal::engine::{ResponseInput, ResponseOptions, response_weights};
use epistat_core::Stabilisation;
use epistat_glm::Family;
use epistat_linalg::Mat;
use epistat_testkit::load_json;
use serde::Deserialize;

const EPS: f64 = f64::EPSILON;

#[derive(Deserialize)]
struct Versions {
    r: String,
}

#[derive(Deserialize)]
struct Scenario {
    name: String,
    family: String,
    stabilize: bool,
    weighted: bool,
    clustered: bool,
    complete: Vec<bool>,
    y: Vec<f64>,
    x: Vec<f64>,
    probability: Vec<f64>,
    alpha: Vec<f64>,
    coefficients: Vec<f64>,
    vcov: Vec<Vec<f64>>,
    vcov_alt: Vec<Vec<f64>>,
    kappa: f64,
}

#[derive(Deserialize)]
struct Reference {
    versions: Versions,
    z1: Vec<f64>,
    z2: Vec<f64>,
    sw: Vec<f64>,
    cl: Vec<u32>,
    scenarios: Vec<Scenario>,
}

fn close(got: &[f64], want: &[f64], tolerance: f64, what: &str) {
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= tolerance * w.abs().max(1.0),
            "{what}: {g} against {w}, tolerance {tolerance}"
        );
    }
}

#[test]
fn weighted_complete_cases_match_the_r_analysis() {
    let r: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/ipw_missing.json"
    ));
    assert!(r.versions.r.starts_with("R version 4."));
    let n = r.z1.len();
    for s in &r.scenarios {
        let name = &s.name;
        let z = Mat::from_fn(n, 4, |i, j| [1.0, r.z1[i], r.z2[i], s.y[i]][j]);
        let w = response_weights(
            &ResponseInput {
                complete: &s.complete,
                design: z.as_ref(),
                weight: s
                    .weighted
                    .then(|| CaseWeights::new(&r.sw).expect("weights")),
            },
            &ResponseOptions {
                stabilisation: if s.stabilize {
                    Stabilisation::Marginal
                } else {
                    Stabilisation::None
                },
                ..ResponseOptions::default()
            },
        )
        .expect("response_weights");
        let p = 4.0 + 3.0 + f64::from(u8::from(s.stabilize));
        let bound = 16.0 * p * s.kappa * EPS;
        close(
            w.response_coefficients(),
            &s.alpha,
            bound,
            &format!("{name} alpha"),
        );
        close(w.probability(), &s.probability, bound, &format!("{name} p"));
        let x = Mat::from_fn(n, 3, |i, j| [1.0, s.x[i], r.z1[i]][j]);
        let cluster = s.clustered.then_some(r.cl.as_slice());
        let family = match s.family.as_str() {
            "binomial" => Family::Binomial,
            "poisson" => Family::Poisson,
            _ => Family::Gaussian,
        };
        let fit = w
            .weighted_glm_data(&s.y, x.as_ref(), family, cluster, WeightVariance::Estimated)
            .expect("outcome model");
        close(
            fit.estimates(),
            &s.coefficients,
            bound,
            &format!("{name} beta"),
        );
        if family == Family::Gaussian {
            let ls = w
                .weighted_regression_data(&s.y, x.as_ref(), cluster, WeightVariance::Estimated)
                .expect("least squares");
            close(
                ls.estimates(),
                &s.coefficients,
                bound,
                &format!("{name} ls"),
            );
        }
        let scale = s.vcov.iter().flatten().fold(0.0_f64, |a, b| a.max(b.abs()));
        let fd = s
            .vcov
            .iter()
            .flatten()
            .zip(s.vcov_alt.iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max)
            / scale;
        let tolerance = 4.0 * bound + 4.0 * fd;
        for (a, row) in s.vcov.iter().enumerate() {
            for (b, &want) in row.iter().enumerate() {
                let got = fit.covariance().get(a, b).expect("covariance");
                assert!(
                    (got - want).abs() <= tolerance * scale,
                    "{name} covariance ({a}, {b}): {got} against {want}, tolerance {tolerance}"
                );
            }
        }
    }
}
