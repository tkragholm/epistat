//! Weights from the generalised propensity score checked against R 4.6 and
//! `WeightIt` 2.1: the weights, the outcome coefficients and the M-estimation
//! covariance of `glm_weightit` for a treatment with three levels (ATE, ATT
//! with sample weights and clusters, stabilised ATE, a logistic outcome) and
//! for a continuous treatment, and the balance statistics. See `data/gps.R`.
//!
//! # The tolerances
//!
//! The script takes each treatment model to the root of its estimating
//! equations. The crate stops its multinomial fit at a step of `1e-10`
//! relative to `1 + max |b|` (`Multinom`), and the Newton step before it
//! leaves the coefficients within about the square of that, so they agree to
//! well below `1e-10` relative; a log weight moves by at most `1e-10 sum_j
//! |x_ij| |b_j|`, below `TREATMENT = 1e-9` for these data (covariates below 4
//! in absolute value, coefficients below 2). The outcome coefficients are
//! weighted means and move by the same relative amount, plus the rounding of
//! the weighted least squares solve (Higham 2002, 19.3, `p kappa eps` with
//! `kappa` below 10 here, and a factor 16 for the sums over the rows). The
//! covariances of the script use the Jacobian of `numDeriv`; four times the
//! largest relative difference between its steps `1e-4` and `1e-3` is added.
//! The balance statistics are sums of the weights times the covariates
//! divided by a scale, so they move as the weights.

use epistat_causal::balancing::WeightVariance;
use epistat_causal::gps::{GpsInput, GpsOptions, GpsTreatment, GpsWeights, gps_weights};
use epistat_causal::{CaseWeights, Estimand};
use epistat_glm::Family;
use epistat_linalg::Mat;
use epistat_testkit::load_json;
use serde::Deserialize;

const TREATMENT: f64 = 1e-9;
const EPS: f64 = f64::EPSILON;

#[derive(Deserialize)]
struct Versions {
    r: String,
    weightit: String,
}

#[derive(Deserialize)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "the flags of the R scenarios"
)]
struct Scenario {
    name: String,
    focal: Option<usize>,
    stabilize: bool,
    continuous: bool,
    logistic: bool,
    weighted: bool,
    clustered: bool,
    weights: Vec<f64>,
    coefficients: Vec<f64>,
    vcov: Vec<Vec<f64>>,
    vcov_alt: Vec<Vec<f64>>,
    balance_before: Vec<f64>,
    balance_after: Vec<f64>,
}

#[derive(Deserialize)]
struct Reference {
    versions: Versions,
    a: Vec<usize>,
    ac: Vec<f64>,
    x1: Vec<f64>,
    x2: Vec<f64>,
    y: Vec<f64>,
    yb: Vec<f64>,
    sw: Vec<f64>,
    cl: Vec<u32>,
    scenarios: Vec<Scenario>,
}

fn fit(r: &Reference, s: &Scenario) -> GpsWeights {
    let n = r.a.len();
    let design = Mat::from_fn(n, 3, |i, j| [1.0, r.x1[i], r.x2[i]][j]);
    let treatment = if s.continuous {
        GpsTreatment::Continuous(&r.ac)
    } else {
        GpsTreatment::Levels(&r.a)
    };
    let input = GpsInput {
        treatment,
        design: design.as_ref(),
        weight: s
            .weighted
            .then(|| CaseWeights::new(&r.sw).expect("weights")),
    };
    gps_weights(
        &input,
        &GpsOptions {
            estimand: if s.focal.is_some() {
                Estimand::Att
            } else {
                Estimand::Ate
            },
            focal: s.focal,
            stabilise: s.stabilize,
            ..GpsOptions::default()
        },
    )
    .expect("gps_weights")
}

fn largest(m: &[Vec<f64>]) -> f64 {
    m.iter().flatten().fold(0.0_f64, |a, b| a.max(b.abs()))
}

#[test]
fn weights_and_outcome_models_match_weightit() {
    let r: Reference = load_json(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/gps.json"));
    assert!(r.versions.r.starts_with("R version 4."));
    assert!(r.versions.weightit.starts_with("2."));
    let n = r.a.len();
    for s in &r.scenarios {
        let name = &s.name;
        let w = fit(&r, s);
        for (i, (&got, &want)) in w.weights().iter().zip(&s.weights).enumerate() {
            assert!(
                (got - want).abs() <= TREATMENT * want,
                "{name} weight {i}: {got} against {want}"
            );
        }
        // The outcome on the levels (intercept and the indicators of levels 1
        // and 2), or on the continuous treatment.
        let design = if s.continuous {
            Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { r.ac[i] })
        } else {
            Mat::from_fn(n, 3, |i, j| match j {
                0 => 1.0,
                _ => f64::from(u8::from(r.a[i] == j)),
            })
        };
        let cluster = s.clustered.then_some(r.cl.as_slice());
        let model = if s.logistic {
            w.weighted_glm(
                &r.yb,
                design.as_ref(),
                Family::Binomial,
                cluster,
                WeightVariance::Estimated,
            )
        } else {
            w.weighted_regression(&r.y, design.as_ref(), cluster, WeightVariance::Estimated)
        }
        .expect("outcome model");
        let k = design.ncols() as f64;
        let bound = TREATMENT + 16.0 * k * 10.0 * EPS;
        for (got, want) in model.coefficients.iter().zip(&s.coefficients) {
            assert!(
                (got - want).abs() <= bound * want.abs().max(1.0),
                "{name}: {got} against {want}"
            );
        }
        let scale = largest(&s.vcov);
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
                let got = model.covariance.get(a, b).expect("covariance");
                assert!(
                    (got - want).abs() <= tolerance * scale,
                    "{name} covariance ({a}, {b}): {got} against {want}, tolerance {tolerance}"
                );
            }
        }
        let x = Mat::from_fn(n, 2, |i, j| if j == 0 { r.x1[i] } else { r.x2[i] });
        let balance = w.balance(x.as_ref()).expect("balance");
        for (j, b) in balance.iter().enumerate() {
            for (got, want) in [
                (b.before.expect("before"), s.balance_before[j]),
                (b.after.expect("after"), s.balance_after[j]),
            ] {
                assert!(
                    (got - want).abs() <= 4.0 * bound,
                    "{name} balance {j}: {got} against {want}"
                );
            }
        }
    }
}
