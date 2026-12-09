//! G-estimation of structural nested mean models checked against `DTRreg` 2.4
//! and the estimating equations written out in R 4.6 (`data/snm.R`): a point
//! treatment, two stages, and two stages with sample weights and clusters. R
//! checks its solution against `DTRreg`'s blip parameters and per-stage
//! sandwich and writes the blip parameters, the coefficients of the
//! treatment-free and treatment models, the sandwich of each stage alone and
//! that of the stacked estimating equations of every stage and treatment model.
//!
//! # The tolerances
//!
//! Both sides fit the treatment models by IRLS to the root and solve each
//! stage's linear system exactly, so the estimates agree to the rounding of
//! the weighted solves, `16 p kappa eps` relative to `max(|b|, 1)` (Higham
//! 2002, 19.3), with `kappa` the largest condition number of the treatment
//! models' information and the stages' systems, recorded by R, `p` the number
//! of parameters and the factor 16 for the sums over the rows. The sandwich of
//! each stage alone is a product of the inverse of the system and the scores,
//! so it moves by `4` times that, relative to its largest entry. The stacked
//! sandwich moves by that plus four times the relative difference between the
//! numerical Jacobians of R at steps `1e-4` and `1e-3`.

use epistat_causal::CaseWeights;
use epistat_causal::balancing::WeightVariance;
use epistat_causal::snm::{GestInput, GestOptions, GestStage, g_estimation};
use epistat_linalg::Mat;
use epistat_testkit::load_json;
use serde::Deserialize;

const EPS: f64 = f64::EPSILON;

#[derive(Deserialize)]
struct Versions {
    dtrreg: String,
}

#[derive(Deserialize)]
struct Scenario {
    name: String,
    weighted: bool,
    clustered: bool,
    stages: usize,
    outcome: Vec<f64>,
    blip: Vec<Vec<f64>>,
    treatment_free: Vec<Vec<f64>>,
    propensity: Vec<Vec<f64>>,
    fixed: Vec<Vec<f64>>,
    estimated: Vec<Vec<f64>>,
    estimated_alt: Vec<Vec<f64>>,
    kappa: f64,
}

#[derive(Deserialize)]
struct Reference {
    versions: Versions,
    x1: Vec<f64>,
    a1: Vec<f64>,
    x2: Vec<f64>,
    a2: Vec<f64>,
    sw: Vec<f64>,
    cl: Vec<u32>,
    scenarios: Vec<Scenario>,
}

fn close(got: &[f64], want: &[f64], tolerance: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= tolerance * w.abs().max(1.0),
            "{what}: {g} against {w}, tolerance {tolerance}"
        );
    }
}

fn largest(m: &[Vec<f64>]) -> f64 {
    m.iter().flatten().fold(0.0_f64, |a, b| a.max(b.abs()))
}

fn covariance(fit: &epistat_causal::snm::Gest, want: &[Vec<f64>], tolerance: f64, what: &str) {
    let scale = largest(want);
    for (a, row) in want.iter().enumerate() {
        for (b, &w) in row.iter().enumerate() {
            let got = fit.covariance.get(a, b).expect("covariance");
            assert!(
                (got - w).abs() <= tolerance * scale,
                "{what} ({a}, {b}): {got} against {w}, tolerance {tolerance}"
            );
        }
    }
}

#[test]
fn g_estimation_matches_dtrreg_and_the_stacked_sandwich() {
    let r: Reference = load_json(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/snm.json"));
    assert!(r.versions.dtrreg.starts_with("2."));
    let n = r.x1.len();
    let one_x1 = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { r.x1[i] });
    let one_x2 = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { r.x2[i] });
    let one_x1_x2 = Mat::from_fn(n, 3, |i, j| [1.0, r.x1[i], r.x2[i]][j]);
    let all = [
        GestStage {
            treatment: &r.a1,
            propensity: one_x1.as_ref(),
            blip: one_x1.as_ref(),
            treatment_free: one_x1.as_ref(),
        },
        GestStage {
            treatment: &r.a2,
            propensity: one_x2.as_ref(),
            blip: one_x2.as_ref(),
            treatment_free: one_x1_x2.as_ref(),
        },
    ];
    for s in &r.scenarios {
        let name = &s.name;
        let input = GestInput {
            outcome: &s.outcome,
            stages: &all[..s.stages],
            weight: s
                .weighted
                .then(|| CaseWeights::new(&r.sw).expect("weights")),
            cluster: s.clustered.then_some(r.cl.as_slice()),
            association: None,
        };
        let p = [6.0, 13.0][s.stages - 1];
        let bound = 16.0 * p * s.kappa * EPS;
        let estimated = g_estimation(&input, &GestOptions::default()).expect("g_estimation");
        for (k, stage) in estimated.stages.iter().enumerate() {
            close(&stage.blip, &s.blip[k], bound, &format!("{name} psi {k}"));
            close(
                &stage.treatment_free,
                &s.treatment_free[k],
                bound,
                &format!("{name} beta {k}"),
            );
            close(
                &stage.propensity,
                &s.propensity[k],
                bound,
                &format!("{name} alpha {k}"),
            );
        }
        let fd = s
            .estimated
            .iter()
            .flatten()
            .zip(s.estimated_alt.iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max)
            / largest(&s.estimated);
        covariance(
            &estimated,
            &s.estimated,
            4.0 * bound + 4.0 * fd,
            &format!("{name} estimated"),
        );
        let fixed = g_estimation(
            &input,
            &GestOptions {
                variance: WeightVariance::Fixed,
                ..GestOptions::default()
            },
        )
        .expect("g_estimation");
        assert_eq!(fixed.blip(), estimated.blip(), "{name}");
        covariance(&fixed, &s.fixed, 4.0 * bound, &format!("{name} fixed"));
    }
}
