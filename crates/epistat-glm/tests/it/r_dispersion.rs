//! The overdispersion test checked against `AER::dispersiontest` 1.2.17 with
//! each `trafo` and each alternative (`tests/data/dispersion.R`).
//!
//! Both fits run to a relative change of the deviance of `1e-12` from R's
//! starting values and take the same iterations, so the fitted means agree
//! to the rounding of the two solvers, about `1e-14` relative here. The
//! statistic is a ratio of sums of a few hundred terms of those means,
//! which keeps that relative error within a factor of the number of terms,
//! so the estimate, the statistic and the p-value are checked to `1e-10`
//! relative.

use epistat_core::CaseWeights;
use epistat_glm::engine::GlmData;
use epistat_glm::engine::dispersion_test;
use epistat_glm::overdispersion::{Alternative, Trafo};
use epistat_glm::{Family, Glm, Link};
use epistat_linalg::Mat;
use epistat_testkit::load_json;
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    x: Vec<Vec<f64>>,
    y: Vec<f64>,
    weights: Option<Vec<f64>>,
    offset: Option<Vec<f64>>,
    tests: Vec<One>,
}

#[derive(Deserialize)]
struct One {
    trafo: u8,
    alternative: String,
    statistic: f64,
    p: f64,
    estimate: f64,
}

#[track_caller]
fn close(got: f64, want: f64, label: &str) -> f64 {
    let deviation = (got - want).abs() / want.abs().max(1e-300);
    assert!(deviation < 1e-10, "{label}: {got} against {want}");
    deviation
}

#[test]
fn dispersion_test_matches_aer() {
    let reference: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/dispersion.json"
    ));
    let mut largest = 0.0_f64;
    for case in &reference.cases {
        let x = Mat::from_fn(case.x.len(), case.x[0].len(), |i, j| case.x[i][j]);
        let mut builder = GlmData::builder(x.as_ref(), &case.y);
        if let Some(w) = &case.weights {
            builder = builder.weights(CaseWeights::new(w).unwrap());
        }
        if let Some(o) = &case.offset {
            builder = builder.offset(o);
        }
        let data = builder.build().unwrap();
        let fit = Glm::new(Family::Poisson, Link::Log)
            .tolerance(1e-12)
            .max_iterations(100)
            .fit_data(&data)
            .unwrap();
        for t in &case.tests {
            let trafo = match t.trafo {
                0 => Trafo::None,
                1 => Trafo::Linear,
                _ => Trafo::Quadratic,
            };
            let alternative = match t.alternative.as_str() {
                "greater" => Alternative::Greater,
                "less" => Alternative::Less,
                _ => Alternative::TwoSided,
            };
            let label = format!("{} trafo {} {}", case.name, t.trafo, t.alternative);
            let got = dispersion_test(
                &epistat_glm::Overdispersion::new()
                    .trafo(trafo)
                    .alternative(alternative),
                &fit,
                &data,
            )
            .unwrap();
            largest = largest.max(close(got.estimate(), t.estimate, &label));
            largest = largest.max(close(got.test().statistic().unwrap(), t.statistic, &label));
            largest = largest.max(close(got.test().p_value().unwrap(), t.p, &label));
        }
    }
    println!("largest relative deviation from AER: {largest:e}");
}
