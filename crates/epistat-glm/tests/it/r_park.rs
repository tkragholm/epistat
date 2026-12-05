//! The Park tests checked against R 4.6.2 (`park.R`).

use epistat_glm::park::{
    ParkStart, classic_park_test, modified_park_test, modified_park_test_from,
    modified_park_test_with,
};
use epistat_glm::{Family, Glm, Link};
use epistat_testkit::{Tolerance, assert_close, load_json};
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    weights: Vec<f64>,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    weighted: bool,
    y: Vec<f64>,
    fitted: Vec<f64>,
    coefficients: Vec<f64>,
    se: Vec<f64>,
    iterations: usize,
    tight_coefficients: Vec<f64>,
    tight_se: Vec<f64>,
    classic_coefficients: Vec<f64>,
    classic_se: Vec<f64>,
}

fn reference() -> Reference {
    load_json(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/park.json"))
}

/// R's `glm(r2 ~ log(mu), family = Gamma("log"))`, with R's stopping rule and
/// with a tight one.
#[test]
fn modified_test_matches_r_glm() {
    let reference = reference();
    for c in &reference.cases {
        let weights = c.weighted.then_some(reference.weights.as_slice());
        let label = format!("{} weighted {}", c.name, c.weighted);
        let got = modified_park_test(&c.fitted, &c.y, weights)
            .unwrap()
            .unwrap();
        assert!(got.converged, "{label}");
        assert_eq!(got.iterations, c.iterations, "{label}");
        assert_eq!(got.rows, c.y.len(), "{label}");
        let close = Tolerance::exact().rel(1e-10);
        assert_close(&[got.intercept, got.power], &c.coefficients, close);
        eprintln!(
            "{label}: power {:e}, se {:e}",
            (got.power - c.coefficients[1]).abs() / c.coefficients[1].abs(),
            (got.se - c.se[1]).abs() / c.se[1]
        );
        assert_close(&[got.se], &c.se[1..], close);

        let controls = Glm {
            tolerance: 1e-14,
            max_iterations: 200,
            ..Glm::new(Family::Gamma, Link::Log)
        };
        let tight = modified_park_test_with(controls, &c.fitted, &c.y, weights)
            .unwrap()
            .unwrap();
        assert_close(
            &[tight.intercept, tight.power],
            &c.tight_coefficients,
            close,
        );
        assert_close(&[tight.se], &c.tight_se[1..], close);
    }
}

#[test]
fn classic_test_matches_r_lm() {
    for c in &reference().cases {
        let got = classic_park_test(&c.fitted, &c.y).unwrap().unwrap();
        let close = Tolerance::exact().rel(1e-11);
        assert_close(&[got.intercept, got.power], &c.classic_coefficients, close);
        assert_close(&[got.se], &c.classic_se[1..], close);
    }
}

#[test]
fn undefined_cases_are_none_and_bad_input_is_an_error() {
    let mu = [2.0; 6];
    let y = [1.0, 2.5, 3.0, 1.5, 2.2, 0.7];
    assert_eq!(modified_park_test(&mu, &y, None).unwrap(), None);
    assert_eq!(classic_park_test(&mu, &y).unwrap(), None);
    assert_eq!(
        modified_park_test(&[1.0, 2.0], &[0.0, 5.0], None).unwrap(),
        None
    );
    assert!(modified_park_test(&mu, &y[..3], None).is_err());
    assert!(modified_park_test(&mu, &y, Some(&[1.0, 1.0, -1.0, 1.0, 1.0, 1.0])).is_err());
}

#[derive(Deserialize)]
struct StartReference {
    y: Vec<f64>,
    fitted: Vec<f64>,
    weights: Vec<f64>,
    cases: Vec<StartCase>,
}

#[derive(Deserialize)]
struct StartCase {
    weighted: bool,
    default_start_fails: bool,
    tight_coefficients: Vec<f64>,
    tight_se: Vec<f64>,
}

/// Squared residuals on which R's default start diverges: the fit from the
/// intercept-only start is R's fit from the same start (`park_start.R`), and
/// the default start fails here as in R.
#[test]
fn the_intercept_start_reaches_the_fit_where_the_default_diverges() {
    let reference: StartReference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/park_start.json"
    ));
    let controls = Glm {
        tolerance: 1e-14,
        max_iterations: 200,
        coefficient_tolerance: Some(1e-12),
        ..Glm::new(Family::Gamma, Link::Log)
    };
    for c in &reference.cases {
        let weights = c.weighted.then_some(reference.weights.as_slice());
        assert!(c.default_start_fails);
        assert!(
            modified_park_test_with(controls, &reference.fitted, &reference.y, weights).is_err(),
            "weighted {}",
            c.weighted
        );
        let got = modified_park_test_from(
            ParkStart::Intercept,
            controls,
            &reference.fitted,
            &reference.y,
            weights,
        )
        .unwrap()
        .unwrap();
        assert!(got.converged, "weighted {}", c.weighted);
        // R stops on the deviance, about 1e-7 from the root of the score
        // equations; the fit here also requires the coefficients to settle.
        let close = Tolerance::exact().rel(1e-6);
        assert_close(&[got.intercept, got.power], &c.tight_coefficients, close);
        assert_close(&[got.se], &c.tight_se[1..], close);
    }
}
