//! The Tweedie fitter against R `glm(family = statmod::tweedie(var.power = p,
//! link.power = 0))` at powers 1.2, 1.5 and 1.8, on a design with exact zeros, with and
//! without prior weights. The fixture comes from `tests/r/tweedie_reference.R`.
//!
//! The standard errors checked are the sandwich covariance with bread
//! `X'diag(w mu^(2-p))X` and meat from the quasi-score `w (y - mu) mu^(1-p) x`, so the
//! reference standard errors are that same sandwich computed in R from the glm fit's
//! fitted means.

use epistat_core::CaseWeights;
use epistat_linalg::Mat;
use epistat_semicontinuous::CostData;
use epistat_semicontinuous::Variance;
use epistat_semicontinuous::tweedie::{self, TweedieOptions};
use serde::Deserialize;

#[derive(Deserialize)]
struct Case {
    power: f64,
    weighted: bool,
    beta: Vec<f64>,
    se_robust: Vec<f64>,
    converged: bool,
}

#[derive(Deserialize)]
struct Fixture {
    x1: Vec<f64>,
    x2: Vec<f64>,
    y: Vec<f64>,
    weights: Vec<f64>,
    cases: Vec<Case>,
}

fn rel(got: f64, expected: f64) -> f64 {
    (got - expected).abs() / expected.abs().max(1e-12)
}

#[test]
fn tweedie_matches_statmod_glm() {
    let text = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/reference/tweedie_statmod.json"
    ))
    .expect("fixture");
    let fixture: Fixture = serde_json::from_str(&text).expect("fixture parses");
    let n = fixture.y.len();
    assert!(fixture.y.iter().filter(|&&v| v == 0.0).count() >= 8);
    assert_eq!(fixture.cases.len(), 6);

    let x = Mat::from_fn(n, 3, |i, j| match j {
        0 => 1.0,
        1 => fixture.x1[i],
        _ => fixture.x2[i],
    });

    let mut worst_beta = 0.0_f64;
    let mut worst_se = 0.0_f64;
    for case in &fixture.cases {
        assert!(case.converged);
        let mut input = CostData::builder(x.as_ref(), &fixture.y);
        if case.weighted {
            input = input.weights(CaseWeights::new(&fixture.weights).expect("weights"));
        }
        let input = input.build().expect("data");
        // The deviance of these 60 rows is a sum whose rounding is at most
        // about 60 u, 7e-15 relative, and the coefficient change of a step
        // stops falling near the same level, so a tolerance below that, such
        // as 1e-16, is met only where the iteration happens to repeat its
        // last bits, which depends on the platform's exp and pow. 1e-12 is
        // reached on every platform and leaves the fit within 1e-12 of its
        // maximum by the coefficient rule.
        let options = TweedieOptions {
            max_iterations: 200,
            tolerance: 1e-12,
            variance: Variance::Sandwich,
            ..TweedieOptions::default()
        };
        let model = tweedie::fit(&input, case.power, &options, None).expect("tweedie fit");
        for j in 0..3 {
            let beta_dev = rel(model.coefficients[j], case.beta[j]);
            let se_dev = rel(
                model.se[j].expect("robust standard error"),
                case.se_robust[j],
            );
            worst_beta = worst_beta.max(beta_dev);
            worst_se = worst_se.max(se_dev);
        }
    }
    eprintln!("worst relative deviation: beta {worst_beta:.3e}, se {worst_se:.3e}");
    // The reference stops by R's deviance rule alone at epsilon 1e-14, which leaves
    // it short of the maximum by about rho sqrt(1e-14 n) standard errors; the
    // largest gap measured is 1.7e-8 in a coefficient and 3.2e-9 in a standard
    // error, the same at tolerances from 1e-12 to 1e-16 here, so it is R's.
    assert!(worst_beta < 1e-7, "beta {worst_beta}");
    assert!(worst_se < 1e-7, "se {worst_se}");
}
