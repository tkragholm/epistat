//! Tests of nested fits and single-term deletions checked against R 4.6's
//! `anova(m0, m1, test = ...)` and `drop1(fit, test = ...)`
//! (`tests/data/nested.R`), with a three-level factor dropped as one term.
//!
//! The fits run to a relative change of the deviance of `1e-12`, in R from
//! its starting values and in each refit here from the full fit's
//! coefficients, so the refits take other paths to the same maximum. A
//! deviance that has converged to `1e-12` of itself has its coefficients
//! within about `sqrt(1e-12)` standard errors of the maximum, and the
//! deviance, which is quadratic there, within `1e-12` of itself. The
//! statistics are differences of deviances of order 10 to 1000 over a
//! dispersion of order 1, so each is checked to `1e-9` relative, a thousand
//! times that error, and the p-values to `1e-9` relative or `1e-15`
//! absolute.

use epistat_core::CaseWeights;
use epistat_glm::engine::GlmData;
use epistat_glm::engine::compare;
use epistat_glm::nested::NestedTest;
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
    x0: Vec<Vec<f64>>,
    y: Vec<f64>,
    weights: Option<Vec<f64>>,
    offset: Option<Vec<f64>>,
    deviance: Vec<f64>,
    anova: Vec<Anova>,
    drop1: Vec<Drops>,
}

#[derive(Deserialize)]
struct Anova {
    test: String,
    df: f64,
    deviance: f64,
    statistic: f64,
    p: f64,
}

#[derive(Deserialize)]
struct Drops {
    test: String,
    terms: Vec<String>,
    df: Vec<f64>,
    deviance: Vec<f64>,
    aic: Option<Vec<f64>>,
    statistic: Vec<f64>,
    p: Vec<f64>,
}

fn matrix(rows: &[Vec<f64>]) -> Mat<f64> {
    Mat::from_fn(rows.len(), rows[0].len(), |i, j| rows[i][j])
}

fn model(name: &str) -> Glm {
    let (family, link) = match name {
        "poisson_log" => (Family::Poisson, Link::Log),
        "binomial_logit" => (Family::Binomial, Link::Logit),
        "negbin_log" => (Family::NegativeBinomial { theta: 2.0 }, Link::Log),
        "quasipoisson_log" => (Family::QuasiPoisson, Link::Log),
        "gaussian_identity" => (Family::Gaussian, Link::Identity),
        "gamma_log" => (Family::Gamma, Link::Log),
        other => panic!("no model for {other}"),
    };
    Glm::new(family, link).tolerance(1e-12).max_iterations(100)
}

#[track_caller]
fn close(got: f64, want: f64, label: &str) -> f64 {
    let deviation = (got - want).abs() / want.abs().max(1e-6);
    assert!(
        deviation < 1e-9 || (got - want).abs() < 1e-15,
        "{label}: {got} against {want}"
    );
    deviation
}

fn test_of(name: &str) -> NestedTest {
    match name {
        "F" => NestedTest::F,
        _ => NestedTest::ChiSquare,
    }
}

fn view<'a>(case: &'a Case, x: &'a Mat<f64>, terms: Option<&'a [&'a str]>) -> GlmData<'a> {
    let mut builder = GlmData::builder(x.as_ref(), &case.y);
    if let Some(w) = &case.weights {
        builder = builder.weights(CaseWeights::new(w).unwrap());
    }
    if let Some(o) = &case.offset {
        builder = builder.offset(o);
    }
    if let Some(terms) = terms {
        builder = builder.terms(terms);
    }
    builder.build().unwrap()
}

const TERMS: [&str; 5] = ["(Intercept)", "x1", "x2", "f", "f"];

#[test]
fn nested_tests_match_anova_and_drop1() {
    let reference: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/nested.json"
    ));
    let mut largest = 0.0_f64;
    for case in &reference.cases {
        let name = case.name.as_str();
        let (x, x0) = (matrix(&case.x), matrix(&case.x0));
        let (d0, d1) = (view(case, &x0, None), view(case, &x, Some(&TERMS)));
        let (m0, m1) = (
            model(name).fit_data(&d0).unwrap(),
            model(name).fit_data(&d1).unwrap(),
        );
        largest = largest.max(close(m0.deviance(), case.deviance[0], name));
        largest = largest.max(close(m1.deviance(), case.deviance[1], name));
        for a in &case.anova {
            let label = format!("{name} anova {}", a.test);
            let got = compare(
                &epistat_glm::Anova::new().test(test_of(&a.test)),
                &m0,
                &d0,
                &m1,
                &d1,
            )
            .unwrap();
            assert_eq!(got.df(), a.df, "{label}");
            largest = largest.max(close(got.deviance_change(), a.deviance, &label));
            largest = largest.max(close(got.test().statistic().unwrap(), a.statistic, &label));
            largest = largest.max(close(got.test().p_value().unwrap(), a.p, &label));
        }
        for d in &case.drop1 {
            let label = format!("{name} drop1 {}", d.test);
            let got = m1.drop1_data(&d1, test_of(&d.test)).unwrap();
            let terms: Vec<&str> = got.terms.iter().map(|t| t.term.as_str()).collect();
            assert_eq!(terms, d.terms, "{label}");
            largest = largest.max(close(got.deviance, d.deviance[0], &label));
            if let (Some(aic), Some(want)) = (got.aic, &d.aic) {
                largest = largest.max(close(aic, want[0], &label));
            }
            for (k, row) in got.terms.iter().enumerate() {
                let label = format!("{label} {}", row.term);
                assert_eq!(row.df, d.df[k], "{label}");
                largest = largest.max(close(row.deviance, d.deviance[k + 1], &label));
                match (row.aic, &d.aic) {
                    (Some(aic), Some(want)) => {
                        largest = largest.max(close(aic, want[k + 1], &label));
                    }
                    (None, _) => {}
                    (Some(_), None) => panic!("{label}: an AIC where R has none"),
                }
                largest = largest.max(close(row.test.statistic().unwrap(), d.statistic[k], &label));
                largest = largest.max(close(row.test.p_value().unwrap(), d.p[k], &label));
            }
        }
    }
    println!("largest relative deviation from R: {largest:e}");
}
