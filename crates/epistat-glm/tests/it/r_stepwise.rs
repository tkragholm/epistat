//! Single-term additions, stepwise selection and backward elimination by
//! p-value checked against R 4.6's `add1(fit, scope, test = ...)`, `step()`
//! and a loop of `drop1` calls (`tests/data/stepwise.R`): a logistic, a
//! weighted Gaussian and a Poisson model with offset, six terms of which one
//! is a three-level factor and one the interaction of two others, backward,
//! forward and both ways, by AIC and BIC, with a term forced in.
//!
//! Every fit runs to a relative change of the deviance of `1e-12`, in R from
//! its starting values and here from the coefficients of the fit before, so
//! the two take other paths to the same maximum. A deviance converged to
//! `1e-12` of itself is within about that of the maximum, as `r_nested.rs`
//! sets out, so the deviances, the criteria and the statistics, differences
//! of deviances of order 1 to 1000, are checked to `1e-9` relative, a
//! thousand times that error, and the p-values to `1e-9` relative or
//! `1e-15` absolute. The coefficients are within about `sqrt(1e-12 D)`,
//! `2e-5`, standard errors of the maximum by the same argument; with
//! standard errors below 0.2 they are checked to `1e-5` absolute. The terms
//! selected and the order of the steps are exact.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

use epistat_core::CaseWeights;
use epistat_glm::nested::NestedTest;
use epistat_glm::stepwise::{Change, Criterion, Direction, Elimination, Step, eliminate, step};
use epistat_glm::{Family, Glm, GlmData, Link};
use epistat_linalg::Mat;
use epistat_linalg::design::select_columns;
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
    names: Vec<String>,
    terms: Vec<String>,
    y: Vec<f64>,
    weights: Option<Vec<f64>>,
    offset: Option<Vec<f64>>,
    add1: Vec<Table>,
    step: Vec<Path>,
    eliminate: Vec<Eliminated>,
}

#[derive(Deserialize)]
struct Table {
    test: String,
    terms: Vec<String>,
    df: Vec<f64>,
    deviance: Vec<f64>,
    aic: Vec<f64>,
    statistic: Vec<f64>,
    p: Vec<f64>,
}

#[derive(Deserialize)]
struct Path {
    direction: String,
    k: f64,
    lower: Vec<String>,
    start: String,
    step: Vec<String>,
    df: Vec<Option<f64>>,
    deviance: Vec<Option<f64>>,
    resid_df: Vec<f64>,
    resid_dev: Vec<f64>,
    aic: Vec<f64>,
    terms: Vec<String>,
    coef: BTreeMap<String, f64>,
}

#[derive(Deserialize)]
struct Eliminated {
    test: String,
    alpha: f64,
    dropped: Vec<String>,
    terms: Vec<String>,
    deviance: f64,
}

fn reference() -> Reference {
    load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/stepwise.json"
    ))
}

fn model(name: &str) -> Glm {
    let (family, link) = match name {
        "binomial_logit" => (Family::Binomial, Link::Logit),
        "gaussian_identity" => (Family::Gaussian, Link::Identity),
        "poisson_log" => (Family::Poisson, Link::Log),
        other => panic!("no model for {other}"),
    };
    Glm {
        tolerance: 1e-12,
        max_iterations: 100,
        ..Glm::new(family, link)
    }
}

fn test_of(name: &str) -> NestedTest {
    match name {
        "Chisq" => NestedTest::ChiSquare,
        "F" => NestedTest::F,
        other => panic!("no test {other}"),
    }
}

/// The largest relative deviation from R met so far, as the bits of a
/// non-negative double, whose order is that of the doubles.
static LARGEST: AtomicU64 = AtomicU64::new(0);

fn note(deviation: f64) {
    LARGEST.fetch_max(deviation.to_bits(), Ordering::Relaxed);
}

fn largest() -> f64 {
    f64::from_bits(LARGEST.load(Ordering::Relaxed))
}

#[track_caller]
fn close(got: f64, want: f64, label: &str) {
    let deviation = (got - want).abs() / want.abs().max(1.0);
    assert!(deviation < 1e-9, "{label}: {got} against {want}");
    note(deviation);
}

#[track_caller]
fn close_p(got: Option<f64>, want: f64, label: &str) {
    let got = got.unwrap_or_else(|| panic!("{label}: no p-value"));
    assert!(
        (got - want).abs() <= 1e-9 * want.abs() || (got - want).abs() < 1e-15,
        "{label}: p {got} against {want}"
    );
}

/// The case's data and its view, with term labels and names.
struct Data {
    x: Mat<f64>,
    names: Vec<String>,
    terms: Vec<String>,
}

impl Data {
    fn new(case: &Case) -> Self {
        Self {
            x: Mat::from_fn(case.x.len(), case.x[0].len(), |i, j| case.x[i][j]),
            names: case.names.clone(),
            terms: case.terms.clone(),
        }
    }
}

fn view<'a>(
    case: &'a Case,
    x: &'a Mat<f64>,
    names: &'a [&'a str],
    terms: &'a [&'a str],
) -> GlmData<'a> {
    let mut builder = GlmData::builder(x.as_ref(), &case.y)
        .names(names)
        .terms(terms);
    if let Some(w) = &case.weights {
        builder = builder.case_weights(CaseWeights::new(w).unwrap());
    }
    if let Some(o) = &case.offset {
        builder = builder.offset(o);
    }
    builder.build().unwrap()
}

#[test]
fn add1_matches_r() {
    for case in &reference().cases {
        let data = Data::new(case);
        let names: Vec<&str> = data.names.iter().map(String::as_str).collect();
        let terms: Vec<&str> = data.terms.iter().map(String::as_str).collect();
        let upper = view(case, &data.x, &names, &terms);
        // The small model of the script: the intercept, x1 and x4.
        let keep: Vec<bool> = terms
            .iter()
            .map(|t| matches!(*t, "(Intercept)" | "x1" | "x4"))
            .collect();
        let small = select_columns(data.x.as_ref(), &keep);
        let small_names: Vec<&str> = (0..keep.len())
            .filter(|&j| keep[j])
            .map(|j| names[j])
            .collect();
        let small_terms: Vec<&str> = (0..keep.len())
            .filter(|&j| keep[j])
            .map(|j| terms[j])
            .collect();
        let small_data = view(case, &small, &small_names, &small_terms);
        let fit = model(&case.name).fit(&small_data).unwrap();
        for want in &case.add1 {
            let label = format!("{} add1 {}", case.name, want.test);
            let table = fit.add1(&small_data, &upper, test_of(&want.test)).unwrap();
            let got_terms: Vec<&str> = table.terms.iter().map(|r| r.term.as_str()).collect();
            assert_eq!(got_terms, want.terms, "{label}: terms");
            close(table.deviance, want.deviance[0], &label);
            close(table.aic.unwrap(), want.aic[0], &label);
            for (k, row) in table.terms.iter().enumerate() {
                let label = format!("{label} {}", row.term);
                assert_eq!(row.df, want.df[k], "{label}: df");
                close(row.deviance, want.deviance[k + 1], &label);
                close(row.aic.unwrap(), want.aic[k + 1], &label);
                close(row.test.statistic.unwrap(), want.statistic[k], &label);
                close_p(row.test.p_value, want.p[k], &label);
            }
        }
    }
    println!("largest relative deviation from R so far: {:e}", largest());
}

#[test]
fn step_matches_r() {
    let mut coefficients = 0.0_f64;
    for case in &reference().cases {
        let data = Data::new(case);
        let names: Vec<&str> = data.names.iter().map(String::as_str).collect();
        let terms: Vec<&str> = data.terms.iter().map(String::as_str).collect();
        let upper = view(case, &data.x, &names, &terms);
        for want in &case.step {
            let label = format!(
                "{} step {} k={} from {}",
                case.name, want.direction, want.k, want.start
            );
            let lower: Vec<&str> = want.lower.iter().map(String::as_str).collect();
            let start: &[&str] = &["x1", "x4"];
            let options = Step {
                direction: match want.direction.as_str() {
                    "backward" => Direction::Backward,
                    "forward" => Direction::Forward,
                    _ => Direction::Both,
                },
                criterion: if (want.k - 2.0).abs() < 1e-12 {
                    Criterion::Aic
                } else {
                    Criterion::Bic
                },
                lower: &lower,
                start: (want.start == "small").then_some(start),
                ..Step::default()
            };
            let selected = step(&model(&case.name), &upper, &options).unwrap();
            let changes: Vec<String> = selected
                .path
                .iter()
                .map(|r| match &r.change {
                    None => String::new(),
                    Some(Change::Drop(t)) => format!("- {t}"),
                    Some(Change::Add(t)) => format!("+ {t}"),
                    Some(other) => panic!("{other:?}"),
                })
                .collect();
            assert_eq!(changes, want.step, "{label}: path");
            for (k, row) in selected.path.iter().enumerate() {
                let label = format!("{label} step {k}");
                assert_eq!(row.df, want.df[k], "{label}: df");
                assert_eq!(row.residual_df, want.resid_df[k], "{label}: residual df");
                close(row.residual_deviance, want.resid_dev[k], &label);
                close(row.criterion.unwrap(), want.aic[k], &label);
                if let (Some(got), Some(want)) = (row.deviance, want.deviance[k]) {
                    close(got, want, &label);
                }
            }
            let mut got: Vec<&str> = selected
                .terms
                .iter()
                .map(String::as_str)
                .filter(|t| *t != "(Intercept)")
                .collect();
            let mut expected: Vec<&str> = want.terms.iter().map(String::as_str).collect();
            got.sort_unstable();
            expected.sort_unstable();
            assert_eq!(got, expected, "{label}: terms");
            for (name, &value) in &want.coef {
                let b = selected.fit.coefficient(name).unwrap();
                assert!(
                    (b - value).abs() < 1e-5,
                    "{label} {name}: {b} against {value}"
                );
                coefficients = coefficients.max((b - value).abs());
            }
        }
    }
    println!("largest absolute deviation of a coefficient from step(): {coefficients:e}");
    println!("largest relative deviation from R so far: {:e}", largest());
}

#[test]
fn elimination_matches_the_drop1_loop() {
    for case in &reference().cases {
        let data = Data::new(case);
        let names: Vec<&str> = data.names.iter().map(String::as_str).collect();
        let terms: Vec<&str> = data.terms.iter().map(String::as_str).collect();
        let upper = view(case, &data.x, &names, &terms);
        for want in &case.eliminate {
            let label = format!("{} eliminate {}", case.name, want.test);
            let options = Elimination {
                test: test_of(&want.test),
                ..Elimination::new(want.alpha)
            };
            let selected = eliminate(&model(&case.name), &upper, &options).unwrap();
            let dropped: Vec<&str> = selected
                .path
                .iter()
                .filter_map(|r| match &r.change {
                    Some(Change::Drop(t)) => Some(t.as_str()),
                    _ => None,
                })
                .collect();
            assert_eq!(dropped, want.dropped, "{label}: dropped");
            let mut got: Vec<&str> = selected
                .terms
                .iter()
                .map(String::as_str)
                .filter(|t| *t != "(Intercept)")
                .collect();
            let mut expected: Vec<&str> = want.terms.iter().map(String::as_str).collect();
            got.sort_unstable();
            expected.sort_unstable();
            assert_eq!(got, expected, "{label}: terms");
            close(selected.fit.deviance, want.deviance, &label);
        }
    }
    println!("largest relative deviation from R so far: {:e}", largest());
}
