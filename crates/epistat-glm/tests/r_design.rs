//! A design of a numeric column, a factor of strings, an integer set id with
//! a chosen reference level and an interaction, checked against R 4.6's
//! `model.matrix` (`tests/data/design.R`): the columns to the bit, as they
//! are 0, 1, copies of the data or products of a value and 1, the column
//! names and the term labels exactly; and `drop1` of a Poisson fit on it,
//! which sees each factor and the interaction as one term.
//!
//! The fit runs to a relative change of the deviance of `1e-12`, in R and
//! here, so the deviances, criteria and statistics are checked to `1e-9`
//! relative and the p-values to `1e-9` relative, as in `r_stepwise.rs`.

use epistat_glm::design::{Baseline, Design};
use epistat_glm::nested::NestedTest;
use epistat_glm::{Family, Glm, GlmData, Link};
use std::sync::atomic::{AtomicU64, Ordering};

use epistat_testkit::load_json;
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    age: Vec<f64>,
    grade: Vec<String>,
    set: Vec<u32>,
    y: Vec<f64>,
    x: Vec<Vec<f64>>,
    names: Vec<String>,
    terms: Vec<String>,
    drop1: Drop1,
    all_levels: AllLevels,
}

#[derive(Deserialize)]
struct Drop1 {
    terms: Vec<String>,
    df: Vec<f64>,
    deviance: Vec<f64>,
    aic: Vec<f64>,
    statistic: Vec<f64>,
    p: Vec<f64>,
}

#[derive(Deserialize)]
struct AllLevels {
    x: Vec<Vec<f64>>,
    names: Vec<String>,
}

fn reference() -> Reference {
    load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/design.json"
    ))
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
    let deviation = (got - want).abs() / want.abs().max(1e-300);
    assert!(deviation <= 1e-9, "{label}: {got} against {want}");
    note(deviation);
}

#[test]
fn a_design_matches_model_matrix_and_drop1() {
    let r = reference();
    let n = r.y.len();
    let design = Design::builder(n)
        .intercept()
        .numeric("age", &r.age)
        .factor("grade", &r.grade, Baseline::First)
        .factor("set", &r.set, Baseline::Level(5))
        .interaction(&["age", "grade"])
        .build()
        .unwrap();
    assert_eq!(design.names(), r.names);
    assert_eq!(design.terms(), r.terms);
    let x = design.x();
    for i in 0..n {
        for j in 0..x.ncols() {
            assert_eq!(
                x[(i, j)].to_bits(),
                r.x[i][j].to_bits(),
                "row {i} column {j}"
            );
        }
    }
    let (names, terms) = (design.names(), design.terms());
    let data = GlmData::builder(x, &r.y)
        .names(&names)
        .terms(&terms)
        .build()
        .unwrap();
    let glm = Glm {
        tolerance: 1e-12,
        max_iterations: 100,
        ..Glm::new(Family::Poisson, Link::Log)
    };
    let fit = glm.fit(&data).unwrap();
    let table = fit.drop1(&data, NestedTest::ChiSquare).unwrap();
    let got: Vec<&str> = table.terms.iter().map(|t| t.term.as_str()).collect();
    assert_eq!(got, r.drop1.terms);
    close(table.deviance, r.drop1.deviance[0], "deviance");
    close(table.aic.unwrap(), r.drop1.aic[0], "aic");
    for (k, row) in table.terms.iter().enumerate() {
        let label = row.term.as_str();
        assert_eq!(row.df, r.drop1.df[k], "{label}: df");
        close(row.deviance, r.drop1.deviance[k + 1], label);
        close(row.aic.unwrap(), r.drop1.aic[k + 1], label);
        close(row.test.statistic.unwrap(), r.drop1.statistic[k], label);
        close(row.test.p_value.unwrap(), r.drop1.p[k], label);
    }
    println!("largest relative deviation from drop1: {:e}", largest());
}

#[test]
fn every_level_has_a_column_without_a_reference_level() {
    let r = reference();
    let design = Design::builder(r.y.len())
        .factor("grade", &r.grade, Baseline::None)
        .build()
        .unwrap();
    assert_eq!(design.names(), r.all_levels.names);
    let x = design.x();
    for (i, row) in r.all_levels.x.iter().enumerate() {
        for (j, want) in row.iter().enumerate() {
            assert_eq!(x[(i, j)].to_bits(), want.to_bits());
        }
    }
}
