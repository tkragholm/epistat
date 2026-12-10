//! Joint Wald tests, linear combinations and the robust table checked against
//! `car::linearHypothesis` 3.1.5, `multcomp::glht` 1.4.32 without adjustment
//! and `lmtest::coeftest` 0.9.40, with the model-based covariance and the
//! sandwiches of `sandwich` 3.1.3 (`tests/data/hypotheses.R`).
//!
//! The fits agree with R's to about `1e-13` relative (see `r_robust`), and
//! every quantity here is a smooth function of the coefficients and of a
//! covariance that agrees to the same order, through solves of systems of at
//! most five equations with condition numbers below `10^3`. Each is checked
//! to `1e-9` relative, or `1e-15` absolute for a p-value near 0.

use epistat_core::{CaseWeights, Level, NullDistribution};
use epistat_glm::GlmFit;
use epistat_glm::engine::GlmData;
use epistat_glm::hypotheses::{RobustReference, WaldReference, WaldVcov};
use epistat_glm::{Clusters, Family, Glm, Link, SandwichType};
use epistat_linalg::Mat;
use epistat_testkit::load_json;
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Deserialize)]
struct Reference_ {
    x: Vec<Vec<f64>>,
    y_pois: Vec<f64>,
    offset: Vec<f64>,
    id: Vec<u32>,
    xg: Vec<Vec<f64>>,
    y_gauss: Vec<f64>,
    cases: Vec<Case>,
    coeftest: Coeftests,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    combos: Vec<BTreeMap<String, f64>>,
    tested: Vec<String>,
    per: Vec<Per>,
}

#[derive(Deserialize)]
struct Per {
    covariance: String,
    wald_chisq: f64,
    wald_chisq_p: f64,
    wald_f: f64,
    wald_f_p: f64,
    wald_f_df2: f64,
    joint_chisq: f64,
    joint_p: f64,
    estimate: Vec<f64>,
    se: Vec<f64>,
    p: Vec<f64>,
    lower: Vec<f64>,
    upper: Vec<f64>,
}

#[derive(Deserialize)]
struct Coeftests {
    lm: Coeftest,
    glm: Coeftest,
}

#[derive(Deserialize)]
struct Coeftest {
    statistic: Vec<f64>,
    p: Vec<f64>,
    lower: Option<Vec<f64>>,
    df: Option<f64>,
}

fn matrix(rows: &[Vec<f64>]) -> Mat<f64> {
    Mat::from_fn(rows.len(), rows[0].len(), |i, j| rows[i][j])
}

#[track_caller]
fn close(got: f64, want: f64, label: &str) -> f64 {
    let deviation = (got - want).abs() / want.abs().max(1e-300);
    if (got - want).abs() < 1e-15 {
        return 0.0;
    }
    assert!(deviation < 1e-9, "{label}: {got} against {want}");
    deviation
}

const POISSON_NAMES: [&str; 5] = ["(Intercept)", "x1", "x2", "fb", "fc"];
const GAUSSIAN_NAMES: [&str; 4] = ["(Intercept)", "x1", "x2", "x1:x2"];

fn variance<'a>(key: &str, clusters: &'a Clusters) -> WaldVcov<'a> {
    match key {
        "model" => WaldVcov::ModelBased,
        "hc0" => WaldVcov::Robust(SandwichType::Unadjusted),
        "hc1" => WaldVcov::Robust(SandwichType::Hc1),
        "hc3" => WaldVcov::Robust(SandwichType::Hc3),
        "cl_count" => WaldVcov::Cluster(clusters, SandwichType::ClusterCount),
        "cl_hc1" => WaldVcov::Cluster(clusters, SandwichType::Hc1),
        other => panic!("no covariance {other}"),
    }
}

fn check_case(case: &Case, fit: &GlmFit, data: &GlmData<'_>, clusters: &Clusters) -> f64 {
    let mut largest = 0.0_f64;
    let tested: Vec<&str> = case.tested.iter().map(String::as_str).collect();
    let combos: Vec<Vec<(&str, f64)>> = case
        .combos
        .iter()
        .map(|c| c.iter().map(|(k, &v)| (k.as_str(), v)).collect())
        .collect();
    let combos: Vec<&[(&str, f64)]> = combos.iter().map(Vec::as_slice).collect();
    for per in &case.per {
        let label = format!("{} {}", case.name, per.covariance);
        let v = variance(&per.covariance, clusters);
        let chi = fit
            .wald_test_data(data, &tested, v, WaldReference::ChiSquare)
            .unwrap();
        largest = largest.max(close(chi.statistic().unwrap(), per.wald_chisq, &label));
        largest = largest.max(close(chi.p_value().unwrap(), per.wald_chisq_p, &label));
        let f = fit
            .wald_test_data(data, &tested, v, WaldReference::F)
            .unwrap();
        assert_eq!(
            f.distribution(),
            NullDistribution::F {
                df2: per.wald_f_df2
            },
            "{label}"
        );
        largest = largest.max(close(f.statistic().unwrap(), per.wald_f, &label));
        largest = largest.max(close(f.p_value().unwrap(), per.wald_f_p, &label));
        let joint = fit
            .linear_hypothesis_data(data, &combos, v, WaldReference::ChiSquare)
            .unwrap();
        largest = largest.max(close(joint.statistic().unwrap(), per.joint_chisq, &label));
        largest = largest.max(close(joint.p_value().unwrap(), per.joint_p, &label));
        let estimates = fit
            .linear_combinations_data(data, &combos, v, Level::P95)
            .unwrap();
        for (k, e) in estimates.iter().enumerate() {
            let label = format!("{label} combination {k}");
            let interval = e.interval.unwrap();
            largest = largest.max(close(e.estimate, per.estimate[k], &label));
            largest = largest.max(close(e.se.unwrap(), per.se[k], &label));
            largest = largest.max(close(e.p_value.unwrap(), per.p[k], &label));
            largest = largest.max(close(interval.lower.unwrap(), per.lower[k], &label));
            largest = largest.max(close(interval.upper.unwrap(), per.upper[k], &label));
        }
    }
    largest
}

#[test]
fn hypotheses_match_car_multcomp_and_lmtest() {
    let r: Reference_ = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/hypotheses.json"
    ));
    let clusters = Clusters::from_labels_first_seen(&r.id).unwrap();
    let tight = |family, link| Glm::new(family, link).tolerance(1e-12).max_iterations(100);
    let x = matrix(&r.x);
    let pois_data = GlmData::builder(x.as_ref(), &r.y_pois)
        .offset(&r.offset)
        .names(&POISSON_NAMES)
        .build()
        .unwrap();
    let pois = tight(Family::Poisson, Link::Log)
        .fit_data(&pois_data)
        .unwrap();
    let xg = matrix(&r.xg);
    let ones = vec![1.0; r.y_gauss.len()];
    let gauss_data = GlmData::builder(xg.as_ref(), &r.y_gauss)
        .weights(CaseWeights::new(&ones).unwrap())
        .names(&GAUSSIAN_NAMES)
        .build()
        .unwrap();
    let gauss = tight(Family::Gaussian, Link::Identity)
        .fit_data(&gauss_data)
        .unwrap();
    let mut largest = 0.0_f64;
    for case in &r.cases {
        largest = largest.max(match case.name.as_str() {
            "poisson" => check_case(case, &pois, &pois_data, &clusters),
            _ => check_case(case, &gauss, &gauss_data, &clusters),
        });
    }

    // coeftest of an lm refers to t on the residual degrees of freedom, of a
    // glm to the normal.
    for (reference, want) in [
        (RobustReference::ResidualT, &r.coeftest.lm),
        (RobustReference::Normal, &r.coeftest.glm),
    ] {
        let table = gauss
            .robust_coefficients_with_data(
                &gauss_data,
                None,
                SandwichType::Hc3,
                Level::P95,
                reference,
            )
            .unwrap();
        assert_eq!(table.df(), want.df, "{reference:?}");
        for (k, term) in table.terms().iter().enumerate() {
            let label = format!("coeftest {reference:?} {}", term.name);
            let e = term.estimate.unwrap();
            largest = largest.max(close(term.statistic.unwrap(), want.statistic[k], &label));
            largest = largest.max(close(e.p_value.unwrap(), want.p[k], &label));
            if let Some(lower) = &want.lower {
                largest = largest.max(close(e.interval.unwrap().lower.unwrap(), lower[k], &label));
            }
        }
    }
    // The default reference is the table of robust_coefficients.
    assert_eq!(
        gauss
            .robust_coefficients_with_data(
                &gauss_data,
                None,
                SandwichType::Hc3,
                Level::P95,
                RobustReference::default()
            )
            .unwrap(),
        gauss
            .robust_coefficients_data(&gauss_data, None, SandwichType::Hc3, Level::P95)
            .unwrap()
    );
    println!("largest relative deviation from R: {largest:e}");
}
