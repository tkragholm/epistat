//! The standard errors the `AipwSurvival` specification reports by default,
//! checked against `riskRegression::ate` with `known.nuisance = FALSE`, and
//! with the models fixed, `known.nuisance = TRUE`, when that is asked for.
//! The scenarios are those of `data/aipw_surv.R` with a Kaplan-Meier
//! censoring curve in each arm, where `ate` adds the terms of the estimated
//! propensity and censoring models as this crate does.
//!
//! The tolerances are those of `r_aipw_surv.rs`: `2e-12` for the risks and
//! `1e-11` relative for the standard errors.

use epistat_core::{Estimator, Table};
use epistat_survival::aipw::{AipwEstimator, CensoringModel, Nuisance};
use epistat_survival::{AipwSurvival, CoxTies, Surv};
use epistat_testkit::load_json;
use serde::Deserialize;

#[derive(Deserialize)]
struct Block {
    mean1: Vec<f64>,
    se1: Vec<f64>,
    mean0: Vec<f64>,
    se0: Vec<f64>,
    diff_se: Vec<f64>,
}

#[derive(Deserialize)]
struct Scenario {
    name: String,
    times: Vec<f64>,
    censor: String,
    time: Vec<f64>,
    status: Vec<i64>,
    a: Vec<f64>,
    x1: Vec<f64>,
    x2: Vec<f64>,
    aiptw: Block,
    iptw: Block,
    iptw_full: Block,
}

#[derive(Deserialize)]
struct Reference {
    scenarios: Vec<Scenario>,
}

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-300)
}

fn table(s: &Scenario) -> Table<'static> {
    let a: Vec<i64> = s.a.iter().map(|&a| i64::from(a > 0.5)).collect();
    Table::builder()
        .col("time", s.time.clone())
        .col("status", s.status.clone())
        .col("a", a)
        .col("x1", s.x1.clone())
        .col("x2", s.x2.clone())
        .build()
        .unwrap()
}

/// `ate(coxph(Surv(time, status) ~ a + x1 + x2, ties = "breslow"),
/// glm(a ~ x1 + x2), prodlim(Hist(time, 1 - status) ~ a))`.
fn spec(s: &Scenario, estimator: AipwEstimator) -> AipwSurvival {
    AipwSurvival::new(Surv::right("time", "status"), "a", s.times.clone())
        .terms(["x1", "x2"])
        .ties(CoxTies::Breslow)
        .censoring_model(CensoringModel::KaplanMeierByArm)
        .estimator(estimator)
}

/// The risks and standard errors of `spec` against the block of `ate`.
fn check(spec: &AipwSurvival, data: &Table<'_>, block: &Block, label: &str) {
    let fit = spec.fit(data).unwrap();
    let risks = fit.estimate().risks();
    let k = block.mean0.len();
    let se = risks.se().unwrap();
    let diff_se = risks
        .contrast(1, 0)
        .unwrap()
        .difference_inference()
        .as_ref()
        .unwrap()
        .se()
        .to_vec();
    for t in 0..k {
        assert!(
            (risks.risk()[t].unwrap() - block.mean0[t]).abs() < 2e-12,
            "{label}"
        );
        assert!(
            (risks.risk()[k + t].unwrap() - block.mean1[t]).abs() < 2e-12,
            "{label}"
        );
        for (got, want, what) in [
            (se[t].unwrap(), block.se0[t], "se0"),
            (se[k + t].unwrap(), block.se1[t], "se1"),
            (diff_se[t].unwrap(), block.diff_se[t], "difference se"),
        ] {
            assert!(
                rel(got, want) < 1e-11,
                "{label} {what} at {t}: {got} against {want}"
            );
        }
    }
}

fn scenarios() -> Vec<Scenario> {
    let r: Reference = load_json("tests/data/aipw_surv.json");
    r.scenarios
        .into_iter()
        .filter(|s| s.censor == "km")
        .collect()
}

/// Left unset, the variance of the weighting estimator is that of
/// `known.nuisance = FALSE`. That of the augmented estimator is its
/// efficient influence function, `ate`'s `known.nuisance = TRUE`: the terms
/// of the propensity and censoring models vanish from it when the models
/// are right, and `ate`'s `known.nuisance = FALSE` adds their estimates,
/// which move its standard errors here by a few percent.
#[test]
fn the_default_variance_is_that_of_estimated_models() {
    let scenarios = scenarios();
    assert_eq!(scenarios.len(), 2);
    for s in &scenarios {
        let data = table(s);
        check(
            &spec(s, AipwEstimator::Iptw),
            &data,
            &s.iptw_full,
            &format!("{} IPTW", s.name),
        );
        check(
            &spec(s, AipwEstimator::Aiptw),
            &data,
            &s.aiptw,
            &format!("{} AIPTW", s.name),
        );
    }
}

/// `Nuisance::Known` fixes the propensity and censoring models, as
/// `known.nuisance = TRUE`; the augmented estimator refuses
/// `Nuisance::Estimated`, since its variance already accounts for them.
#[test]
fn known_models_are_asked_for_explicitly() {
    for s in &scenarios() {
        let data = table(s);
        check(
            &spec(s, AipwEstimator::Iptw).nuisance(Nuisance::Known),
            &data,
            &s.iptw,
            &format!("{} IPTW, known.nuisance = TRUE", s.name),
        );
        assert!(
            spec(s, AipwEstimator::Aiptw)
                .nuisance(Nuisance::Estimated)
                .fit(&data)
                .is_err(),
            "{}",
            s.name
        );
    }
}
