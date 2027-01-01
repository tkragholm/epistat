//! The `Initiators` specification on a person-period table, checked against
//! TrialEmulation 0.0.5 `initiators(estimand_type = "PP")`: the follow-up
//! time interacted with the assigned treatment, trials started only between a
//! first and a last period with censoring weights, and the summary of the
//! weights of the expanded trials. See `data/initiators_spec.R`.
//!
//! # The tolerances
//!
//! As in `r_trial_msm.rs`: the models are fitted by IRLS from the same start
//! with the same stopping rule as `glm`, so the weights agree to
//! `delta = 1e-9` relative and the coefficients and the cluster-robust
//! covariance of the outcome model to `1e-8`. A sum or mean of `n` weights
//! then agrees to `delta + n eps` relative, the smallest and largest weight
//! to `delta`, and the effective sample size, a ratio of a squared sum and a
//! sum of squares, to `4 delta + 2 n eps`. A deviation `w - mean` moves by at
//! most `2 delta w_max`, so the standard deviation moves by that much and the
//! coefficient of variation, the standard deviation over the mean, by
//! `2 delta w_max / sd + delta + n eps` relative.

use epistat_core::Table;
use epistat_survival::weighting::trials::{Initiators, TimeTrend, TrialEstimand};
use epistat_testkit::load_json;
use serde::Deserialize;

const EPS: f64 = f64::EPSILON;
const DELTA: f64 = 1e-9;

#[derive(Deserialize)]
struct Reference {
    data: Data,
    analyses: Vec<Analysis>,
}

#[derive(Deserialize)]
struct Data {
    id: Vec<i64>,
    period: Vec<i64>,
    treatment: Vec<i64>,
    x1: Vec<f64>,
    x2: Vec<f64>,
    age_s: Vec<f64>,
    outcome: Vec<i64>,
    censored: Vec<i64>,
    eligible: Vec<i64>,
}

#[derive(Deserialize)]
struct Analysis {
    name: String,
    msm_names: Vec<String>,
    msm_coef: Vec<f64>,
    msm_vcov: Vec<f64>,
    weights: Weights,
}

#[derive(Deserialize)]
struct Weights {
    n: usize,
    sum: f64,
    min: f64,
    max: f64,
    mean: f64,
    sd: f64,
    ess: f64,
}

fn load() -> Reference {
    load_json("tests/data/initiators_spec.json")
}

fn table(d: &Data) -> Table<'static> {
    Table::builder()
        .col("id", d.id.clone())
        .col("period", d.period.clone())
        .col("treatment", d.treatment.clone())
        .col("x1", d.x1.clone())
        .col("x2", d.x2.clone())
        .col("age_s", d.age_s.clone())
        .col("outcome", d.outcome.clone())
        .col("censored", d.censored.clone())
        .col("eligible", d.eligible.clone())
        .build()
        .unwrap()
}

/// The per-protocol analysis both references share: switch weights with
/// `x1` in the numerator and `x1 + x2 + age_s` in the denominator, and the
/// outcome model on `x1 + x2 + age_s`.
fn per_protocol() -> Initiators {
    Initiators::new("id", "period", "treatment", "outcome", "eligible")
        .estimand_type(TrialEstimand::PerProtocol)
        .outcome_cov(["x1", "x2", "age_s"])
        .switch_n_cov("x1")
        .switch_d_cov(["x1", "x2", "age_s"])
}

/// Checks the outcome model of `spec` on the reference `a`, matching the
/// coefficients by name, and the summary of the trial weights.
fn check(spec: &Initiators, data: &Table<'_>, a: &Analysis) {
    let fit = spec.fit(data).unwrap();
    let names = fit.names();
    assert_eq!(names.len(), a.msm_names.len(), "{}: {names:?}", a.name);
    // The position in R's coefficients of each of ours.
    let at: Vec<usize> = names
        .iter()
        .map(|name| {
            a.msm_names
                .iter()
                .position(|r| r == name)
                .unwrap_or_else(|| panic!("{}: {name} is not among R's names", a.name))
        })
        .collect();
    let p = names.len();
    let estimates = fit.msm().estimates();
    let covariance = fit.msm().covariance();
    for j in 0..p {
        assert!(
            (estimates[j] - a.msm_coef[at[j]]).abs() < 1e-8,
            "{} {}: {} against {}",
            a.name,
            names[j],
            estimates[j],
            a.msm_coef[at[j]]
        );
        for k in 0..p {
            let mine = covariance.get(j, k).unwrap();
            let theirs = a.msm_vcov[at[k] * p + at[j]];
            assert!(
                (mine - theirs).abs() < 1e-8,
                "{} covariance {j} {k}: {mine} against {theirs}",
                a.name
            );
        }
    }
    let r = &a.weights;
    let w = fit.weight_summary().unwrap();
    let n = r.n as f64;
    let close = |mine: f64, theirs: f64, rel: f64, what: &str| {
        assert!(
            (mine - theirs).abs() <= rel * theirs.abs(),
            "{} weights {what}: {mine} against {theirs}",
            a.name
        );
    };
    assert_eq!(w.n(), r.n, "{} weights n", a.name);
    close(w.sum(), r.sum, DELTA + n * EPS, "sum");
    close(w.mean(), r.mean, DELTA + n * EPS, "mean");
    close(w.min(), r.min, DELTA, "min");
    close(w.max(), r.max, DELTA, "max");
    close(
        w.coefficient_of_variation().unwrap(),
        r.sd / r.mean,
        2.0 * DELTA * r.max / r.sd + DELTA + n * EPS,
        "coefficient of variation",
    );
    close(
        w.effective_sample_size().unwrap(),
        r.ess,
        4.0 * DELTA + 2.0 * n * EPS,
        "effective sample size",
    );
}

fn analysis<'r>(reference: &'r Reference, name: &str) -> &'r Analysis {
    reference.analyses.iter().find(|a| a.name == name).unwrap()
}

/// `include_followup_time = ~followup_time + I(followup_time^2) +
/// assigned_treatment:followup_time` with `include_trial_period =
/// ~trial_period`.
#[test]
fn the_follow_up_time_by_treatment_agrees_with_trial_emulation() {
    let reference = load();
    let data = table(&reference.data);
    let spec = per_protocol()
        .include_trial_period(TimeTrend::Linear)
        .interaction(TimeTrend::Linear);
    check(&spec, &data, analysis(&reference, "interaction"));
}

/// `first_period = 1, last_period = 4`, with censoring weights by the
/// previous treatment, R's `pool_cense = "none"`.
#[test]
fn trials_between_a_first_and_a_last_period_agree_with_trial_emulation() {
    let reference = load();
    let data = table(&reference.data);
    let spec = per_protocol()
        .first_period(1)
        .last_period(4)
        .cense("censored")
        .cense_n_cov("x1")
        .cense_d_cov(["x1", "x2", "age_s"]);
    check(&spec, &data, analysis(&reference, "periods"));
}

/// A first period after the last is refused, and so are periods in which
/// no eligible row starts a trial.
#[test]
fn periods_without_trials_are_refused() {
    let reference = load();
    let data = table(&reference.data);
    let error = per_protocol()
        .first_period(4)
        .last_period(1)
        .fit(&data)
        .unwrap_err()
        .into_error();
    assert!(
        matches!(error, epistat_survival::Error::Options(_)),
        "{error:?}"
    );
    let error = per_protocol()
        .first_period(100)
        .fit(&data)
        .unwrap_err()
        .into_error();
    assert!(
        matches!(error, epistat_survival::Error::NoInformation(_)),
        "{error:?}"
    );
}

/// Narrowing the periods keeps the trials that start in them: the summary
/// of the weights counts the rows of those trials only.
#[test]
fn narrower_periods_start_fewer_trials() {
    let reference = load();
    let data = table(&reference.data);
    let all = per_protocol().fit(&data).unwrap();
    let some = per_protocol()
        .first_period(1)
        .last_period(4)
        .fit(&data)
        .unwrap();
    assert!(some.n_trials() < all.n_trials());
    assert!(some.weight_summary().unwrap().n() < all.weight_summary().unwrap().n());
}
