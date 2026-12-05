//! The one-step correction checked against the augmented inverse probability
//! weighted mean of an outcome missing at random, written out in R 4.6 from
//! the same fitted outcome and response models (`tests/data/one_step.R`), with
//! the standard error `sd(D) / sqrt(n)` and clustered in groups of five.
//!
//! Tolerance. The influence values are formed here from R's fitted values
//! in the same operations as R's, so they agree to a few ulp of their size,
//! about 10. The estimate adds the mean of 500 of them to the plug-in
//! estimate, and R sums in extended precision and here over eight lanes:
//! some `500 ε` of the largest value, below `1e-12` absolute on an estimate
//! near 1, checked to `1e-12`. The standard errors are roots of sums of 500
//! squares of centred values, checked to `1e-12` relative.

use epistat_inference::one_step::one_step;
use epistat_inference::{ClusterRule, Clusters, Influence, InfluenceScale, Keys};
use epistat_testkit::load_json;
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    y: Vec<f64>,
    observed: Vec<f64>,
    m: Vec<f64>,
    pi: Vec<f64>,
    cluster: Vec<u32>,
    plug_in: f64,
    estimate: f64,
    se: f64,
    se_cluster: f64,
}

#[test]
fn the_one_step_mean_is_the_augmented_weighted_mean() {
    let r: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/one_step.json"
    ));
    let n = r.y.len();
    let plug_in = r.m.iter().sum::<f64>() / n as f64;
    assert!((plug_in - r.plug_in).abs() <= 1e-14);
    let d: Vec<f64> = (0..n)
        .map(|i| r.observed[i] * (r.y[i] - r.m[i]) / r.pi[i] + r.m[i] - plug_in)
        .collect();
    let influence = Influence::from_values(
        d,
        Keys::Rows((0..u32::try_from(n).unwrap()).collect()),
        1,
        InfluenceScale::PerUnit,
        ClusterRule::SmallSample,
    )
    .unwrap();
    let corrected = one_step(&[plug_in], &influence, None).unwrap();
    let estimate = corrected.estimate[0];
    assert!(
        (estimate - r.estimate).abs() <= 1e-12,
        "{estimate} against {}",
        r.estimate
    );
    let se = corrected.standard_errors()[0].unwrap();
    assert!((se - r.se).abs() <= 1e-12 * r.se, "{se} against {}", r.se);
    let clusters = Clusters::per_row(&r.cluster).unwrap();
    let clustered = one_step(&[plug_in], &influence, Some(&clusters)).unwrap();
    assert_eq!(clustered.estimate, corrected.estimate);
    let se = clustered.standard_errors()[0].unwrap();
    assert!(
        (se - r.se_cluster).abs() <= 1e-12 * r.se_cluster,
        "{se} against {}",
        r.se_cluster
    );
    eprintln!(
        "deviation: estimate {:e}, se {:e}",
        (estimate - r.estimate).abs(),
        (corrected.standard_errors()[0].unwrap() - r.se).abs() / r.se
    );
}
