//! The covariance of two means with one, two and three crossed clusterings,
//! checked against `sandwich::vcovCL` 3.1.3 in R (`tests/data/multiway.R`)
//! under both small-sample rules.
//!
//! Tolerance. Each term sums the squares of at most 400 cluster sums of at
//! most 400 values, which loses some `400 ε` of the term, and the terms are of
//! the size of the result. The entries are checked to `1e-12` relative to the
//! geometric mean of their two variances.

use epistat_inference::{ClusterRule, Clusters, Influence, InfluenceScale, Keys};
use epistat_testkit::load_json;
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    y1: Vec<f64>,
    y2: Vec<f64>,
    a: Vec<u32>,
    b: Vec<u32>,
    c: Vec<u32>,
    small_sample: Vec<Vec<f64>>,
    no_small_sample: Vec<Vec<f64>>,
}

#[test]
fn several_clusterings_agree_with_sandwich() {
    let r: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/multiway.json"
    ));
    let n = r.y1.len();
    let mut psi = Vec::with_capacity(2 * n);
    for y in [&r.y1, &r.y2] {
        let mean = y.iter().sum::<f64>() / n as f64;
        psi.extend(y.iter().map(|v| v - mean));
    }
    let influence = Influence::from_values(
        psi,
        Keys::Rows((0..u32::try_from(n).unwrap()).collect()),
        2,
        InfluenceScale::PerUnit,
        ClusterRule::SmallSample,
    )
    .unwrap();
    let ways = [&r.a, &r.b, &r.c].map(|codes| Clusters::per_row(codes).unwrap());
    let ways: Vec<&Clusters> = ways.iter().collect();
    for (rule, expected) in [
        (ClusterRule::SmallSample, &r.small_sample),
        (ClusterRule::NoSmallSample, &r.no_small_sample),
    ] {
        assert_eq!(expected.len(), 3);
        for (k, expected) in expected.iter().enumerate() {
            let found = influence.variance_multiway_with(&ways[..=k], rule).unwrap();
            for i in 0..2 {
                for j in 0..2 {
                    let size = (expected[3 * i] * expected[3 * j]).sqrt();
                    let value = found.get(i, j).unwrap();
                    assert!(
                        (value - expected[2 * i + j]).abs() <= 1e-12 * size,
                        "{} clusterings, {rule:?}, entry ({i}, {j}): {value} against {}",
                        k + 1,
                        expected[2 * i + j]
                    );
                }
            }
        }
    }
}
