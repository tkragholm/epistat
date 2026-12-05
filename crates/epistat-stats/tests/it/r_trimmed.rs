//! The trimmed mean checked against R 4.6's `mean(x, trim = t)` and
//! `WRS2::trimse` and `WRS2::winvar` 1.1.7 (`tests/data/trimmed.R`), on
//! samples of 3 to 57 values with ties, a long tail and an outlier, at
//! shares from 0 to 0.45, and its influence values against the winsorised
//! values of `WRS2:::winval` centred and divided by `1 - 2t`.
//!
//! R sums in extended precision and here the sums run over eight lanes in
//! double precision, so a mean of at most 57 values agrees to some `60 ε`
//! of the largest magnitude summed, and a variance, a sum of squared
//! deviations from such a mean, to the same relative amount. The estimate,
//! the influence values and the winsorised variance are checked to `1e-13`
//! of the largest value in the sample, and the standard error, a root of
//! the variance, to `1e-13` relative.

use epistat_stats::trimmed::trimmed_mean;
use epistat_testkit::load_json;
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    cases: Vec<Sample>,
}

#[derive(Deserialize)]
struct Sample {
    name: String,
    x: Vec<f64>,
    share: f64,
    estimate: f64,
    se: f64,
    winvar: f64,
    influence: Vec<f64>,
}

const TOLERANCE: f64 = 1e-13;

#[test]
fn trimmed_means_match_r_and_wrs2() {
    let reference: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/trimmed.json"
    ));
    let mut worst = 0.0_f64;
    for case in &reference.cases {
        let label = format!("{} {}", case.name, case.share);
        let t = trimmed_mean(&case.x, case.share).unwrap();
        let scale = case.x.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let mut check = |got: f64, want: f64, of: f64, what: &str| {
            let d = (got - want).abs() / (TOLERANCE * of);
            assert!(d <= 1.0, "{label} {what}: {got} against {want}");
            worst = worst.max(d);
        };
        check(t.estimate, case.estimate, scale, "estimate");
        check(
            t.winsorised_variance.unwrap(),
            case.winvar,
            scale * scale,
            "winvar",
        );
        check(t.se.unwrap(), case.se, case.se.max(f64::MIN_POSITIVE), "se");
        for (got, want) in t.influence.iter().zip(&case.influence) {
            check(*got, *want, scale, "influence");
        }
        assert_eq!(t.influence.len(), case.x.len(), "{label}");
    }
    eprintln!("largest deviation: {worst:.3} of the tolerance");
}
