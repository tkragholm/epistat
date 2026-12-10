//! The Hosmer-Lemeshow test and the calibration intercept and slope checked
//! against `ResourceSelection::hoslem.test` and `rms::val.prob` under R 4.6
//! (`tests/data/calibration.R`): fitted risks of a logistic model, a
//! miscalibrated transform of them and risks rounded to one decimal, which
//! tie and give fewer groups than asked for.
//!
//! The groups, their counts and their numbers of events are exact. The
//! expected counts are sums of at most 400 risks below 1, which two
//! implementations add in different orders, so they agree to `400 ε` of the
//! sum and are checked to `1e-12` relative. The statistic is a sum of at
//! most ten terms, each a squared difference of such sums divided by one,
//! and is checked to `1e-10` relative, and its p-value to `1e-10` relative.
//!
//! The intercept and slope are checked against `val.prob` and their
//! standard errors, and the intercept in the large, against `glm()` with its
//! default controls, which `calibration_line` uses. Both run the same Newton
//! iterations from the same starting means on a well-conditioned design of
//! two columns, so they differ by the rounding of their solvers, about
//! `κ² ε ≈ 1e-14` per iteration, and `val.prob`'s `lrm.fit` agrees with
//! `glm()` to `1e-12` (checked in the script). The estimates and standard
//! errors, of order 0.1 to 1, are checked to `1e-10` absolute, and `U`, a
//! difference of two deviances near 500, to `1e-9` absolute.

use epistat_core::Level;
use epistat_glm::calibration::{Grouping, calibration_line, hosmer_lemeshow};
use epistat_testkit::load_json;
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    p: Vec<f64>,
    y: Vec<f64>,
    hoslem: Vec<Groups>,
    equal: Vec<Groups>,
    line: Line,
}

#[derive(Deserialize)]
struct Groups {
    g: usize,
    observed: Vec<f64>,
    expected: Vec<f64>,
    n: Vec<usize>,
    lower: Option<Vec<f64>>,
    upper: Option<Vec<f64>>,
    breaks: Option<Vec<f64>>,
    statistic: f64,
    df: f64,
    p: f64,
}

#[derive(Deserialize)]
struct Line {
    intercept: f64,
    slope: f64,
    se: Vec<f64>,
    u_chisq: f64,
    u_p: f64,
    large: f64,
    large_se: f64,
}

fn reference() -> Reference {
    load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/calibration.json"
    ))
}

#[track_caller]
fn close(got: f64, want: f64, relative: f64, label: &str) -> f64 {
    let deviation = (got - want).abs() / want.abs().max(f64::MIN_POSITIVE);
    assert!(
        deviation <= relative,
        "{label}: {got} against {want}, {deviation:e}"
    );
    deviation
}

#[test]
fn hosmer_lemeshow_matches_hoslem_test() {
    let mut largest = 0.0_f64;
    for case in &reference().cases {
        for (grouping, tables) in [
            (Grouping::Quantiles as fn(usize) -> Grouping, &case.hoslem),
            (Grouping::EqualSize, &case.equal),
        ] {
            for want in tables {
                let label = format!("{} {:?}", case.name, grouping(want.g));
                let hl = hosmer_lemeshow(&case.y, &case.p, grouping(want.g)).unwrap();
                let n: Vec<usize> = hl.groups.iter().map(|g| g.n).collect();
                assert_eq!(n, want.n, "{label}: group sizes");
                for (k, group) in hl.groups.iter().enumerate() {
                    assert_eq!(group.observed, want.observed[k], "{label}: events");
                    largest = largest.max(close(group.expected, want.expected[k], 1e-12, &label));
                    if let (Some(lower), Some(upper)) = (&want.lower, &want.upper) {
                        assert_eq!((group.lower, group.upper), (lower[k], upper[k]));
                    }
                    if let Some(breaks) = &want.breaks {
                        // The cut points are type 7 quantiles, which both
                        // interpolate in one subtraction and one product.
                        close(group.lower, breaks[k], 1e-14, &label);
                        close(group.upper, breaks[k + 1], 1e-14, &label);
                    }
                }
                assert_eq!(hl.test.df(), Some(want.df), "{label}: df");
                largest = largest.max(close(
                    hl.test.statistic().unwrap(),
                    want.statistic,
                    1e-10,
                    &label,
                ));
                largest = largest.max(close(hl.test.p_value().unwrap(), want.p, 1e-10, &label));
            }
        }
    }
    println!("largest relative deviation from hoslem.test: {largest:e}");
}

#[test]
fn calibration_line_matches_val_prob() {
    let mut largest = 0.0_f64;
    for case in &reference().cases {
        let line = calibration_line(&case.y, &case.p, Level::P95).unwrap();
        let want = &case.line;
        for (got, want, label) in [
            (line.intercept.estimate, want.intercept, "intercept"),
            (line.slope.estimate, want.slope, "slope"),
            (line.intercept.se.unwrap(), want.se[0], "intercept se"),
            (line.slope.se.unwrap(), want.se[1], "slope se"),
            (line.in_the_large.estimate, want.large, "in the large"),
            (
                line.in_the_large.se.unwrap(),
                want.large_se,
                "in the large se",
            ),
        ] {
            let deviation = (got - want).abs();
            assert!(
                deviation < 1e-10,
                "{} {label}: {got} against {want}",
                case.name
            );
            largest = largest.max(deviation);
        }
        // val.prob does not clamp U at 0; at a fit that is the prediction's
        // own recalibration R's U is a rounding error around 0.
        let u = line.unreliability.statistic().unwrap();
        assert!(
            (u - want.u_chisq.max(0.0)).abs() < 1e-9,
            "{} U: {u} against {}",
            case.name,
            want.u_chisq
        );
        let p = line.unreliability.p_value().unwrap();
        assert!((p - want.u_p).abs() < 1e-9, "{} U p: {p}", case.name);
    }
    println!("largest absolute deviation from val.prob: {largest:e}");
}
