//! The performance measures of a simulation study checked against
//! `rsimsum::simsum` 0.13.1 in R 4.6 (`tests/data/simsum.R`): 400 replicates
//! of a mean with its standard error, with the standard error too small, and
//! with a true value per replicate, at two levels.
//!
//! Tolerance. Each measure is a mean or a root of a mean of 400 terms or of
//! their squares, which R sums in another order, some in extended precision,
//! so the two agree to some `400 ε` relative, and the relative error, a
//! ratio of two of them less 1, loses up to the factor `M / |M - E|`, below
//! 30 here: `1e-12` relative for every measure. The coverage counts the
//! same intervals, formed from the same normal quantile, and is checked to
//! the bit.

use epistat_core::Level;
use epistat_inference::simulation::{Measure, summarise};
use epistat_testkit::load_json;
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    cases: Vec<Study>,
}

#[derive(Deserialize)]
struct Value {
    value: f64,
    mcse: Option<f64>,
}

#[derive(Deserialize)]
struct Study {
    name: String,
    estimates: Vec<f64>,
    se: Vec<f64>,
    truth: Vec<f64>,
    level: f64,
    nsim: usize,
    mean: Value,
    bias: Value,
    empse: Value,
    modelse: Value,
    relerror: Value,
    cover: Value,
}

const TOLERANCE: f64 = 1e-12;

fn check(got: Measure, want: &Value, mcse: bool, label: &str) -> f64 {
    let mut worst = 0.0_f64;
    let pairs = [
        (got.value, Some(want.value)),
        (if mcse { got.mcse } else { None }, want.mcse),
    ];
    for (g, w) in pairs {
        if let (Some(g), Some(w)) = (g, w) {
            let d = (g - w).abs() / (TOLERANCE * w.abs());
            assert!(d <= 1.0, "{label}: {g} against {w}");
            worst = worst.max(d);
        }
    }
    worst
}

#[test]
fn measures_match_rsimsum() {
    let reference: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/simsum.json"
    ));
    let mut worst = 0.0_f64;
    for case in &reference.cases {
        let level = Level::confidence(case.level).unwrap();
        let s = summarise(&case.estimates, &case.se, &case.truth, level).unwrap();
        let name = &case.name;
        assert_eq!(s.replicates, case.nsim, "{name}");
        // rsimsum gives the mean no Monte Carlo standard error.
        assert!(case.mean.mcse.is_none());
        worst = worst.max(check(s.mean, &case.mean, false, &format!("{name} mean")));
        assert_eq!(s.mean.mcse, s.bias.mcse);
        for (got, want, label) in [
            (s.bias, &case.bias, "bias"),
            (s.empirical_se, &case.empse, "empse"),
            (s.model_se, &case.modelse, "modelse"),
            (s.relative_error, &case.relerror, "relerror"),
        ] {
            worst = worst.max(check(got, want, true, &format!("{name} {label}")));
        }
        assert_eq!(s.coverage.value, Some(case.cover.value), "{name} cover");
        worst = worst.max(check(
            s.coverage,
            &case.cover,
            true,
            &format!("{name} cover"),
        ));
    }
    eprintln!("largest deviation: {worst:.3} of the tolerance");
}
