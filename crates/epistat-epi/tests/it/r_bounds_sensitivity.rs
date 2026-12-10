//! The sensitivity bounds and tipping points of `bounds::sensitivity`
//! against their closed form in R 4.6.1, written by
//! `tests/data/bounds_sensitivity.R` on the tables of `bounds.json`.
//!
//! Tolerances. The ends and standard errors are formed as those of
//! `r_bounds.rs`, with the same `1e-14` and `1e-8`. R finds the tipping
//! point by `uniroot` to `1e-15` on an end that is linear near the root with
//! a slope of order 1, and the Rust code solves that line, so the two agree
//! to the rounding of the ends at the root, a few `ε` over the slope; `1e-13`
//! is many times that.

use epistat_epi::bounds::StratumShares;
use epistat_epi::bounds::sensitivity::{sensitivity_bounds, tipping_point};
use epistat_testkit::load_json;
use serde::Deserialize;

use crate::r_bounds::tables;

const END_TOLERANCE: f64 = 1e-14;
const SE_TOLERANCE: f64 = 1e-8;
const TIPPING_TOLERANCE: f64 = 1e-13;

#[derive(Deserialize)]
struct Reference {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    cells: Vec<[f64; 4]>,
    weights: Option<Vec<f64>>,
    tipping: f64,
    results: Vec<Expected>,
}

#[derive(Deserialize)]
struct Expected {
    delta: f64,
    ends: [f64; 6],
    se: [f64; 6],
}

#[test]
fn sensitivity_bounds_match_the_closed_form_in_r() {
    let reference: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/bounds_sensitivity.json"
    ));
    let mut worst = [0.0_f64; 3];
    for case in &reference.cases {
        let strata = tables(&case.cells);
        let weights = case
            .weights
            .as_deref()
            .map_or(StratumShares::Observed, StratumShares::Given);
        let tipping = tipping_point(&strata, weights).unwrap();
        let d = (tipping - case.tipping).abs();
        assert!(
            d <= TIPPING_TOLERANCE,
            "{}: tipping {tipping} against {}",
            case.name,
            case.tipping
        );
        worst[2] = worst[2].max(d / TIPPING_TOLERANCE);
        let at = sensitivity_bounds(&strata, tipping, weights)
            .unwrap();
        let at = at.effect();
        let nearest = at.lower.value.abs().min(at.upper.value.abs());
        assert!(
            nearest <= TIPPING_TOLERANCE,
            "{}: an end of {nearest} at the tipping point",
            case.name
        );
        for expected in &case.results {
            let label = format!("{} delta {}", case.name, expected.delta);
            let b = sensitivity_bounds(&strata, expected.delta, weights).unwrap();
            let ends = [b.effect(), b.risk1(), b.risk0()];
            for k in 0..6 {
                let end = if k % 2 == 0 {
                    ends[k / 2].lower
                } else {
                    ends[k / 2].upper
                };
                let d = (end.value - expected.ends[k]).abs();
                assert!(
                    d <= END_TOLERANCE,
                    "{label} end {k}: {} against {}",
                    end.value,
                    expected.ends[k]
                );
                worst[0] = worst[0].max(d / END_TOLERANCE);
                let s = end
                    .se
                    .unwrap_or_else(|| panic!("{label} end {k}: no standard error"));
                let d = (s - expected.se[k]).abs();
                assert!(
                    d <= SE_TOLERANCE,
                    "{label} se {k}: {s} against {}",
                    expected.se[k]
                );
                worst[1] = worst[1].max(d / SE_TOLERANCE);
            }
        }
    }
    println!(
        "worst end {:.3}, standard error {:.3}, tipping point {:.3} of the tolerance",
        worst[0], worst[1], worst[2]
    );
}
