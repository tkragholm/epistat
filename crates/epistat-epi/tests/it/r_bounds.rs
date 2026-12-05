//! The bounds of `bounds::ate_bounds` under every combination of the two
//! monotone assumptions, against the closed forms of `tests/data/bounds.R`
//! (R 4.6.1; no CRAN package computes them).
//!
//! Tolerances. An end is a cell share plus an arm share times an observed
//! risk, or a difference of two such, averaged over at most five strata: a
//! few roundings of numbers no larger than 1 in each, so `1e-14` is many
//! times their error. A standard error is compared with the one R forms from
//! central differences of step `h = 1e-5`. Their truncation error is
//! `h^2 |f'''| / 6`, below `1e-9` for these ratios of shares no smaller than
//! 0.03, and their rounding error about `ε / h`, `2e-11`; through the
//! variance and its square root this moves a standard error by well under
//! `1e-8`, the tolerance, at standard errors of 0.005 and above. An end that
//! is constant has a standard error of 0 here and of about `1e-13` in R.

use epistat_epi::Counts2x2;
use epistat_epi::bounds::{Assumptions, BoundsOptions, Monotone, StratumWeights, ate_bounds};
use epistat_testkit::load_json;
use serde::Deserialize;

const END_TOLERANCE: f64 = 1e-14;
const SE_TOLERANCE: f64 = 1e-8;

#[derive(Deserialize)]
struct Reference {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    cells: Vec<[f64; 4]>,
    weights: Option<Vec<f64>>,
    results: Vec<Expected>,
}

#[derive(Deserialize)]
struct Expected {
    response: String,
    selection: String,
    ends: Option<[f64; 6]>,
    se: Option<[f64; 6]>,
}

fn direction(name: &str) -> Option<Monotone> {
    match name {
        "none" => None,
        "increasing" => Some(Monotone::Increasing),
        "decreasing" => Some(Monotone::Decreasing),
        other => panic!("unknown direction {other}"),
    }
}

pub(crate) fn tables(cells: &[[f64; 4]]) -> Vec<Counts2x2> {
    cells
        .iter()
        .map(|c| Counts2x2 {
            exposed_cases: c[0],
            exposed_noncases: c[1],
            unexposed_cases: c[2],
            unexposed_noncases: c[3],
        })
        .collect()
}

#[test]
fn ate_bounds_match_the_closed_forms_in_r() {
    let reference: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/bounds.json"
    ));
    let (mut worst_end, mut worst_se) = (0.0_f64, 0.0_f64);
    for case in &reference.cases {
        let strata = tables(&case.cells);
        let weights = case
            .weights
            .as_deref()
            .map_or(StratumWeights::Shares, StratumWeights::Given);
        for expected in &case.results {
            let label = format!("{} {} {}", case.name, expected.response, expected.selection);
            let options = BoundsOptions {
                assumptions: Assumptions {
                    response: direction(&expected.response),
                    selection: direction(&expected.selection),
                },
                weights,
                ..Default::default()
            };
            let got = ate_bounds(&strata, &options).unwrap();
            let (Some(want), Some(got)) = (expected.ends, got.as_ref()) else {
                assert_eq!(expected.ends.is_none(), got.is_none(), "{label}: refuted");
                continue;
            };
            let b = got.bounds;
            let ends = [b.effect, b.risk1, b.risk0];
            let se = expected.se.expect("standard errors with ends");
            for k in 0..6 {
                let end = if k % 2 == 0 {
                    ends[k / 2].lower
                } else {
                    ends[k / 2].upper
                };
                let d = (end.value - want[k]).abs();
                assert!(
                    d <= END_TOLERANCE,
                    "{label} end {k}: {} against {}",
                    end.value,
                    want[k]
                );
                worst_end = worst_end.max(d / END_TOLERANCE);
                let s = end
                    .se
                    .unwrap_or_else(|| panic!("{label} end {k}: no standard error"));
                let d = (s - se[k]).abs();
                assert!(d <= SE_TOLERANCE, "{label} se {k}: {s} against {}", se[k]);
                worst_se = worst_se.max(d / SE_TOLERANCE);
            }
        }
    }
    println!("worst end {worst_end:.3}, worst standard error {worst_se:.3} of the tolerance");
}
