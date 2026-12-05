//! The bounds of `bounds::instrument::iv_bounds` against
//! `bpbounds::bpbounds` 0.1.8 (R 4.6.1) for the sharp bounds and the
//! inequalities, and against their closed form in R for the natural bounds,
//! written by `tests/data/bounds_iv.R`.
//!
//! Tolerances. An end is a sum of at most seven shares, each a count over the
//! persons at a level of the instrument: a few roundings of numbers no
//! larger than 1, so `1e-14` is many times their error. A standard error is
//! compared with the one R forms from central differences of step `1e-6`.
//! Each candidate is linear in the shares, so the differences have no
//! truncation error, and their rounding error is about `ε / h`, `2e-10`, in
//! each coefficient; through the variance and its square root this moves a
//! standard error by well under `1e-8`, the tolerance.

use epistat_epi::Counts2x2;
use epistat_epi::bounds::Bounds;
use epistat_epi::bounds::instrument::{IvOptions, iv_bounds};
use epistat_testkit::load_json;
use serde::Deserialize;

const END_TOLERANCE: f64 = 1e-14;
const SE_TOLERANCE: f64 = 1e-8;

#[derive(Deserialize)]
struct Reference {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
pub(crate) struct Case {
    pub(crate) name: String,
    pub(crate) counts: [[f64; 4]; 2],
    instrumental: bool,
    monotonicity: bool,
    natural: Option<[f64; 6]>,
    natural_se: Option<[f64; 6]>,
    sharp: Option<[f64; 6]>,
    sharp_se: Option<[f64; 6]>,
    monotone: Option<[f64; 6]>,
    monotone_se: Option<[f64; 6]>,
}

impl Case {
    pub(crate) fn tables(&self) -> [Counts2x2; 2] {
        self.counts.map(|c| Counts2x2 {
            exposed_cases: c[0],
            exposed_noncases: c[1],
            unexposed_cases: c[2],
            unexposed_noncases: c[3],
        })
    }
}

pub(crate) fn cases() -> Vec<Case> {
    let reference: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/bounds_iv.json"
    ));
    reference.cases
}

/// The worst deviations of the ends and standard errors of `got` from
/// `want`, in units of their tolerances.
fn compare(
    label: &str,
    got: Option<&Bounds>,
    want: Option<[f64; 6]>,
    se: Option<[f64; 6]>,
) -> [f64; 2] {
    let (Some(got), Some(want)) = (got, want) else {
        assert_eq!(got.is_none(), want.is_none(), "{label}: defined");
        return [0.0, 0.0];
    };
    let se = se.expect("standard errors with ends");
    let mut worst = [0.0_f64; 2];
    let ends = [got.effect, got.risk1, got.risk0];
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
        worst[0] = worst[0].max(d / END_TOLERANCE);
        let s = end
            .se
            .unwrap_or_else(|| panic!("{label} end {k}: no standard error"));
        let d = (s - se[k]).abs();
        assert!(d <= SE_TOLERANCE, "{label} se {k}: {s} against {}", se[k]);
        worst[1] = worst[1].max(d / SE_TOLERANCE);
    }
    worst
}

#[test]
fn iv_bounds_match_bpbounds() {
    let mut worst = [0.0_f64; 2];
    for case in cases() {
        let tables = case.tables();
        let got = iv_bounds(&tables, &IvOptions::default()).unwrap();
        let monotone = iv_bounds(
            &tables,
            &IvOptions {
                no_defiers: true,
                ..IvOptions::default()
            },
        )
        .unwrap();
        assert_eq!(
            got.instrumental_inequalities, case.instrumental,
            "{}",
            case.name
        );
        assert_eq!(
            got.monotonicity_inequalities, case.monotonicity,
            "{}",
            case.name
        );
        assert_eq!(got.natural, monotone.natural, "{}", case.name);
        for (what, g, want, se) in [
            ("natural", got.natural, case.natural, case.natural_se),
            ("sharp", got.sharp, case.sharp, case.sharp_se),
            ("monotone", monotone.sharp, case.monotone, case.monotone_se),
        ] {
            let w = compare(&format!("{} {what}", case.name), g.as_ref(), want, se);
            worst = [worst[0].max(w[0]), worst[1].max(w[1])];
        }
    }
    println!(
        "worst end {:.3}, worst standard error {:.3} of the tolerance",
        worst[0], worst[1]
    );
}
