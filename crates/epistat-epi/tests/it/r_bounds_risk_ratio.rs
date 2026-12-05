//! The risk ratio bounds of `Bounds::risk_ratio` against
//! `tests/data/bounds_risk_ratio.R` (R 4.6.1, `bpbounds` 0.1.8): the
//! smallest and largest `E[Y(1)] / E[Y(0)]` over the vertices of the
//! polytope of response-type shares that reproduce the data, and with an
//! instrument the ratios `bpbounds` reports.
//!
//! Tolerances. `bpbounds` forms its ratios from its own ends, each a sum or
//! difference of a few cell shares, so a ratio agrees to a few roundings:
//! `1e-14` relative. R finds a vertex by solving a square system of at most
//! eight equations in cell shares, with entries 0, 1 and inverse arm shares
//! no larger than 40; the condition numbers stay below `1e3`, so a vertex
//! and the ratio of its two coordinates carry an error of about `1e3 ε`,
//! and the sums over strata a few times that. `VERTEX_TOLERANCE` is `1e-11`
//! relative.

use epistat_epi::bounds::instrument::{IvOptions, iv_bounds};
use epistat_epi::bounds::ratio::RiskRatio;
use epistat_epi::bounds::{Assumptions, BoundsOptions, Monotone, StratumWeights, ate_bounds};
use epistat_testkit::load_json;
use serde::Deserialize;

const CRR_TOLERANCE: f64 = 1e-14;
const VERTEX_TOLERANCE: f64 = 1e-11;

#[derive(Deserialize)]
struct Reference {
    iv: Vec<Iv>,
    ate: Vec<Ate>,
}

#[derive(Deserialize)]
struct Iv {
    name: String,
    natural: Option<[Option<f64>; 2]>,
    sharp: Option<[Option<f64>; 2]>,
    sharp_crr: Option<[Option<f64>; 2]>,
    monotone: Option<[Option<f64>; 2]>,
    monotone_crr: Option<[Option<f64>; 2]>,
}

#[derive(Deserialize)]
struct Ate {
    name: String,
    results: Vec<Expected>,
}

#[derive(Deserialize)]
struct Expected {
    response: String,
    selection: String,
    risk_ratio: Option<[Option<f64>; 2]>,
}

fn reference() -> Reference {
    load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/bounds_risk_ratio.json"
    ))
}

fn direction(name: &str) -> Option<Monotone> {
    match name {
        "none" => None,
        "increasing" => Some(Monotone::Increasing),
        "decreasing" => Some(Monotone::Decreasing),
        other => panic!("unknown direction {other}"),
    }
}

/// The worst relative deviation of `got` from `want`.
fn compare(
    label: &str,
    got: Option<RiskRatio>,
    want: Option<[Option<f64>; 2]>,
    tolerance: f64,
) -> f64 {
    let (Some(got), Some(want)) = (got, want) else {
        assert_eq!(
            got.is_none(),
            want.is_none(),
            "{label}: {got:?} against {want:?}"
        );
        return 0.0;
    };
    let mut worst = 0.0_f64;
    for (what, g, w) in [
        ("lower", Some(got.lower), want[0]),
        ("upper", got.upper, want[1]),
    ] {
        match (g, w) {
            (Some(g), Some(w)) => {
                let d = (g - w).abs() / w.abs().max(f64::MIN_POSITIVE);
                assert!(d <= tolerance, "{label} {what}: {g} against {w}");
                worst = worst.max(d);
            }
            (None, None) => {}
            _ => panic!("{label} {what}: {g:?} against {w:?}"),
        }
    }
    worst
}

#[test]
fn ate_risk_ratio_matches_the_vertices_in_r() {
    let mut worst = 0.0_f64;
    let tables = crate::bounds_checks::reference_tables();
    let cases = reference().ate;
    assert_eq!(cases.len(), tables.len());
    for (case, (strata, weights)) in cases.iter().zip(&tables) {
        let weights = weights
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
            let got = ate_bounds(strata, &options)
                .unwrap()
                .and_then(|b| b.bounds.risk_ratio);
            let d = compare(&label, got, expected.risk_ratio, VERTEX_TOLERANCE);
            worst = worst.max(d);
        }
    }
    println!("worst relative deviation {worst:.1e}");
}

#[test]
fn iv_risk_ratio_matches_bpbounds_and_the_vertices_in_r() {
    let mut worst = [0.0_f64; 2];
    for (case, tables) in reference().iv.iter().zip(crate::r_bounds_iv::cases()) {
        assert_eq!(case.name, tables.name);
        let tables = tables.tables();
        let got = iv_bounds(&tables, &IvOptions::default()).unwrap();
        let monotone = iv_bounds(
            &tables,
            &IvOptions {
                no_defiers: true,
                ..IvOptions::default()
            },
        )
        .unwrap();
        let ratio = |b: Option<epistat_epi::bounds::Bounds>| b.and_then(|b| b.risk_ratio);
        for (what, g, want, crr) in [
            ("natural", ratio(got.natural), case.natural, None),
            ("sharp", ratio(got.sharp), case.sharp, Some(case.sharp_crr)),
            (
                "monotone",
                ratio(monotone.sharp),
                case.monotone,
                Some(case.monotone_crr),
            ),
        ] {
            let label = format!("{} {what}", case.name);
            // The natural ratio in R is the ratio of the natural ends, so
            // it is held to the tolerance of a few roundings.
            let tolerance = if crr.is_none() {
                CRR_TOLERANCE
            } else {
                VERTEX_TOLERANCE
            };
            worst[0] = worst[0].max(compare(&label, g, want, tolerance));
            if let Some(crr) = crr {
                let d = compare(&format!("{label} bpbounds"), g, crr, CRR_TOLERANCE);
                worst[1] = worst[1].max(d);
            }
        }
    }
    println!(
        "worst relative deviation from the vertices {:.1e}, from bpbounds {:.1e}",
        worst[0], worst[1]
    );
}
