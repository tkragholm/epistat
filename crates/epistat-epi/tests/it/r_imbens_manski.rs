//! The Imbens-Manski interval of `bounds::interval::imbens_manski` against
//! its closed form solved by `uniroot` in R 4.6.1, written by
//! `tests/data/imbens_manski.R`.
//!
//! Tolerance. Both sides solve for the critical value `c` to a bracket of a
//! few `ε`; the rounding of the normal distribution function, of relative
//! size a few `ε`, over its slope at the root, at least `φ(z_{0.995}) =
//! 0.0145`, leaves `c` within about `1e-14` of the root. Times standard
//! errors below 0.05, the limits agree to well under `1e-13`, the tolerance.

use epistat_core::Level;
use epistat_epi::bounds::interval::imbens_manski;
use epistat_epi::bounds::{End, Ends};
use epistat_testkit::load_json;
use serde::Deserialize;

const TOLERANCE: f64 = 1e-13;

#[derive(Deserialize)]
struct Reference {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    lower: f64,
    upper: f64,
    se_lower: f64,
    se_upper: f64,
    level: f64,
    interval: [f64; 2],
}

#[test]
fn imbens_manski_matches_uniroot_in_r() {
    let reference: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/imbens_manski.json"
    ));
    let mut worst = 0.0_f64;
    for case in &reference.cases {
        let level = Level::confidence(case.level).unwrap();
        let got =
            imbens_manski(case.lower, case.upper, case.se_lower, case.se_upper, level).unwrap();
        for (g, w) in [(got.lower, case.interval[0]), (got.upper, case.interval[1])] {
            let g = g.unwrap();
            assert!((g - w).abs() <= TOLERANCE, "{g} against {w}");
            worst = worst.max((g - w).abs() / TOLERANCE);
        }
        let ends = Ends {
            lower: End {
                value: case.lower,
                se: Some(case.se_lower),
            },
            upper: End {
                value: case.upper,
                se: Some(case.se_upper),
            },
        };
        assert_eq!(ends.imbens_manski(level).unwrap(), got);
    }
    println!("worst {worst:.3} of the tolerance");
}

#[test]
fn imbens_manski_needs_standard_errors_and_ordered_ends() {
    use epistat_core::{Classify, Concept};
    let ends = Ends {
        lower: End {
            value: 0.0,
            se: None,
        },
        upper: End {
            value: 0.2,
            se: Some(0.03),
        },
    };
    assert_eq!(
        ends.imbens_manski(Level::P95).unwrap_err().code(),
        Concept::Undefined
    );
    let code = |lower: f64, upper: f64, se: f64, level: Level| {
        imbens_manski(lower, upper, se, 0.01, level)
            .unwrap_err()
            .code()
    };
    assert_eq!(code(0.3, 0.2, 0.01, Level::P95), Concept::Domain);
    assert_eq!(code(0.1, 0.2, -0.01, Level::P95), Concept::Domain);
    assert_eq!(code(f64::NAN, 0.2, 0.01, Level::P95), Concept::NotFinite);
    assert_eq!(
        code(0.1, f64::INFINITY, 0.01, Level::P95),
        Concept::NotFinite
    );
    assert_eq!(code(0.1, 0.2, f64::NAN, Level::P95), Concept::NotFinite);
    assert_eq!(
        code(0.1, 0.2, 0.01, Level::confidence(0.4).unwrap()),
        Concept::Domain
    );
}
