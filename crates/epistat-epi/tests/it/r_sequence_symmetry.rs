//! Prescription sequence symmetry analysis against the method written out in
//! base R (`tests/data/sequence_symmetry.R`): four analyses of two simulated
//! populations, with windows from 30 to 365 days and levels 0.9 to 0.99.
//!
//! Tolerances. The counts are integers and agree exactly. `P_a` and the
//! null-effect ratio are one division of two integer sums below 2^53 on both
//! sides, so they agree bit for bit. The limits are Clopper-Pearson limits
//! from beta quantiles, which agree with `qbeta` to `1e-11` for shapes up to
//! 1000, and `p / (1 - p)` multiplies the relative error by `1 / (1 - p)`,
//! below 100 here, so the bound is `1e-9` relative, as in
//! `r_rate_ratio_exact.rs`; dividing by the null-effect ratio adds one
//! rounding. The JSON holds 15 significant digits, so the estimates are
//! compared to `1e-14` relative. The p-values are sums of binomial point probabilities, each
//! accurate to `1e-14`, with the same rule for outcomes as likely as the
//! observed one as `binom.test`, so the bound is `1e-11` relative. The test
//! prints the largest deviation in units of its bound.
//!
//! The test also hashes a few outputs with `Fingerprint`. The hash is asserted
//! only on aarch64 macOS, where it is recorded; until it is, `EXPECTED` is
//! empty and nothing is asserted. Everywhere it is appended to the file named
//! by `EPISTAT_HASH_OUT` when that is set.

use epistat_core::Level;
use epistat_epi::sequence_symmetry::{Design, sequence_symmetry};
use epistat_testkit::{Fingerprint, load_json};
use serde::Deserialize;

/// The recorded hash of the outputs.
const EXPECTED: &[u64] = &[0x507e_4a61_d5ad_ed55];

#[derive(Deserialize)]
struct Population {
    index: Vec<Option<i64>>,
    marker: Vec<Option<i64>>,
}

#[derive(Deserialize)]
struct Case {
    population: usize,
    first: i64,
    last: i64,
    window: i64,
    level: f64,
    index_first: u64,
    marker_first: u64,
    same_day: u64,
    outside_window: u64,
    crude: f64,
    crude_lower: f64,
    crude_upper: f64,
    crude_p: f64,
    num: f64,
    den: f64,
    adjusted: f64,
    adjusted_lower: f64,
    adjusted_upper: f64,
    adjusted_p: f64,
}

#[derive(Deserialize)]
struct Reference {
    populations: Vec<Population>,
    cases: Vec<Case>,
}

/// Checks `got` against `want` and returns the deviation in units of the
/// bound.
fn close(got: f64, want: f64, bound: f64, what: &str) -> f64 {
    let units = (got - want).abs() / (bound * want.abs());
    assert!(units <= 1.0, "{what}: {got} against {want}");
    units
}

#[test]
fn agrees_with_the_method_in_base_r() {
    let r: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/sequence_symmetry.json"
    ));
    let mut fp = Fingerprint::new();
    let mut worst: f64 = 0.0;
    for case in &r.cases {
        let pop = &r.populations[case.population];
        let design = Design {
            first_day: case.first,
            last_day: case.last,
            window: case.window,
        };
        let level = Level::confidence(case.level).unwrap();
        let s = sequence_symmetry(&pop.index, &pop.marker, &design, level).unwrap();
        assert_eq!(
            (s.index_first, s.marker_first, s.same_day, s.outside_window),
            (
                case.index_first,
                case.marker_first,
                case.same_day,
                case.outside_window
            )
        );
        // The JSON holds 15 digits, so the ratios are formed from R's exact
        // integer sums.
        let (num, den) = (case.num, case.den);
        assert_eq!(s.probability_after, Some(num / den));
        assert_eq!(s.null_effect, Some(num / (den - num)));
        let crude = s.crude.unwrap();
        worst = worst.max(close(crude.estimate, case.crude, 1e-14, "crude"));
        worst = worst.max(close(
            crude.lower().unwrap(),
            case.crude_lower,
            1e-9,
            "crude lower",
        ));
        worst = worst.max(close(
            crude.upper().unwrap(),
            case.crude_upper,
            1e-9,
            "crude upper",
        ));
        worst = worst.max(close(
            crude.p_value.unwrap(),
            case.crude_p,
            1e-11,
            "crude p",
        ));
        let adjusted = s.adjusted.unwrap();
        worst = worst.max(close(adjusted.estimate, case.adjusted, 1e-14, "adjusted"));
        worst = worst.max(close(
            adjusted.lower().unwrap(),
            case.adjusted_lower,
            1e-9,
            "adjusted lower",
        ));
        worst = worst.max(close(
            adjusted.upper().unwrap(),
            case.adjusted_upper,
            1e-9,
            "adjusted upper",
        ));
        worst = worst.max(close(
            adjusted.p_value.unwrap(),
            case.adjusted_p,
            1e-11,
            "adjusted p",
        ));
        fp = fp
            .u64(s.index_first)
            .u64(s.marker_first)
            .f64(s.null_effect.unwrap())
            .f64(adjusted.estimate);
    }
    println!("largest deviation {worst:.2e} of its bound");
    let hash = fp.finish();
    epistat_testkit::hash_out("sequence_symmetry", hash);
    if epistat_testkit::RECORDED_PLATFORM && !EXPECTED.is_empty() {
        assert_eq!(hash, EXPECTED[0], "golden hash {hash:#018x}");
    }
}
