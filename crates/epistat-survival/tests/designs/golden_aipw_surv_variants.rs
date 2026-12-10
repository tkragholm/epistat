//! The bits of the weighting estimator's risk with the propensity and censoring
//! models estimated, and of the restricted means of the standardised and
//! augmented curves, on the simulated cohort of `golden_aipw_surv`.
//!
//! The recorded values are an FNV-1a digest of the `to_bits` of each output, with
//! its length, and they must not change. To record again, run with
//! `GOLDEN_RECORD=1 -- --nocapture` and paste the lines.
//!
//! The bits depend on the platform's `ln` and `exp`, so the test asserts the
//! recorded values only on aarch64 macOS, where they are recorded; until they
//! are, `EXPECTED` is empty and nothing is asserted. Thread-count
//! independence is checked everywhere by `threads_aipw_surv`. Elsewhere it
//! computes the hashes and, when `EPISTAT_HASH_OUT` is set, appends them to
//! that file.

use crate::aipw_surv_sim;

use epistat_survival::aipw::{AipwEstimator, Nuisance};
use epistat_testkit::Fingerprint;

/// `(name, length, digest)` of each recorded output.
const EXPECTED: &[(&str, usize, u64)] = &[
    ("rmst direct and aiptw", 12, 0x4ce7_c4b9_91cf_bed9),
    ("iptw km estimated", 7224, 0xb470_01bf_4793_1263),
    ("iptw cox estimated", 7224, 0x3bd0_87bf_4591_f234),
];

fn outputs() -> Vec<(String, Vec<f64>)> {
    let s = aipw_surv_sim::simulate(1200, 7);
    let mut out = Vec::new();
    out.push((
        "rmst direct and aiptw".to_string(),
        aipw_surv_sim::rmst(&s, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 5.5),
    ));
    for (label, km) in [("km", true), ("cox", false)] {
        let r = aipw_surv_sim::run_with(
            &s,
            AipwEstimator::Iptw,
            km,
            &[2.0, 5.0, 8.0],
            Nuisance::Estimated,
        );
        out.push((
            format!("iptw {label} estimated"),
            aipw_surv_sim::flatten(&r),
        ));
    }
    out
}

#[test]
fn bits_are_unchanged() {
    let got: Vec<(String, usize, u64)> = outputs()
        .into_iter()
        .map(|(name, v)| {
            let digest = Fingerprint::new().u64(v.len() as u64).f64s(&v).finish();
            (name, v.len(), digest)
        })
        .collect();
    for (name, _, digest) in &got {
        epistat_testkit::hash_out(name, *digest);
    }
    if std::env::var_os("GOLDEN_RECORD").is_some() {
        for (name, len, digest) in &got {
            println!("    (\"{name}\", {len}, {digest:#018x}),");
        }
        return;
    }
    if !epistat_testkit::RECORDED_PLATFORM || EXPECTED.is_empty() {
        return;
    }
    let expected: Vec<(String, usize, u64)> = EXPECTED
        .iter()
        .map(|&(n, l, d)| (n.to_string(), l, d))
        .collect();
    assert_eq!(got, expected);
}
