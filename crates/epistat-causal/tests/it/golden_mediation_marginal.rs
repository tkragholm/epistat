//! The bits of the weighting, interventional, efficient and g-formula
//! mediation estimators on a simulated data set with an exposure-induced confounder.
//!
//! The recorded values are an FNV-1a digest of the `to_bits` of each output, with
//! its length, and they must not change. To record again, run with
//! `GOLDEN_RECORD=1 -- --nocapture` and paste the lines.
//!
//! The bits depend on the platform's `ln` and `exp`, so the test asserts the
//! recorded values only on aarch64 macOS, where they are recorded; until they
//! are, `EXPECTED` is empty and nothing is asserted. Thread-count independence
//! is checked everywhere by `threads_mediation_marginal`. Elsewhere it
//! computes the hashes and, when `EPISTAT_HASH_OUT` is set, appends them to
//! that file.

use crate::mediation_sim;

use epistat_testkit::Fingerprint;

/// `(name, length, digest)` of each recorded output.
const EXPECTED: &[(&str, usize, u64)] = &[
    ("mediation_marginal", 220, 0x1e13_e8ab_7647_7999),
    ("mediation_efficient", 88, 0x389c_2b25_f43d_d933),
    ("gformula_mediation", 55, 0xe564_1639_20dd_8ae3),
];

#[test]
fn bits_are_unchanged() {
    let d = mediation_sim::simulate_confounded();
    let digest = |v: &[f64]| Fingerprint::new().u64(v.len() as u64).f64s(v).finish();
    let marginal = mediation_sim::run_marginal(&d);
    let efficient = mediation_sim::run_efficient(&d);
    let gformula = mediation_sim::run_gformula(&d);
    let got = [
        ("mediation_marginal", marginal.len(), digest(&marginal)),
        ("mediation_efficient", efficient.len(), digest(&efficient)),
        ("gformula_mediation", gformula.len(), digest(&gformula)),
    ];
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
    assert_eq!(got.len(), EXPECTED.len());
    for ((name, len, digest), (en, el, ed)) in got.iter().zip(EXPECTED) {
        assert_eq!(name, en);
        assert_eq!(len, el, "{name}: length");
        assert_eq!(digest, ed, "{name}: digest {digest:#018x}");
    }
}
