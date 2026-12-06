//! The bits of the generalised propensity score weights, the weights for
//! missing covariates and g-estimation, with each blip scale, on a
//! simulated data set.
//!
//! The recorded values are an FNV-1a digest of the `to_bits` of each output,
//! with its length, and they must not change. To record again, run with
//! `GOLDEN_RECORD=1 -- --nocapture` and paste the lines.
//!
//! The bits depend on the platform's `ln` and `exp`, so the test asserts the
//! recorded values only on aarch64 macOS, where they are recorded; until they
//! are, `EXPECTED` is empty and nothing is asserted. Thread-count independence
//! is checked everywhere by `threads_weighting`. Elsewhere it computes the
//! hashes and, when `EPISTAT_HASH_OUT` is set, appends them to that file.

use crate::balance_sim;
use crate::weighting_run;

use epistat_testkit::Fingerprint;

/// `(name, length, digest)` of each recorded output.
const EXPECTED: &[(&str, usize, u64)] = &[
    ("gps", 6030, 0x0de1_942f_8960_4117),
    ("missing", 6048, 0x3d47_6c3b_717a_ae25),
    ("snm", 76, 0x3a63_5304_405d_005d),
    ("snm_scale", 116, 0xbabf_282f_6af4_41b1),
];

#[test]
fn bits_are_unchanged() {
    let s = balance_sim::simulate(3000);
    let got: Vec<(&str, usize, u64)> = [
        ("gps", weighting_run::gps(&s)),
        ("missing", weighting_run::missing(&s)),
        ("snm", weighting_run::snm(&s)),
        ("snm_scale", weighting_run::snm_scale(&s)),
    ]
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
    assert_eq!(got.len(), EXPECTED.len());
    for ((name, len, digest), (en, el, ed)) in got.iter().zip(EXPECTED) {
        assert_eq!(name, en);
        assert_eq!(len, el, "{name}: length");
        assert_eq!(digest, ed, "{name}: digest {digest:#018x}");
    }
}
