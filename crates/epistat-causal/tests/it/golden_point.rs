//! The bits of the point-treatment estimators on a simulated data set.
//!
//! The recorded values are an FNV-1a digest of the `to_bits` of each output,
//! with its length, and they must not change. To record again, run with
//! `GOLDEN_RECORD=1 -- --nocapture` and paste the lines.
//!
//! The bits depend on the platform's `ln` and `exp`, so the test asserts the
//! recorded values only on x86_64, where they are recorded; until they
//! are, `EXPECTED` is empty and nothing is asserted. Thread-count independence
//! is checked everywhere by `threads_point`. Elsewhere it computes the hashes
//! and, when `EPISTAT_HASH_OUT` is set, appends them to that file.

use crate::point_run;
use crate::sim;

use epistat_testkit::Fingerprint;

/// `(name, length, digest)` of each recorded output.
const EXPECTED: &[(&str, usize, u64)] = &[
    ("gcomputation", 18075, 0xf6c2_6d37_0d59_78bc),
    ("ipw", 60160, 0x2c62_7397_f242_7a4e),
    ("regression_dr", 36154, 0x8b1a_03a9_198f_f5c1),
    ("aipw_trim", 13563, 0x7ea5_b2e4_f81b_8eca),
    ("positivity", 43, 0x24cc_a320_47e5_17ec),
];

#[test]
fn bits_are_unchanged() {
    let s = sim::simulate();
    let got: Vec<(&str, usize, u64)> = [
        ("gcomputation", point_run::gcomputation(&s)),
        ("ipw", point_run::ipw(&s)),
        ("regression_dr", point_run::regression_dr(&s)),
        ("aipw_trim", point_run::aipw_trim(&s)),
        ("positivity", point_run::positivity(&s)),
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
