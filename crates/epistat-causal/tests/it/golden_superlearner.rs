//! The bits of the super learner and of CV-TMLE on cross-fitted super learner
//! predictions, on the simulated data set of `golden_tmle`.
//!
//! The recorded values are an FNV-1a digest of the `to_bits` of each output, with
//! its length, and they must not change. To record again, run with
//! `GOLDEN_RECORD=1 -- --nocapture` and paste the lines.
//!
//! The bits depend on the platform's `ln` and `exp`, so the test asserts the
//! recorded values only on aarch64 macOS, where they are recorded; until they
//! are, `EXPECTED` is empty and nothing is asserted. Thread-count independence
//! is checked everywhere by `threads_superlearner`. Elsewhere it computes the
//! hashes and, when `EPISTAT_HASH_OUT` is set, appends them to that file.

use crate::sim;
use crate::superlearner_sim;

use epistat_testkit::Fingerprint;

/// `(name, length, digest)` of each recorded output.
const EXPECTED: &[(&str, usize, u64)] = &[
    ("super learner", 18008, 0xfec5_67d4_537e_47ef),
    ("cv-tmle super learner", 27032, 0x973d_76e4_2c95_a69b),
];

#[test]
fn bits_are_unchanged() {
    let s = sim::simulate();
    let outputs = [
        ("super learner", superlearner_sim::super_learner(&s)),
        ("cv-tmle super learner", superlearner_sim::cross_fitted(&s)),
    ];
    let got: Vec<(&str, usize, u64)> = outputs
        .iter()
        .map(|(name, v)| {
            let digest = Fingerprint::new().u64(v.len() as u64).f64s(v).finish();
            (*name, v.len(), digest)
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
