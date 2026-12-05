//! The bits of the trimmed mean on a seeded sample, as an FNV-1a digest of
//! the `to_bits` of each output with its length. To record, run on aarch64
//! macOS with `GOLDEN_RECORD=1 -- --nocapture` and paste the lines.
//!
//! The test asserts the recorded values only on the target they were
//! recorded on, aarch64 macOS, and only once they are recorded; until then
//! `EXPECTED` is empty and nothing is asserted. Elsewhere it computes the
//! hashes and, when `EPISTAT_HASH_OUT` is set, appends them to that file.
//! The methods use no threads.

use epistat_stats::trimmed::trimmed_mean;
use epistat_testkit::{Fingerprint, SplitMix64};

/// `(name, length, digest)` of each recorded output.
const EXPECTED: &[(&str, usize, u64)] = &[];

fn sample() -> Vec<f64> {
    let mut rng = SplitMix64::new(20_261_205);
    (0..300)
        .map(|_| {
            let u = rng.uniform(0.0, 1.0);
            // A long right tail: the square of a uniform's reciprocal.
            3.0 + rng.uniform(-1.0, 1.0) + 0.05 / (u * u + 0.01)
        })
        .collect()
}

fn outputs() -> Vec<(String, Vec<f64>)> {
    let x = sample();
    let mut out = Vec::new();
    for share in [0.1, 0.2] {
        let t = trimmed_mean(&x, share).unwrap();
        let mut values = vec![t.estimate, t.se.unwrap()];
        values.extend(&t.influence);
        out.push((format!("trimmed/{share}"), values));
    }
    out
}

#[test]
fn location_estimates_keep_their_bits() {
    for (name, values) in outputs() {
        let got = (values.len(), Fingerprint::new().f64s(&values).finish());
        epistat_testkit::hash_out(&name, got.1);
        if std::env::var_os("GOLDEN_RECORD").is_some() {
            let hex = format!("{:016x}", got.1);
            let hex: Vec<&str> = (0..4).map(|i| &hex[4 * i..4 * i + 4]).collect();
            println!("    (\"{name}\", {}, 0x{}),", got.0, hex.join("_"));
            continue;
        }
        if !epistat_testkit::RECORDED_PLATFORM || EXPECTED.is_empty() {
            continue;
        }
        let want = EXPECTED
            .iter()
            .find(|entry| entry.0 == name)
            .unwrap_or_else(|| panic!("{name} has no recorded value"));
        assert_eq!(
            got,
            (want.1, want.2),
            "{name}: the bits of the output changed"
        );
    }
}
