//! The bits of the trimmed mean, the kernel density with each bandwidth rule
//! and the influence of a quantile on a seeded sample, as an FNV-1a digest of
//! the `to_bits` of each output with its length. To record, run on aarch64
//! macOS with `GOLDEN_RECORD=1 -- --nocapture` and paste the lines.
//!
//! The density's bits depend on the platform's `pow` through the
//! bandwidths, so the test asserts the recorded values only on the target
//! they were recorded on, aarch64 macOS, and only once they are recorded; until then
//! `EXPECTED` is empty and nothing is asserted. Elsewhere it computes the
//! hashes and, when `EPISTAT_HASH_OUT` is set, appends them to that file.
//! The methods use no threads.

use epistat_stats::density::{Bandwidth, KernelDensity, quantile_influence};
use epistat_stats::trimmed::trimmed_mean;
use epistat_testkit::{Fingerprint, SplitMix64};

/// `(name, length, digest)` of each recorded output.
const EXPECTED: &[(&str, usize, u64)] = &[
    ("trimmed/0.1", 302, 0x0bd3_2ddd_1ea8_8b9a),
    ("trimmed/0.2", 302, 0xf632_c779_707e_8b9e),
    ("density/nrd0", 41, 0x32c5_cff1_47a1_506a),
    ("density/sj", 41, 0xd982_b094_ce64_73bd),
    ("density/quantile_influence", 303, 0x2a27_4227_872c_9f22),
];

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
    let points: Vec<f64> = (0..40).map(|i| 1.0 + 0.25 * f64::from(i)).collect();
    for (label, rule) in [("nrd0", Bandwidth::Nrd0), ("sj", Bandwidth::SheatherJones)] {
        let density = KernelDensity::new(&x, rule).unwrap();
        let mut values = vec![density.bandwidth()];
        values.extend(density.evaluate(&points));
        out.push((format!("density/{label}"), values));
    }
    let median = quantile_influence(&x, 0.5, Bandwidth::SheatherJones).unwrap();
    let mut values = vec![median.quantile, median.density, median.se];
    values.extend(&median.influence);
    out.push(("density/quantile_influence".to_string(), values));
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
