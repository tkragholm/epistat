//! The bits of the one-step correction and of a simulation study's summary
//! on seeded values, as an FNV-1a digest of the `to_bits` of each output
//! with its length. To record, run on aarch64 macOS with `GOLDEN_RECORD=1 --
//! --nocapture` and paste the lines.
//!
//! The coverage goes through the normal quantile, so the test asserts the
//! recorded values only on the target they were recorded on, aarch64 macOS,
//! and only once they are recorded; until then `EXPECTED` is empty and
//! nothing is asserted. Elsewhere it computes the hashes and, when
//! `EPISTAT_HASH_OUT` is set, appends them to that file. The methods use no
//! threads.

use epistat_core::Level;
use epistat_inference::one_step::one_step;
use epistat_inference::simulation::{Measure, summarise};
use epistat_inference::{ClusterRule, Clusters, Influence, InfluenceScale, Keys};
use epistat_testkit::{Fingerprint, SplitMix64};

/// `(name, length, digest)` of each recorded output.
const EXPECTED: &[(&str, usize, u64)] = &[
    ("one_step", 3, 0xf8c9_5499_65e4_dfb4),
    ("simulation", 12, 0x0322_7392_94a6_8793),
];

fn outputs() -> Vec<(String, Vec<f64>)> {
    let mut rng = SplitMix64::new(20_261_205);
    let d: Vec<f64> = (0..250).map(|_| rng.uniform(-2.0, 2.5)).collect();
    let influence = Influence::from_values(
        d,
        Keys::Rows((0..250).collect()),
        1,
        InfluenceScale::PerUnit,
        ClusterRule::SmallSample,
    )
    .unwrap();
    let groups: Vec<u32> = (0..250).map(|i| i / 5).collect();
    let clusters = Clusters::per_row(&groups).unwrap();
    let corrected = one_step(&[0.4], &influence, Some(&clusters)).unwrap();
    let mut out = vec![(
        "one_step".to_string(),
        vec![
            corrected.estimate[0],
            corrected.correction[0],
            corrected.standard_errors()[0].unwrap(),
        ],
    )];
    let estimates: Vec<f64> = (0..500).map(|_| 1.0 + rng.uniform(-0.4, 0.45)).collect();
    let errors: Vec<f64> = (0..500).map(|_| rng.uniform(0.15, 0.3)).collect();
    let summary = summarise(&estimates, &errors, &[1.0], Level::P90).unwrap();
    let mut values = vec![];
    for m in [
        summary.mean,
        summary.bias,
        summary.empirical_se,
        summary.model_se,
        summary.relative_error,
        summary.coverage,
    ] {
        let Measure { value, mcse } = m;
        values.extend([value.unwrap(), mcse.unwrap()]);
    }
    out.push(("simulation".to_string(), values));
    out
}

#[test]
fn summaries_keep_their_bits() {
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
