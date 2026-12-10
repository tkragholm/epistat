//! The bits of the t-tests on seeded samples, as an FNV-1a digest of the
//! `to_bits` of each output with its length. To record, run on aarch64 macOS
//! with `GOLDEN_RECORD=1 -- --nocapture` and paste the lines.
//!
//! The bits depend on the platform's `ln`, `exp` and `pow` through the t
//! distribution, so the test asserts the recorded values only on the target
//! they were recorded on, aarch64 macOS, and only once they are recorded;
//! until then `EXPECTED` is empty and nothing is asserted. Elsewhere it
//! computes the hashes and, when `EPISTAT_HASH_OUT` is set, appends them to
//! that file. The tests use no threads.

use epistat_core::Level;
use epistat_stats::engine::ttest::{one_sample, paired, two_sample};
use epistat_stats::ttest::{Alternative, TTest, TTestResult, TTestVariance as Variance};
use epistat_testkit::{Fingerprint, SplitMix64};

/// `(name, length, digest)` of each recorded output.
const EXPECTED: &[(&str, usize, u64)] = &[
    ("ttest/one_sample/two_sided", 7, 0xaa1d_4f27_bef2_d95c),
    ("ttest/paired/two_sided", 7, 0x4253_184a_f797_1c1c),
    ("ttest/welch/two_sided", 9, 0x958c_ec4f_70ba_9e31),
    ("ttest/pooled/two_sided", 9, 0xd8d1_66f6_cd57_f445),
    ("ttest/one_sample/less", 7, 0x6744_e47f_5bf8_bdcf),
    ("ttest/paired/less", 7, 0xc5a4_f398_da62_b85f),
    ("ttest/welch/less", 9, 0x338f_1570_dd68_f1fd),
    ("ttest/pooled/less", 9, 0x4917_5c60_d48e_445f),
    ("ttest/one_sample/greater", 7, 0x65b1_7be9_a222_ca4a),
    ("ttest/paired/greater", 7, 0xc782_a996_899d_0e62),
    ("ttest/welch/greater", 9, 0x085d_470f_0802_01bc),
    ("ttest/pooled/greater", 9, 0xfd40_f319_47f1_166c),
];

fn values(t: &TTestResult) -> Vec<f64> {
    let e = t.estimate();
    let interval = e.interval.unwrap();
    let mut v = vec![
        e.estimate,
        e.se.unwrap_or(f64::NAN),
        interval.lower.unwrap_or(f64::NEG_INFINITY),
        interval.upper.unwrap_or(f64::INFINITY),
        t.test().statistic().unwrap_or(f64::NAN),
        t.test().df().unwrap_or(f64::NAN),
        t.test().p_value().unwrap_or(f64::NAN),
    ];
    if let Some((mx, my)) = t.means() {
        v.extend([mx, my]);
    }
    v
}

fn outputs() -> Vec<(String, Vec<f64>)> {
    let mut rng = SplitMix64::new(20_261_209);
    let mut sample = |n: usize, mean: f64, sd: f64| -> Vec<f64> {
        (0..n).map(|_| mean + sd * rng.uniform(-1.7, 1.7)).collect()
    };
    let x = sample(400, 5.0, 1.3);
    let y = sample(250, 4.7, 2.2);
    let z: Vec<f64> = x.iter().map(|v| v - 0.1).collect();
    let noise = sample(400, 0.0, 0.5);
    let after: Vec<f64> = z.iter().zip(&noise).map(|(a, b)| a + b).collect();
    let mut out = Vec::new();
    for (label, alternative) in [
        ("two_sided", Alternative::TwoSided),
        ("less", Alternative::Less),
        ("greater", Alternative::Greater),
    ] {
        let options = TTest::new()
            .mu(0.1)
            .alternative(alternative)
            .level(Level::P90);
        out.push((
            format!("ttest/one_sample/{label}"),
            values(&one_sample(&options, &x).unwrap()),
        ));
        out.push((
            format!("ttest/paired/{label}"),
            values(&paired(&options, &x, &after).unwrap()),
        ));
        for (name, variance) in [("welch", Variance::Welch), ("pooled", Variance::Pooled)] {
            out.push((
                format!("ttest/{name}/{label}"),
                values(&two_sample(&options.clone().variance(variance), &x, &y).unwrap()),
            ));
        }
    }
    out
}

#[test]
fn t_tests_keep_their_bits() {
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
