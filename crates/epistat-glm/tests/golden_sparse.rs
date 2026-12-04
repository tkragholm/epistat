//! The bits of the separation check, the profile likelihood intervals and
//! Firth's penalised logistic regression, on the R reference data of their
//! tests, as an FNV-1a digest of the `to_bits` of each output with its
//! length. To record again, run with `GOLDEN_RECORD=1 -- --nocapture`, paste the
//! lines and mark the portable ones `true`.
//!
//! The separation check uses no `ln` or `exp`, so its digest is the same on
//! every platform and is asserted everywhere. The others depend on the
//! platform's `ln` and `exp` and are asserted only on x86_64 Linux, where
//! they were recorded. Everywhere the hashes are computed and, when
//! `EPISTAT_HASH_OUT` is set, appended to that file.

use epistat_core::CaseWeights;
use epistat_glm::GlmData;
use epistat_glm::separation;
use epistat_linalg::Mat;
use epistat_testkit::{Fingerprint, load_json};
use serde::Deserialize;

/// Whether the platform-dependent digests were recorded on this target.
const RECORDED_HERE: bool = cfg!(all(target_os = "linux", target_arch = "x86_64"));

/// `(name, length, digest, the same on every platform)` of each output.
const EXPECTED: &[(&str, usize, u64, bool)] = &[("separation", 26, 0x6bca_a454_2b3c_a975, true)];

#[track_caller]
fn check(name: &str, values: &[f64]) {
    let got = (values.len(), Fingerprint::new().f64s(values).finish());
    epistat_testkit::hash_out(name, got.1);
    if std::env::var_os("GOLDEN_RECORD").is_some() {
        let hex = format!("{:016x}", got.1);
        let hex: Vec<&str> = (0..4).map(|i| &hex[4 * i..4 * i + 4]).collect();
        println!("    (\"{name}\", {}, 0x{}, false),", got.0, hex.join("_"));
        return;
    }
    let want = EXPECTED
        .iter()
        .find(|entry| entry.0 == name)
        .unwrap_or_else(|| panic!("{name} has no recorded value"));
    if want.3 || RECORDED_HERE {
        assert_eq!(
            got,
            (want.1, want.2),
            "{name}: the bits of the output changed"
        );
    }
}

#[derive(Deserialize)]
struct Separations {
    cases: Vec<SeparationCase>,
}

#[derive(Deserialize)]
struct SeparationCase {
    x: Vec<Vec<f64>>,
    y: Vec<f64>,
    weights: Vec<f64>,
}

#[test]
fn separation_bits_are_recorded() {
    let reference: Separations = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/separation.json"
    ));
    let mut values = Vec::new();
    for case in &reference.cases {
        let x = Mat::from_fn(case.x.len(), case.x[0].len(), |i, j| case.x[i][j]);
        let data = GlmData::builder(x.as_ref(), &case.y)
            .case_weights(CaseWeights::new(&case.weights).unwrap())
            .build()
            .unwrap();
        let got = separation::check(&data).unwrap();
        values.extend(got.direction.iter().map(|d| d.unwrap_or(f64::NAN)));
    }
    check("separation", &values);
}
