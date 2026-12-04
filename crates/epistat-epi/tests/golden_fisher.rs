//! The bits of Fisher's exact test on the tables of its R reference, as an
//! FNV-1a digest of the `to_bits` of each output with its length. To record
//! again, run with `GOLDEN_RECORD=1 -- --nocapture` and paste the lines.
//!
//! The bits depend on the platform's `ln` and `exp`, so the test asserts the
//! recorded values only on x86_64 Linux, where they were recorded.
//! Everywhere it computes the hashes and, when `EPISTAT_HASH_OUT` is set,
//! appends them to that file.

use epistat_epi::Counts2x2;
use epistat_epi::fisher::{FisherOptions, fisher_test};
use epistat_testkit::{Fingerprint, load_json};
use serde::Deserialize;

/// Whether the digests were recorded on this target.
const RECORDED_HERE: bool = cfg!(all(target_os = "linux", target_arch = "x86_64"));

/// `(name, length, digest)` of each recorded output.
const EXPECTED: &[(&str, usize, u64)] = &[("fisher", 3932, 0xdc9e_2c38_9549_d8d3)];

#[track_caller]
fn check(name: &str, values: &[f64]) {
    let got = (values.len(), Fingerprint::new().f64s(values).finish());
    epistat_testkit::hash_out(name, got.1);
    if std::env::var_os("GOLDEN_RECORD").is_some() {
        let hex = format!("{:016x}", got.1);
        let hex: Vec<&str> = (0..4).map(|i| &hex[4 * i..4 * i + 4]).collect();
        println!("    (\"{name}\", {}, 0x{}),", got.0, hex.join("_"));
        return;
    }
    if !RECORDED_HERE {
        return;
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

#[derive(Deserialize)]
struct Reference {
    tables: Vec<Table>,
}

#[derive(Deserialize)]
struct Table {
    cells: [f64; 4],
}

#[test]
fn fisher_bits_are_recorded() {
    let reference: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/fisher.json"
    ));
    let mut values = Vec::new();
    for t in &reference.tables {
        let table = Counts2x2 {
            exposed_cases: t.cells[0],
            exposed_noncases: t.cells[1],
            unexposed_cases: t.cells[2],
            unexposed_noncases: t.cells[3],
        };
        let got = fisher_test(&table, &FisherOptions::default()).unwrap();
        values.extend([
            got.p_value,
            got.odds_ratio.unwrap_or(f64::NAN),
            got.interval.lower.unwrap(),
            got.interval.upper.unwrap(),
        ]);
    }
    check("fisher", &values);
}
