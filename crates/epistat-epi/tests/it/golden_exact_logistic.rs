//! The bits of exact conditional logistic regression on the data sets of its
//! R reference. The recorded values are an FNV-1a digest of the `to_bits` of
//! each output, with its length, and they must not change. To record again,
//! run with `GOLDEN_RECORD=1 -- --nocapture` and paste the lines.
//!
//! The bits depend on the platform's `ln` and `exp`, so the test asserts the
//! recorded values only on aarch64 macOS, where they are recorded; until they
//! are, `EXPECTED` is empty and nothing is asserted. Elsewhere it computes
//! the hashes and, when `EPISTAT_HASH_OUT` is set, appends them to that file.
//! The method uses no threads and no draws.

use epistat_epi::engine::ExactData;
use epistat_epi::exact_logistic::ExactLogistic;
use epistat_testkit::{Fingerprint, load_json};
use serde::Deserialize;

/// `(name, length, digest)` of each recorded output.
const EXPECTED: &[(&str, usize, u64)] = &[("exact_logistic", 193, 0xc295_bc3d_041e_24a7)];

#[derive(Deserialize)]
struct Reference {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    data: Data,
}

#[derive(Deserialize)]
struct Data {
    events: Vec<f64>,
    trials: Vec<f64>,
    terms: Vec<Vec<f64>>,
    nuisance: Vec<Vec<f64>>,
    strata: Vec<u32>,
}

#[test]
fn bits_are_unchanged() {
    let reference: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/exact_logistic.json"
    ));
    let mut v = Vec::new();
    for case in &reference.cases {
        let d = &case.data;
        let names: Vec<String> = (0..d.terms.len() + d.nuisance.len())
            .map(|k| format!("x{k}"))
            .collect();
        let mut data = ExactData::new(&d.events)
            .trials(&d.trials)
            .strata(&d.strata);
        for (name, values) in names.iter().zip(d.terms.iter().chain(&d.nuisance)) {
            data = if data.terms().len() < d.terms.len() {
                data.term(name, values)
            } else {
                data.nuisance(name, values)
            };
        }
        let fit = ExactLogistic::default().fit_data(&data).unwrap();
        for term in fit.terms() {
            let interval = term.estimate().and_then(|e| e.interval);
            v.extend([
                term.estimate().map_or(f64::NAN, |e| e.estimate),
                interval.and_then(|i| i.lower).unwrap_or(f64::NAN),
                interval.and_then(|i| i.upper).unwrap_or(f64::NAN),
                term.median_unbiased().unwrap_or(f64::NAN),
                term.sufficient().p_value().unwrap_or(f64::NAN),
                term.probability().p_value().unwrap_or(f64::NAN),
                term.score().statistic().unwrap_or(f64::NAN),
                term.score().p_value().unwrap_or(f64::NAN),
            ]);
        }
        if let Some(joint) = fit.joint() {
            v.extend([
                joint.score().statistic().unwrap_or(f64::NAN),
                joint.score().p_value().unwrap_or(f64::NAN),
                joint.probability().p_value().unwrap_or(f64::NAN),
            ]);
        }
    }
    let digest = Fingerprint::new().u64(v.len() as u64).f64s(&v).finish();
    let got = [("exact_logistic", v.len(), digest)];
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
