//! The bits of entropy balancing and CBPS on a simulated data set.
//!
//! The recorded values are an FNV-1a digest of the `to_bits` of each output, with
//! its length, and they must not change. To record again, run with
//! `GOLDEN_RECORD=1 -- --nocapture` and paste the lines.
//!
//! The bits depend on the platform's `ln` and `exp`, so the test asserts the
//! recorded values only on aarch64 macOS, where it was recorded. Thread-count
//! independence is checked everywhere by `threads_balance`. Elsewhere it
//! computes the hashes and, when `EPISTAT_HASH_OUT` is set, appends them to
//! that file.

use crate::balance_sim;

use epistat_causal::CaseWeights;
use epistat_causal::Estimand;
use epistat_causal::balancing::{
    CbpsInput, CbpsOptions, EntropyInput, EntropyOptions, Identification, balance_columns, cbps,
    entropy_balance,
};
use epistat_testkit::Fingerprint;

/// `(name, length, digest)` of each recorded output.
const EXPECTED: &[(&str, usize, u64)] = &[
    ("entropy att", 12560, 0x1b2a_acaf_b59b_50e8),
    ("entropy ate", 12568, 0xe165_0c96_6e1e_e013),
    ("entropy atc", 12560, 0x4626_c6e1_eff2_b2de),
    ("cbps ate exact", 15058, 0x9b04_c499_3a71_cae2),
    ("cbps att over", 15058, 0x77a6_0ead_face_7e52),
    ("cbps atc over updated", 15058, 0xe77b_a457_7e2b_3cc1),
];

fn outputs() -> Vec<(String, Vec<f64>)> {
    let s = balance_sim::simulate(2500);
    let cols = balance_columns(s.c.as_ref(), 2, true).unwrap();
    let mut out = Vec::new();
    for (name, target) in [
        ("att", Estimand::Att),
        ("ate", Estimand::Ate),
        ("atc", Estimand::Atc),
    ] {
        let r = entropy_balance(
            &EntropyInput {
                treatment: &s.a,
                covariates: cols.as_ref(),
                sample_weight: Some(CaseWeights::new(&s.s).expect("weights")),
                base_weight: Some(&s.q),
            },
            &EntropyOptions {
                estimand: target,
                ..EntropyOptions::default()
            },
        )
        .unwrap();
        let mut v = balance_sim::flatten(&r.weights, &s);
        v.extend(r.multipliers.iter().flatten());
        out.push((format!("entropy {name}"), v));
    }
    for (name, target, identification, two_step) in [
        ("ate exact", Estimand::Ate, Identification::Exact, true),
        ("att over", Estimand::Att, Identification::Over, true),
        (
            "atc over updated",
            Estimand::Atc,
            Identification::Over,
            false,
        ),
    ] {
        let r = cbps(
            &CbpsInput {
                treatment: &s.a,
                design: s.x.as_ref(),
                sample_weight: Some(CaseWeights::new(&s.s).expect("weights")),
            },
            &CbpsOptions {
                estimand: target,
                identification,
                two_step,
                ..CbpsOptions::default()
            },
        )
        .unwrap();
        let mut v = balance_sim::flatten(&r.weights, &s);
        v.extend(&r.coefficients);
        v.extend(&r.propensity);
        v.extend([r.objective.unwrap_or(f64::NAN), r.max_imbalance]);
        out.push((format!("cbps {name}"), v));
    }
    out
}

#[test]
fn bits_are_unchanged() {
    let got: Vec<(String, usize, u64)> = outputs()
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
    if !epistat_testkit::RECORDED_PLATFORM {
        return;
    }
    assert_eq!(got.len(), EXPECTED.len());
    for ((name, len, digest), (en, el, ed)) in got.iter().zip(EXPECTED) {
        assert_eq!(name, en);
        assert_eq!(len, el, "{name}: length");
        assert_eq!(digest, ed, "{name}: digest {digest:#018x}");
    }
}
