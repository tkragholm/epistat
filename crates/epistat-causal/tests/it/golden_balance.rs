//! The bits of entropy balancing and CBPS on a simulated data set.
//!
//! The recorded values are an FNV-1a digest of the `to_bits` of each output, with
//! its length, and they must not change. To record again, run with
//! `GOLDEN_RECORD=1 -- --nocapture` and paste the lines.
//!
//! The bits depend on the platform's `ln` and `exp`, so the test asserts the
//! recorded values only on x86_64, where it was recorded. Thread-count
//! independence is checked everywhere by `threads_balance`. Elsewhere it
//! computes the hashes and, when `EPISTAT_HASH_OUT` is set, appends them to
//! that file.

use crate::balance_sim;

use epistat_causal::CaseWeights;
use epistat_causal::Estimand;
use epistat_causal::balancing::{
    Cbps, EntropyBalance, Identification, TwoStepStart, balance_columns,
};
use epistat_causal::engine::{CbpsInput, EntropyInput};
use epistat_testkit::Fingerprint;

/// `(name, length, digest)` of each recorded output.
const EXPECTED: &[(&str, usize, u64)] = &[
    ("entropy att", 12560, 0x96db_9eb7_c710_6cb5),
    ("entropy ate", 12568, 0x646c_4af4_4edc_7faf),
    ("entropy atc", 12560, 0xf111_83de_25a5_7ee6),
    ("cbps ate exact", 15058, 0xea55_466e_6a9d_f04c),
    ("cbps att over", 15058, 0xb1d1_559b_3de3_90c9),
    ("cbps atc over updated", 15058, 0x6214_04fd_fb01_52ae),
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
        let r = EntropyBalance::new(target)
            .fit_data(&EntropyInput {
                treatment: &s.a,
                covariates: cols.as_ref(),
                sample_weight: Some(CaseWeights::new(&s.s).expect("weights")),
                base_weight: Some(&s.q),
            })
            .unwrap();
        let mut v = balance_sim::flatten(r.balance(), &s);
        v.extend(r.multipliers().iter().flatten());
        out.push((format!("entropy {name}"), v));
    }
    for (name, target, identification, start) in [
        (
            "ate exact",
            Estimand::Ate,
            Identification::Exact,
            TwoStepStart::Package,
        ),
        (
            "att over",
            Estimand::Att,
            Identification::Over,
            TwoStepStart::Package,
        ),
        (
            "atc over updated",
            Estimand::Atc,
            Identification::Over,
            TwoStepStart::Updated,
        ),
    ] {
        let r = Cbps::new(target)
            .identification(identification)
            .start(start)
            .fit_data(&CbpsInput {
                treatment: &s.a,
                design: s.x.as_ref(),
                sample_weight: Some(CaseWeights::new(&s.s).expect("weights")),
            })
            .unwrap();
        let mut v = balance_sim::flatten(r.balance(), &s);
        v.extend(r.estimates());
        v.extend(r.propensity());
        v.extend([r.objective().unwrap_or(f64::NAN), r.max_imbalance()]);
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
