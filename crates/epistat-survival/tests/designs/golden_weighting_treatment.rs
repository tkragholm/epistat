//! The bits of the overlap, matching and optimal-subset weights and of the
//! pooled logistic treatment weights with the Cox fit weighted by them.
//!
//! The recorded values are an FNV-1a digest of the `to_bits` of each output
//! field, with its length, and they must not change. To record again, run with
//! `GOLDEN_RECORD=1 -- --nocapture` and paste the lines.
//!
//! The bits depend on the platform's `ln` and `exp`, so the test asserts the
//! recorded values only on aarch64 macOS, where it was recorded. Thread-count
//! independence is checked everywhere by `threads_weighting_treatment`.
//! Elsewhere it computes the hashes and, when `EPISTAT_HASH_OUT` is set,
//! appends them to that file.

use crate::treatment_sim;

use epistat_core::Estimand;
use epistat_linalg::Mat;
use epistat_stats::weighted::ProbabilityBounds;
use epistat_survival::SurvData;
use epistat_survival::cox::CoxOptions;
use epistat_survival::weighting::cox as wcox;
use epistat_survival::weighting::iptw::{self, IptwOptions, OptimalSubset};
use epistat_survival::weighting::pooled::PooledOptions;
use epistat_survival::weighting::pooled::{PooledEvent, TreatmentHistory};
use epistat_survival::weighting::{OutcomeCensoring, OutcomeWeights, WeightAt};
use epistat_testkit::Fingerprint;

/// `(name, length, digest)` of each recorded field.
const EXPECTED: &[(&str, usize, u64)] = &[
    ("ato/weights", 1500, 0x4733_5960_6936_36b6),
    ("ato/propensity", 1500, 0xb644_e40b_50d0_cf50),
    ("ato/alpha", 0, 0xa8c7_f832_281a_39c5),
    ("atm/weights", 1500, 0x70b1_4f4a_8161_67c4),
    ("atm/propensity", 1500, 0xb644_e40b_50d0_cf50),
    ("atm/alpha", 0, 0xa8c7_f832_281a_39c5),
    ("atos/weights", 1500, 0x4446_8e42_6d94_63f8),
    ("atos/propensity", 1500, 0xb644_e40b_50d0_cf50),
    ("atos/alpha", 1, 0x6670_3bf1_9e8d_8bf4),
    ("all/weight", 7718, 0xa13b_1986_c723_ec50),
    ("all/weight_before", 7718, 0x6315_faad_fb49_c385),
    ("all/coefficients", 2, 0xb9b8_afb0_ba96_3675),
    ("all/covariance", 4, 0x791f_95b2_de72_5ec3),
    ("all/robust", 4, 0x1867_789b_db4d_f4e1),
    ("all stab trunc/weight", 7718, 0x7834_3546_37ca_4811),
    ("all stab trunc/weight_before", 7718, 0x67ff_c788_ee60_0659),
    ("all stab trunc/coefficients", 2, 0x46cb_78dd_48b3_2c83),
    ("all stab trunc/covariance", 4, 0xf78b_1617_ba22_8c75),
    ("all stab trunc/robust", 4, 0x1564_08c6_d8b1_4827),
    ("first stab/weight", 7718, 0x894f_b93e_f9d3_ac2c),
    ("first stab/weight_before", 7718, 0x7972_53de_fa34_0d14),
    ("first stab/coefficients", 2, 0xacee_631b_7cd7_a3d1),
    ("first stab/covariance", 4, 0x957e_253a_83e5_5066),
    ("first stab/robust", 4, 0xfed8_a9d2_75ed_2097),
];

fn fields() -> Vec<(String, Vec<f64>)> {
    let s = treatment_sim::simulate();
    let mut out = Vec::new();
    for (name, estimand, optimal_subset) in [
        ("ato", Estimand::Ato, None),
        ("atm", Estimand::Atm, None),
        ("atos", Estimand::Ate, Some(OptimalSubset::Crump)),
    ] {
        let w = iptw::fit(
            &s.treat,
            s.z.as_ref(),
            &IptwOptions {
                estimand,
                stabilise: false,
                optimal_subset,
                ..Default::default()
            },
        )
        .unwrap();
        out.push((format!("{name}/weights"), w.weights.clone()));
        out.push((format!("{name}/propensity"), w.propensity.clone()));
        out.push((format!("{name}/alpha"), w.cutoff.into_iter().collect()));
    }
    let rows = s.stop.len();
    let x = Mat::from_fn(rows, 2, |i, j| {
        if j == 0 {
            f64::from(u8::from(s.row_treated[i]))
        } else {
            s.design[(i, 1)]
        }
    });
    let data = SurvData::builder(&s.stop, &s.status)
        .start(&s.start)
        .id(&s.id)
        .build()
        .unwrap();
    let numerator = Mat::from_fn(rows, 2, |i, j| s.design[(i, 3 * j)]);
    for (name, history, stabilise, trunc) in [
        ("all", TreatmentHistory::All, false, None),
        (
            "all stab trunc",
            TreatmentHistory::All,
            true,
            Some((0.02, 0.98)),
        ),
        ("first stab", TreatmentHistory::First, true, None),
    ] {
        let w = epistat_survival::weighting::pooled::fit(
            &data,
            PooledEvent::Treatment {
                treated: &s.row_treated,
                history,
            },
            s.design.as_ref(),
            stabilise.then(|| numerator.as_ref()),
            &PooledOptions {
                truncation: trunc.map(|(l, u): (f64, f64)| ProbabilityBounds::new(l, u).unwrap()),
                ..Default::default()
            },
        )
        .unwrap();
        out.push((format!("{name}/weight"), w.weight.clone()));
        out.push((format!("{name}/weight_before"), w.weight_before.clone()));
        let estimated = OutcomeWeights {
            iptw: None,
            subject: None,
            censoring: Some(OutcomeCensoring::Pooled {
                fit: &w,
                at: WeightAt::Stop,
            }),
        };
        let cox = wcox::fit(&data, x.as_ref(), &CoxOptions::default(), &estimated).unwrap();
        out.push((
            format!("{name}/coefficients"),
            cox.coefficients.iter().map(|c| c.unwrap()).collect(),
        ));
        let dense = |c: &epistat_survival::Covariance| -> Vec<f64> {
            c.as_slice().iter().map(|x| x.unwrap()).collect()
        };
        out.push((format!("{name}/covariance"), dense(&cox.covariance)));
        out.push((
            format!("{name}/robust"),
            dense(&cox.known_weights_covariance),
        ));
    }
    out
}

#[test]
fn bits_are_unchanged() {
    let got: Vec<(String, usize, u64)> = fields()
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
