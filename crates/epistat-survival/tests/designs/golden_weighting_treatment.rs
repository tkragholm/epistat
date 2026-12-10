//! The bits of the overlap, matching and optimal-subset weights and of the
//! pooled logistic treatment weights with the Cox fit weighted by them.
//!
//! The recorded values are an FNV-1a digest of the `to_bits` of each output
//! field, with its length, and they must not change. To record again, run with
//! `GOLDEN_RECORD=1 -- --nocapture` and paste the lines.
//!
//! The bits depend on the platform's `ln` and `exp`, so the test asserts the
//! recorded values only on x86_64, where it was recorded. Thread-count
//! independence is checked everywhere by `threads_weighting_treatment`.
//! Elsewhere it computes the hashes and, when `EPISTAT_HASH_OUT` is set,
//! appends them to that file.

use crate::treatment_sim;

use crate::iptw::{self, IptwOptions, OptimalSubset};
use epistat_core::Estimand;
use epistat_core::Probability;
use epistat_core::Stabilisation;
use epistat_linalg::Mat;
use epistat_stats::weighted::ProbabilityBounds;
use epistat_survival::engine;
use epistat_survival::engine::SurvData;
use epistat_survival::engine::weighting::pooled::PooledOptions;
use epistat_survival::engine::weighting::pooled::{PooledEvent, TreatmentHistory};
use epistat_survival::weighting::{OutcomeCensoring, OutcomeWeights, WeightAt};
use epistat_survival::{Cox, Surv};
use epistat_testkit::Fingerprint;

/// `(name, length, digest)` of each recorded field.
const EXPECTED: &[(&str, usize, u64)] = &[
    ("ato/weights", 1500, 0x1c70_956a_fad5_f31a),
    ("ato/propensity", 1500, 0x5c56_e217_49c9_b476),
    ("ato/alpha", 0, 0xa8c7_f832_281a_39c5),
    ("atm/weights", 1500, 0xe53b_7d4b_b5a8_30e5),
    ("atm/propensity", 1500, 0x5c56_e217_49c9_b476),
    ("atm/alpha", 0, 0xa8c7_f832_281a_39c5),
    ("atos/weights", 1500, 0x4177_8e6c_1a91_5052),
    ("atos/propensity", 1500, 0x5c56_e217_49c9_b476),
    ("atos/alpha", 1, 0x5d4b_99e7_723b_2f66),
    ("all/weight", 7718, 0xf176_0fbe_498a_e324),
    ("all/weight_before", 7718, 0xf4bb_4bca_a6cd_9f7b),
    ("all/coefficients", 2, 0x9555_c22a_ee81_ea77),
    ("all/covariance", 4, 0x63be_e328_6039_ca59),
    ("all/robust", 4, 0xb83e_8f3b_8551_7e7e),
    ("all stab trunc/weight", 7718, 0x0edb_fe2f_6c09_d6b8),
    ("all stab trunc/weight_before", 7718, 0x7e29_d419_6416_a2dd),
    ("all stab trunc/coefficients", 2, 0x2627_030f_d731_863d),
    ("all stab trunc/covariance", 4, 0x9956_2ca1_7bd0_9193),
    ("all stab trunc/robust", 4, 0x35c1_8207_97aa_4cc0),
    ("first stab/weight", 7718, 0xefc9_7e90_3f65_5d12),
    ("first stab/weight_before", 7718, 0x0716_a6cc_0268_11e8),
    ("first stab/coefficients", 2, 0x0ebe_1a6e_8337_6255),
    ("first stab/covariance", 4, 0x6eaa_fce6_e90c_4e11),
    ("first stab/robust", 4, 0x0c19_cb43_7404_3f0e),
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
                stabilisation: Stabilisation::None,
                optimal_subset,
                ..Default::default()
            },
        )
        .unwrap();
        out.push((format!("{name}/weights"), w.weights().to_vec()));
        out.push((format!("{name}/propensity"), w.propensity().to_vec()));
        out.push((
            format!("{name}/alpha"),
            w.cutoff().into_iter().collect::<Vec<_>>(),
        ));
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
        .entry(&s.start)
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
        let w = epistat_survival::engine::weighting::pooled::fit(
            &data,
            PooledEvent::Treatment {
                treated: &s.row_treated,
                history,
            },
            s.design.as_ref(),
            stabilise.then(|| numerator.as_ref()),
            &PooledOptions {
                truncation: trunc.map(|(l, u): (f64, f64)| {
                    ProbabilityBounds::new(
                        Probability::new(l).unwrap(),
                        Probability::new(u).unwrap(),
                    )
                    .unwrap()
                }),
            },
        )
        .unwrap();
        out.push((format!("{name}/weight"), w.weight().to_vec()));
        out.push((format!("{name}/weight_before"), w.weight_before().to_vec()));
        let estimated = OutcomeWeights {
            iptw: None,
            subject: None,
            censoring: Some(OutcomeCensoring::Pooled {
                fit: &w,
                at: WeightAt::Stop,
            }),
        };
        let cox =
            engine::weighting::cox::fit(&data, x.as_ref(), &Cox::new(Surv::engine()), &estimated)
                .unwrap();
        out.push((
            format!("{name}/coefficients"),
            cox.estimates()
                .iter()
                .map(|c| c.unwrap())
                .collect::<Vec<_>>(),
        ));
        let dense = |c: &epistat_survival::Covariance| -> Vec<f64> {
            c.as_slice().iter().map(|x| x.unwrap()).collect()
        };
        out.push((format!("{name}/covariance"), dense(cox.covariance())));
        out.push((
            format!("{name}/robust"),
            dense(cox.known_weights_covariance()),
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
