//! The bits of the attributable fraction function of a Cox model on seeded
//! data, as an FNV-1a digest of the `to_bits` of each output with its length.
//! To record again, run with `GOLDEN_RECORD=1 -- --nocapture` and paste the
//! lines.
//!
//! The bits depend on the platform's `ln` and `exp`, so the test asserts the
//! recorded values only on the target it was recorded on, aarch64 macOS.
//! Thread-count independence is checked everywhere by `threads_af`. Elsewhere
//! it computes the hashes and, when `EPISTAT_HASH_OUT` is set, appends them to
//! that file.

use crate::common::fit;
use epistat_core::StandardErrors;
use epistat_glm::attributable::IntervalScale;
use epistat_kernels::math;
use epistat_linalg::Mat;
use epistat_rng::Stream;
use epistat_survival::CoxTies;
use epistat_survival::Seed;
use epistat_survival::engine::SurvData;
use epistat_survival::engine::standardise::StandardiseOptions;
use epistat_survival::engine::standardise::af_from_standardised;
use epistat_survival::standardise::{Counterfactual, ExposureLevel};
use epistat_testkit::{Fingerprint, absent_all};

/// `(name, length, digest)` of each recorded field.
const EXPECTED: &[(&str, usize, u64)] = &[
    ("identity/af", 4, 0x6830_54a2_c06b_c571),
    ("identity/se", 4, 0x931a_d6bb_02b9_6a65),
    ("identity/lower", 4, 0xf9d9_9ae7_a691_d10e),
    ("identity/upper", 4, 0x5073_095c_b023_643d),
    ("identity/ratio", 4, 0x4b84_1c79_221e_506a),
    ("log/af", 4, 0x6830_54a2_c06b_c571),
    ("log/se", 4, 0x931a_d6bb_02b9_6a65),
    ("log/lower", 4, 0x6276_9d75_3715_ecbf),
    ("log/upper", 4, 0x051d_8e58_b2a7_255c),
    ("log/ratio", 4, 0x4b84_1c79_221e_506a),
];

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
    if !epistat_testkit::RECORDED_PLATFORM {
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

#[test]
fn attributable_fraction_bits_are_recorded() {
    let mut rng = Stream::seeded(Seed(67));
    let n = 500_usize;
    let z: Vec<f64> = (0..n)
        .map(|_| {
            let (a, b) = (rng.uniform(), rng.uniform());
            (-2.0 * math::ln(a)).sqrt() * (std::f64::consts::TAU * b).cos()
        })
        .collect();
    let e: Vec<f64> = (0..n)
        .map(|i| f64::from(u8::from(rng.uniform() < math::expit(0.4 * z[i]))))
        .collect();
    let time: Vec<f64> = (0..n)
        .map(|i| {
            (rng.exp1() / (0.1 * math::exp(0.6 * e[i] + 0.4 * z[i])))
                .min(30.0 * rng.uniform() + 3.0)
        })
        .collect();
    let status: Vec<i32> = (0..n).map(|_| i32::from(rng.uniform() < 0.7)).collect();
    let x = Mat::from_fn(n, 3, |i, j| [e[i], z[i], e[i] * z[i]][j]);
    let x0 = Mat::from_fn(n, 3, |i, j| if j == 1 { x[(i, j)] } else { 0.0 });
    let data = SurvData::builder(&time, &status).build().unwrap();
    let options = crate::common::cox().ties(CoxTies::Breslow);
    let model = fit(&data, x.as_ref(), &options).unwrap();
    let times = [1.0, 2.0, 4.0, 8.0];
    let s = epistat_survival::engine::standardise::cox(
        &data,
        x.as_ref(),
        &model,
        &options,
        &[
            ExposureLevel::single(Counterfactual::Design(x0.as_ref())),
            ExposureLevel::single(Counterfactual::Columns(&[])),
        ],
        &times,
        &StandardiseOptions {
            se: StandardErrors::Compute,
            ..StandardiseOptions::default()
        },
    )
    .unwrap();
    for (name, scale) in [
        ("identity", IntervalScale::Identity),
        ("log", IntervalScale::LogComplement),
    ] {
        let c = af_from_standardised(&s, &times, 0, 1, epistat_survival::Level::default(), scale)
            .unwrap();
        for (field, v) in [
            ("af", &c.af()),
            ("se", &c.se()),
            ("lower", &c.lower()),
            ("upper", &c.upper()),
            ("ratio", &c.ratio()),
        ] {
            check(&format!("{name}/{field}"), &absent_all(v));
        }
    }
}
