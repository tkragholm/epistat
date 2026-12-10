//! The coefficients and covariance matrices of the five case-cohort methods on
//! seeded data, as an FNV-1a digest of the `to_bits` of each output with its
//! length. To record again, run with `GOLDEN_RECORD=1 -- --nocapture` and paste
//! the lines.
//!
//! The bits depend on the platform's `ln` and `exp`, so the test asserts the
//! recorded values only on aarch64 macOS, where it was recorded. Elsewhere it
//! computes the hashes and, when `EPISTAT_HASH_OUT` is set, appends them to
//! that file.

#![expect(
    clippy::cast_possible_truncation,
    reason = "the inputs are a few thousand rows, far below the limits of the casts"
)]

use epistat_kernels::math;
use epistat_linalg::Mat;
use epistat_rng::Stream;
use epistat_survival::casecohort::CaseCohortMethod;
use epistat_survival::engine::SurvData;
use epistat_survival::{CaseCohort, Surv};
use epistat_testkit::{Fingerprint, absent};

/// `(name, length, digest)` of each recorded field.
const EXPECTED: &[(&str, usize, u64)] = &[
    ("prentice/coefficients", 2, 0x4406_bd2a_df0d_af5a),
    ("prentice/covariance", 4, 0xa0ee_0d27_154f_5400),
    ("prentice/phase2", 4, 0x327c_c061_6611_f10c),
    ("self_prentice/coefficients", 2, 0x1d61_52ba_8664_9d0d),
    ("self_prentice/covariance", 4, 0xfc21_43cd_906b_58a0),
    ("self_prentice/phase2", 4, 0x7459_e33e_161e_6a6b),
    ("lin_ying/coefficients", 2, 0xcb00_0cf5_3710_d2c0),
    ("lin_ying/covariance", 4, 0x8dec_f455_3bea_6849),
    ("lin_ying/phase2", 4, 0x32ba_b2d6_565d_650e),
    ("borgan_i/coefficients", 2, 0x0aca_b0ad_c0f3_5225),
    ("borgan_i/covariance", 4, 0x7f5a_684d_d27b_8e91),
    ("borgan_i/phase2", 4, 0x2569_41e2_4a3a_c337),
    ("borgan_i/allocation", 6, 0x2ad4_d8d4_66f0_698f),
    ("borgan_ii/coefficients", 2, 0xb0b8_9a73_cc8c_dac8),
    ("borgan_ii/covariance", 4, 0xa866_ab3d_e6ea_06b9),
    ("borgan_ii/phase2", 4, 0xd941_be55_b9dc_79f8),
    ("borgan_ii/allocation", 6, 0x3a4b_e9bf_2905_8589),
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
    assert_eq!(got, (want.1, want.2), "{name}: the output changed");
}

#[test]
fn case_cohort_outputs_are_recorded() {
    let cohort = 1800_usize;
    let mut rng = Stream::seeded(epistat_core::Seed(78));
    let (mut stop, mut start, mut status, mut sub, mut stratum) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut a, mut b) = (Vec::new(), Vec::new());
    let mut sizes = [0.0_f64; 3];
    for _ in 0..cohort {
        let x1 = rng.normal();
        let x2 = f64::from(u8::from(rng.below(3) == 0));
        let t = (rng.exp1() * math::exp(-0.5 * x1 + 0.3 * x2) * 8.0).ceil() / 10.0 + 0.1;
        let c = (rng.exp1() * 12.0).ceil() / 10.0 + 0.1;
        let s = rng.below(3);
        sizes[s] += 1.0;
        let in_sub = rng.uniform() < 0.25;
        let event = t <= c;
        if event || in_sub {
            stop.push(t.min(c));
            start.push((rng.uniform() * t.min(c) * 8.0).floor() / 10.0 * 0.9);
            status.push(i32::from(event));
            sub.push(in_sub);
            stratum.push(s as u32);
            a.push(x1);
            b.push(x2);
        }
    }
    let rows = stop.len();
    let x = Mat::from_fn(rows, 2, |i, j| if j == 0 { a[i] } else { b[i] });
    let data = SurvData::builder(&stop, &status)
        .entry(&start)
        .build()
        .unwrap();
    for (name, method) in [
        ("prentice", CaseCohortMethod::Prentice),
        ("self_prentice", CaseCohortMethod::SelfPrentice),
        ("lin_ying", CaseCohortMethod::LinYing),
        ("borgan_i", CaseCohortMethod::BorganI),
        ("borgan_ii", CaseCohortMethod::BorganII),
    ] {
        let total = [cohort as f64];
        let stratified = matches!(
            method,
            CaseCohortMethod::BorganI | CaseCohortMethod::BorganII
        );
        let cohort_size: &[f64] = if stratified { &sizes } else { &total };
        let strata = stratified.then_some(stratum.as_slice());
        let model = CaseCohort::new(Surv::engine(), method, cohort_size)
            .fit_data(&data, x.as_ref(), &sub, strata)
            .unwrap();
        let flat = |v: &[Option<f64>]| v.iter().copied().map(absent).collect::<Vec<f64>>();
        check(&format!("{name}/coefficients"), &flat(model.estimates()));
        check(
            &format!("{name}/covariance"),
            &flat(model.covariance().as_slice()),
        );
        check(
            &format!("{name}/phase2"),
            &flat(model.phase_two_covariance().as_slice()),
        );
        if let Some(opt) = &model.optimal_allocation() {
            check(&format!("{name}/allocation"), &flat(opt));
        }
    }
}
