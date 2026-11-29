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

use epistat_linalg::Mat;
use epistat_rng::Stream;
use epistat_survival::SurvData;
use epistat_survival::casecohort::{CaseCohortMethod, CaseCohortOptions, fit};
use epistat_testkit::{Fingerprint, absent};

/// `(name, length, digest)` of each recorded field.
const EXPECTED: &[(&str, usize, u64)] = &[
    ("prentice/coefficients", 2, 0x7420_46f2_ae4e_ef38),
    ("prentice/covariance", 4, 0x42d1_dbf0_bac9_7703),
    ("prentice/phase2", 4, 0x5ae6_9b44_6643_c103),
    ("self_prentice/coefficients", 2, 0xd566_ff07_d363_c95b),
    ("self_prentice/covariance", 4, 0x3ace_b82d_75d5_1053),
    ("self_prentice/phase2", 4, 0x2b8f_b38b_41f8_bc85),
    ("lin_ying/coefficients", 2, 0x1c2d_f440_c300_94eb),
    ("lin_ying/covariance", 4, 0x1867_9dbd_12e4_f5ab),
    ("lin_ying/phase2", 4, 0x46d8_b61b_85b5_37ce),
    ("borgan_i/coefficients", 2, 0xcde7_f921_09b9_ba2f),
    ("borgan_i/covariance", 4, 0xca56_b30c_1099_2464),
    ("borgan_i/phase2", 4, 0xe4f6_b234_b602_3b54),
    ("borgan_i/allocation", 6, 0xb613_35c9_a3d9_ec1d),
    ("borgan_ii/coefficients", 2, 0x60b9_e3db_a3f0_e9ad),
    ("borgan_ii/covariance", 4, 0x85cf_1006_718b_441e),
    ("borgan_ii/phase2", 4, 0x26b6_ec90_3e4d_dd9d),
    ("borgan_ii/allocation", 6, 0x522d_525f_e164_703a),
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
    let mut rng = Stream::seeded(78);
    let (mut stop, mut start, mut status, mut sub, mut stratum) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut a, mut b) = (Vec::new(), Vec::new());
    let mut sizes = [0.0_f64; 3];
    for _ in 0..cohort {
        let x1 = rng.normal();
        let x2 = f64::from(u8::from(rng.below(3) == 0));
        let t = (rng.exp1() * (-0.5 * x1 + 0.3 * x2).exp() * 8.0).ceil() / 10.0 + 0.1;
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
        .start(&start)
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
        let model = fit(
            &data,
            x.as_ref(),
            &sub,
            strata,
            &CaseCohortOptions::new(method, cohort_size),
        )
        .unwrap();
        let flat = |v: &[Option<f64>]| v.iter().copied().map(absent).collect::<Vec<f64>>();
        check(&format!("{name}/coefficients"), &flat(&model.coefficients));
        check(
            &format!("{name}/covariance"),
            &flat(model.covariance.as_slice()),
        );
        check(
            &format!("{name}/phase2"),
            &flat(model.phase_two_covariance.as_slice()),
        );
        if let Some(opt) = &model.optimal_allocation {
            check(&format!("{name}/allocation"), &flat(opt));
        }
    }
}
