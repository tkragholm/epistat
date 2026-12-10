//! Samuelsen's inclusion probabilities, the weighted fit and the absolute risk
//! on seeded data, as an FNV-1a digest of the `to_bits` of each output with its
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
use epistat_survival::engine::SurvData;
use epistat_survival::engine::ncc::{NccDesign, absolute_risk, baseline, inclusion_probabilities};
use epistat_survival::{Cox, Surv};
use epistat_testkit::{Fingerprint, absent};

/// `(name, length, digest)` of each recorded field.
const EXPECTED: &[(&str, usize, u64)] = &[
    ("plain/probability", 2500, 0x5ddf_b06c_d268_6456),
    ("plain/risk_set_size", 946, 0xcae6_9a90_05ea_e1af),
    ("plain/coefficients", 2, 0x09f1_c991_a3b4_6f4b),
    ("plain/robust_covariance", 4, 0x9614_711a_7e36_a42d),
    ("plain/baseline", 946, 0x11bd_1d10_5106_dbc9),
    ("plain/risk", 6, 0xd34b_2fb6_213b_4d23),
    ("entry/probability", 2500, 0xb6f0_4834_0225_aaa9),
    ("entry/risk_set_size", 946, 0xf9c7_0362_8e45_5d6e),
    ("entry/coefficients", 2, 0xd12f_3611_1164_6f6b),
    ("entry/robust_covariance", 4, 0xdce6_5eb0_78bb_cb95),
    ("entry/baseline", 946, 0x350d_3d78_cceb_b1f9),
    ("entry/risk", 6, 0x1252_2b23_3e8c_9479),
    ("matched/probability", 2500, 0x4c23_dae1_6d3c_23f0),
    ("matched/risk_set_size", 946, 0xa715_71df_f8ae_eb3d),
    ("matched/coefficients", 2, 0xb5bd_0c90_31a9_5040),
    ("matched/robust_covariance", 4, 0xb862_fcc6_e37f_4b39),
    ("matched/baseline", 946, 0x1900_1251_d5f8_9a53),
    ("matched/risk", 6, 0xe8d7_52dd_4a5b_7dfb),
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
fn nested_case_control_outputs_are_recorded() {
    let n = 2500;
    let mut rng = Stream::seeded(epistat_core::Seed(92));
    let (mut entry, mut exit, mut case, mut stratum) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for _ in 0..n {
        let x1 = rng.normal();
        let x2 = f64::from(u8::from(rng.below(3) == 0));
        let t = rng.exp1() / (0.1 * math::exp(0.5 * x1 - 0.4 * x2));
        let c = rng.exp1() / 0.04;
        let e = t.min(c).min(6.0);
        entry.push(if rng.below(3) == 0 {
            rng.uniform() * 0.5 * e
        } else {
            0.0
        });
        exit.push(e);
        case.push(t <= c.min(6.0));
        stratum.push(rng.below(3) as u32);
        a.push(x1);
        b.push(x2);
    }
    let sampled: Vec<bool> = (0..n).map(|i| case[i] || rng.below(4) == 0).collect();
    for (name, with_entry, with_strata) in [
        ("plain", false, false),
        ("entry", true, false),
        ("matched", true, true),
    ] {
        let design = NccDesign {
            entry: with_entry.then_some(entry.as_slice()),
            exit: &exit,
            case: &case,
            controls_per_case: 2,
            stratum: with_strata.then_some(stratum.as_slice()),
        };
        let inc = inclusion_probabilities(&design).unwrap();
        check(&format!("{name}/probability"), inc.probability());
        check(
            &format!("{name}/risk_set_size"),
            &inc.risk_set_size()
                .iter()
                .map(|&s| s as f64)
                .collect::<Vec<_>>(),
        );
        let rows: Vec<usize> = (0..n)
            .filter(|&i| sampled[i] && (case[i] || inc.probability()[i] > 0.0))
            .collect();
        let w: Vec<f64> = rows
            .iter()
            .map(|&i| {
                if case[i] {
                    1.0
                } else {
                    1.0 / inc.probability()[i]
                }
            })
            .collect();
        let stop: Vec<f64> = rows.iter().map(|&i| exit[i]).collect();
        let start: Vec<f64> = rows.iter().map(|&i| entry[i]).collect();
        let status: Vec<i32> = rows.iter().map(|&i| i32::from(case[i])).collect();
        let x = Mat::from_fn(
            rows.len(),
            2,
            |i, j| if j == 0 { a[rows[i]] } else { b[rows[i]] },
        );
        let data = SurvData::builder(&stop, &status)
            .entry(&start)
            .build()
            .unwrap();
        let opts = Cox::new(Surv::engine());
        let model = epistat_survival::engine::ncc::fit(&data, x.as_ref(), &w, &opts).unwrap();
        let flat = |v: &[Option<f64>]| v.iter().copied().map(absent).collect::<Vec<f64>>();
        check(&format!("{name}/coefficients"), &flat(model.estimates()));
        check(
            &format!("{name}/robust_covariance"),
            &flat(
                model
                    .vcov(epistat_core::VarianceKind::Robust)
                    .ok()
                    .unwrap()
                    .as_slice(),
            ),
        );
        let base = baseline(&model, &data, x.as_ref(), &w, &opts).unwrap();
        check(&format!("{name}/baseline"), base.cumulative_hazard());
        let profile = Mat::from_fn(2, 2, |i, j| [[0.0, 0.0], [1.0, 1.0]][i][j]);
        let risk =
            absolute_risk(&base, model.estimates(), profile.as_ref(), &[1.0, 3.0, 5.0]).unwrap();
        let flat_risk: Vec<f64> = risk.iter().flatten().copied().map(absent).collect();
        check(&format!("{name}/risk"), &flat_risk);
    }
}
