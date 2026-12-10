//! The bits of `flexpar::fit`, `predict` and `contrast` on varied inputs,
//! pinned by a hash of every output field, so that a change to any last bit is
//! a failure here. The bits depend on the platform's `ln` and `exp`, which come
//! from its maths library, so the test asserts the recorded values only on the
//! target it was recorded on, aarch64 macOS. Thread-count independence is
//! checked everywhere by `threads_flexpar`. Elsewhere it computes the hashes
//! and, when `EPISTAT_HASH_OUT` is set, appends them to that file.

use crate::common::flexpar_fit as fit;
use epistat_core::Fitted;
use epistat_core::Vcov;
use epistat_kernels::math;
use epistat_linalg::Mat;
use epistat_rng::Stream;
use epistat_survival::Seed;
use epistat_survival::engine::SurvBuf;
use epistat_survival::engine::flexpar::{FlexparPredictOptions, contrast, predict};
use epistat_survival::flexpar::{
    FlexParFit, FlexparContrast, FlexparPredictType, FlexparScale, TimeVarying,
};
use epistat_testkit::Fingerprint;

fn hash_fit(f: &FlexParFit) -> Fingerprint {
    let mut h = Fingerprint::new().f64s(f.gamma());
    for b in f.beta() {
        h = h.option_f64(*b);
    }
    for c in f.tvc_coefficients() {
        h = h.f64s(c);
    }
    for matrix in [&f.covariance(), &f.robust_covariance()] {
        h = match matrix {
            Some(v) => v.as_slice().iter().fold(h.u64(1), |h, &x| h.option_f64(x)),
            None => h.u64(0),
        };
    }
    h.f64(f.log_likelihood())
        .option_f64(f.null_log_likelihood())
        .f64s(f.knots())
        .u64(u64::try_from(f.diagnostics().convergence().unwrap().iterations).unwrap())
        .u64(u64::from(f.diagnostics().converged().unwrap()))
        .u64(u64::from(f.diverging()))
        .u64(u64::from(f.monotone_on_data()))
        .u64(f.n_rows() as u64)
        .f64(f.n_events())
}

#[expect(
    clippy::struct_excessive_bools,
    reason = "a table of which features each pinned case switches on"
)]
struct Case {
    name: &'static str,
    entry: bool,
    weights: bool,
    clusters: bool,
    tvc: bool,
    columns: usize,
}

fn run(scale: FlexparScale, case: &Case) -> (u64, u64) {
    let n = 500;
    let mut rng = Stream::seeded(Seed(77));
    let (mut time, mut start, mut status, mut weight, mut cluster) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut x = Mat::<f64>::zeros(n, 3);
    for i in 0..n {
        let a = rng.normal();
        let b = f64::from(u8::from(rng.below(5) < 2));
        let t =
            (math::pow(rng.exp1(), 0.75) * math::exp(-(0.5 * a - 0.4 * b)) * 200.0).ceil() / 100.0;
        let c = (rng.exp1() * 500.0).ceil() / 100.0;
        time.push(t.min(c));
        status.push(i32::from(t <= c));
        let entry = (0.3 * t.min(c) * 100.0).floor() / 100.0;
        start.push(if rng.below(3) == 0 { entry } else { 0.0 });
        weight.push(match rng.below(4) {
            0 => 0.5,
            1 => 2.0,
            _ => 1.0,
        });
        cluster.push(u32::try_from(rng.below(40)).unwrap());
        x[(i, 0)] = a;
        x[(i, 1)] = b;
        x[(i, 2)] = a - 2.0 * b;
    }
    let mut builder = SurvBuf::builder(time, status);
    if case.entry {
        builder = builder.entry(start);
    }
    if case.weights {
        builder = builder.weights(weight);
    }
    if case.clusters {
        builder = builder.cluster(cluster);
    }
    let buf = builder.build().unwrap();
    let data = buf.as_data();
    let xs = Mat::from_fn(n, case.columns, |i, j| x[(i, j)]);
    let tvc = [TimeVarying::new("x1", 2)];
    let options =
        crate::common::flexpar(scale, 3).tvc(if case.tvc { tvc.to_vec() } else { Vec::new() });
    let f = fit(&data, xs.as_ref(), None, &options).unwrap();
    assert!(f.diagnostics().converged().unwrap(), "{}", case.name);
    let new = Mat::from_fn(2, case.columns, |i, j| {
        [[0.4, 1.0, 0.0], [-0.3, 0.0, 0.0]][i][j]
    });
    let reference = Mat::from_fn(1, case.columns, |_, j| [-0.3, 0.0, 0.0][j]);
    let o = FlexparPredictOptions {
        vcov: if case.clusters {
            Vcov::Robust
        } else {
            Vcov::ModelBased
        },
        ..FlexparPredictOptions::default()
    };
    let times = [0.2, 0.7, 1.5, 3.0];
    let mut h = Fingerprint::new();
    for what in [
        FlexparPredictType::Survival,
        FlexparPredictType::CumulativeHazard,
        FlexparPredictType::Hazard,
    ] {
        for curve in predict(&f, new.as_ref(), &times, what, &o).unwrap() {
            for p in curve {
                h = h
                    .f64(p.estimate().unwrap())
                    .f64(p.se().unwrap())
                    .option_f64(p.lower())
                    .option_f64(p.upper());
            }
        }
    }
    for what in [
        FlexparContrast::HazardRatio,
        FlexparContrast::HazardDifference,
        FlexparContrast::SurvivalDifference,
    ] {
        for curve in contrast(&f, new.as_ref(), reference.as_ref(), &times, what, &o).unwrap() {
            for p in curve {
                h = h
                    .f64(p.estimate().unwrap())
                    .f64(p.se().unwrap())
                    .option_f64(p.lower())
                    .option_f64(p.upper());
            }
        }
    }
    (hash_fit(&f).finish(), h.finish())
}

type Line = (String, u64, u64);

fn check(lines: &[Line], expected: &[(&str, u64, u64)]) {
    for (name, a, b) in lines {
        epistat_testkit::hash_out(&format!("{name}/0"), *a);
        epistat_testkit::hash_out(&format!("{name}/1"), *b);
    }
    if !epistat_testkit::RECORDED_PLATFORM {
        return;
    }
    let want: Vec<Line> = expected
        .iter()
        .map(|&(name, a, b)| (name.to_string(), a, b))
        .collect();
    let recorded: Vec<String> = lines
        .iter()
        .map(|(name, a, b)| format!("(\"{name}\", {a:#018x}, {b:#018x}),"))
        .collect();
    assert_eq!(lines, want, "recorded:\n{}", recorded.join("\n"));
}

#[test]
fn bits_are_pinned() {
    let cases = [
        Case {
            name: "plain",
            entry: false,
            weights: false,
            clusters: false,
            tvc: false,
            columns: 2,
        },
        Case {
            name: "entry weights clusters",
            entry: true,
            weights: true,
            clusters: true,
            tvc: false,
            columns: 2,
        },
        Case {
            name: "time-varying effect",
            entry: true,
            weights: true,
            clusters: true,
            tvc: true,
            columns: 2,
        },
        Case {
            name: "aliased",
            entry: false,
            weights: true,
            clusters: true,
            tvc: true,
            columns: 3,
        },
    ];
    let mut lines: Vec<Line> = Vec::new();
    for (label, scale) in [
        ("hazard", FlexparScale::Hazard),
        ("odds", FlexparScale::Odds),
        ("probit", FlexparScale::Probit),
    ] {
        for case in &cases {
            let (fit, predictions) = run(scale, case);
            lines.push((format!("{} {label}", case.name), fit, predictions));
        }
    }
    check(&lines, EXPECTED);
}

const EXPECTED: &[(&str, u64, u64)] = &[
    ("plain hazard", 0xd958_e3b6_17f6_b124, 0x5e46_6a97_6e43_d20f),
    (
        "entry weights clusters hazard",
        0x6783_345e_ee71_f1aa,
        0x7104_6dde_519f_4770,
    ),
    (
        "time-varying effect hazard",
        0xc770_d8cb_7a5f_12d2,
        0xc9ef_3824_0be6_44ff,
    ),
    (
        "aliased hazard",
        0x119b_ed2d_a55c_1c59,
        0x6e9f_5d13_ce94_5698,
    ),
    ("plain odds", 0xc252_c497_c8f8_cb3b, 0x1307_0483_6ed2_ffa1),
    (
        "entry weights clusters odds",
        0x5ae6_a17f_cc40_beb2,
        0x9323_7855_3685_e80a,
    ),
    (
        "time-varying effect odds",
        0xc659_d8a0_bfd3_dd2c,
        0x0d58_5478_bdae_41f7,
    ),
    ("aliased odds", 0xffa0_33bf_a7e6_41a0, 0x6dd6_87c5_1c38_3d12),
    ("plain probit", 0xd21a_f6fa_31bc_8d3c, 0xb6e1_d3b8_25a1_bc5c),
    (
        "entry weights clusters probit",
        0x00e6_245e_a39a_b8c2,
        0xa8fc_0e8d_4386_38eb,
    ),
    (
        "time-varying effect probit",
        0x8c64_9cc7_424c_7ec4,
        0x7434_82a3_4bcb_cdb4,
    ),
    (
        "aliased probit",
        0x8614_de04_42b6_2493,
        0x4b16_ab36_6525_21ec,
    ),
];
