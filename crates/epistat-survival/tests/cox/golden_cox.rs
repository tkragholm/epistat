//! The bits of `cox::fit` and `cox::score_residuals` on varied inputs, pinned
//! by a hash of every output field. The numbers of downstream studies depend
//! on them, so a change to any last bit is a failure here. Times are compared
//! as they are, so the inputs that tie stay tied.
//!
//! The bits depend on the platform's `ln` and `exp`, which come from its maths
//! library, so the test asserts the recorded values only on the target it was
//! recorded on, aarch64 macOS. CI's macOS runner is that target. Thread-count
//! independence, which does not depend on the platform, is checked everywhere
//! by the thread tests. Elsewhere it computes the hashes and, when
//! `EPISTAT_HASH_OUT` is set, appends them to that file.

#![expect(
    clippy::cast_possible_truncation,
    reason = "the inputs are a few hundred rows, far below the limits of the casts"
)]

use crate::common::fit;
use epistat_kernels::math;
use epistat_linalg::Mat;
use epistat_rng::Stream;
use epistat_survival::Cox;
use epistat_survival::CoxTies;
use epistat_survival::Error;
use epistat_survival::Seed;
use epistat_survival::cox::CoxModelFit;
use epistat_survival::engine::SurvBuf;
use epistat_survival::engine::cox::score_residuals;
use epistat_survival::timefix::TimeFix;
use epistat_testkit::Fingerprint;

fn opts(hash: Fingerprint, values: &[Option<f64>]) -> Fingerprint {
    values
        .iter()
        .fold(hash.u64(values.len() as u64), |h, &v| h.option_f64(v))
}

fn hash_fit(fit: &CoxModelFit) -> Fingerprint {
    let mut h = Fingerprint::new();
    h = opts(h, fit.estimates());
    h = opts(h, fit.se(epistat_core::VarianceKind::ModelBased).unwrap());
    h = opts(
        h,
        fit.vcov(epistat_core::VarianceKind::ModelBased)
            .unwrap()
            .as_slice(),
    );
    h = match &fit.se(epistat_core::VarianceKind::Robust).ok() {
        Some(v) => opts(h.u64(1), v),
        None => h.u64(0),
    };
    h = match &fit.vcov(epistat_core::VarianceKind::Robust).ok() {
        Some(v) => opts(h.u64(1), v.as_slice()),
        None => h.u64(0),
    };
    h = h.option_f64(fit.log_likelihood());
    h = h.option_f64(fit.null_log_likelihood());
    h = h
        .f64(fit.n_events())
        .u64(fit.n_used() as u64)
        .u64(fit.rank() as u64)
        .u64(u64::try_from(fit.iterations()).unwrap())
        .u64(u64::from(fit.converged()));
    for &c in fit.monotone_columns() {
        h = h.u64(c as u64);
    }
    h
}

fn hash_residuals(residuals: &[Option<Vec<f64>>]) -> Fingerprint {
    let mut h = Fingerprint::new().u64(residuals.len() as u64);
    for column in residuals {
        h = match column {
            Some(values) => h.u64(1).f64s(values),
            None => h.u64(0),
        };
    }
    h
}

fn hash_text(text: &str) -> Fingerprint {
    text.bytes()
        .fold(Fingerprint::new(), |h, b| h.u64(u64::from(b)))
}

struct Sample {
    x: Mat<f64>,
    is_event: Vec<bool>,
    start: Vec<f64>,
    stop: Vec<f64>,
    weight: Vec<f64>,
    stratum: Vec<u32>,
    cluster: Vec<u32>,
}

/// Times on a grid of tenths so that they tie, three columns of which the
/// third is the first plus the second (aliased), entry times before the exit.
fn sample(n: usize, seed: u64) -> Sample {
    let mut rng = Stream::seeded(Seed(seed));
    let mut s = Sample {
        x: Mat::zeros(n, 3),
        is_event: Vec::new(),
        start: Vec::new(),
        stop: Vec::new(),
        weight: Vec::new(),
        stratum: Vec::new(),
        cluster: Vec::new(),
    };
    for i in 0..n {
        let a = rng.normal();
        let b = f64::from(rng.below(4) as u32);
        s.x[(i, 0)] = a;
        s.x[(i, 1)] = b;
        s.x[(i, 2)] = a + b;
        let t = (rng.exp1() * math::exp(-0.4 * a) * 8.0).ceil() / 10.0 + 0.1;
        s.stop.push(t);
        s.start.push((rng.uniform() * t * 8.0).floor() / 10.0 * 0.9);
        s.is_event.push(rng.uniform() < 0.65);
        s.weight.push(match rng.below(6) {
            0 => 0.0,
            1 => 2.0,
            2 => 0.5,
            _ => 1.0,
        });
        s.stratum.push(rng.below(3) as u32 * 7);
        s.cluster.push(rng.below(25) as u32 * 3 + 1);
    }
    s
}

struct Case {
    name: &'static str,
    use_start: bool,
    use_strata: bool,
    use_weights: bool,
    clusters: Option<usize>,
    columns: usize,
}

/// The options of every fit here: exact times, the tie rule of the case.
fn options(ties: CoxTies) -> Cox {
    crate::common::cox().ties(ties).timefix(TimeFix::Exact)
}

fn status(is_event: &[bool]) -> Vec<i32> {
    is_event.iter().map(|&e| i32::from(e)).collect()
}

fn run(s: &Sample, case: &Case, ties: CoxTies) -> (u64, u64) {
    let n = s.stop.len();
    let x = Mat::from_fn(n, case.columns, |i, j| s.x[(i, j)]);
    let mut builder = SurvBuf::builder(s.stop.clone(), status(&s.is_event));
    if case.use_start {
        builder = builder.entry(s.start.clone());
    }
    if case.use_strata {
        builder = builder.strata(s.stratum.clone());
    }
    if case.use_weights {
        builder = builder.weights(s.weight.clone());
    }
    if let Some(k) = case.clusters {
        builder = builder.cluster(s.cluster.iter().map(|&c| (c as usize % k) as u32).collect());
    }
    let buf = builder.build().unwrap();
    let data = buf.as_data();
    let opts = options(ties);
    let fit = fit(&data, x.as_ref(), &opts).unwrap();
    assert!(fit.converged(), "{}", case.name);
    assert_eq!(fit.rank(), 2, "{}", case.name);
    let residuals = score_residuals(&data, x.as_ref(), fit.estimates(), &opts).unwrap();
    // Residuals away from the estimate, with the last column left out.
    let mut other: Vec<Option<f64>> = (0..case.columns).map(|j| Some(0.1 * j as f64)).collect();
    *other.last_mut().unwrap() = None;
    let away = score_residuals(&data, x.as_ref(), &other, &opts).unwrap();
    (
        hash_fit(&fit).finish(),
        hash_residuals(&residuals).finish() ^ hash_residuals(&away).finish().rotate_left(1),
    )
}

#[test]
fn bits_are_pinned() {
    let s = sample(400, 20);
    let cases = [
        Case {
            name: "plain",
            use_start: false,
            use_strata: false,
            use_weights: false,
            clusters: None,
            columns: 2,
        },
        Case {
            name: "entry",
            use_start: true,
            use_strata: false,
            use_weights: false,
            clusters: None,
            columns: 2,
        },
        Case {
            name: "strata weights",
            use_start: false,
            use_strata: true,
            use_weights: true,
            clusters: None,
            columns: 2,
        },
        Case {
            name: "everything",
            use_start: true,
            use_strata: true,
            use_weights: true,
            clusters: Some(11),
            columns: 2,
        },
        Case {
            name: "clusters and weights",
            use_start: false,
            use_strata: false,
            use_weights: true,
            clusters: Some(25),
            columns: 2,
        },
        Case {
            name: "one cluster",
            use_start: true,
            use_strata: true,
            use_weights: true,
            clusters: Some(1),
            columns: 2,
        },
        Case {
            name: "aliased",
            use_start: true,
            use_strata: true,
            use_weights: true,
            clusters: Some(7),
            columns: 3,
        },
    ];
    let mut lines: Vec<Line> = Vec::new();
    for case in &cases {
        for (label, ties) in [("breslow", CoxTies::Breslow), ("efron", CoxTies::Efron)] {
            let (fit, residuals) = run(&s, case, ties);
            lines.push((format!("{} {label}", case.name), fit, residuals));
        }
    }
    check(&lines, EXPECTED);
}

/// A column that is one in rows that are all censored makes the coefficient
/// diverge.
#[test]
fn diverging_coefficient() {
    let s = sample(300, 21);
    let n = s.stop.len();
    let x = Mat::from_fn(n, 2, |i, j| {
        if j == 0 {
            f64::from(u8::from(!s.is_event[i] && i % 3 == 0))
        } else {
            s.x[(i, 0)]
        }
    });
    let buf = SurvBuf::builder(s.stop.clone(), status(&s.is_event))
        .entry(s.start.clone())
        .weights(s.weight.clone())
        .strata(s.stratum.clone())
        .cluster(s.cluster.clone())
        .build()
        .unwrap();
    let data = buf.as_data();
    let mut lines: Vec<Line> = Vec::new();
    for (label, ties) in [("breslow", CoxTies::Breslow), ("efron", CoxTies::Efron)] {
        let opts = options(ties);
        let model = fit(&data, x.as_ref(), &opts).unwrap();
        assert_ne!(model.monotone_columns().len(), 0);
        let residuals =
            score_residuals(&data, x.as_ref(), &[Some(0.3), Some(-0.2)], &opts).unwrap();
        lines.push((
            format!("diverging {label}"),
            hash_fit(&model).finish(),
            hash_residuals(&residuals).finish(),
        ));
    }
    check(&lines, EXPECTED_DIVERGING);
}

/// No events, no weight, a cluster whose rows all have weight zero, a design
/// without columns, and the errors.
#[test]
fn edge_cases() {
    let s = sample(60, 22);
    let n = s.stop.len();
    let x = Mat::from_fn(n, 1, |i, _| s.x[(i, 0)]);
    let opts = options(CoxTies::Efron);
    let builder = |event: &[bool], start: &[f64], weight: &[f64], stop: &[f64]| {
        SurvBuf::builder(stop.to_vec(), status(event))
            .entry(start.to_vec())
            .weights(weight.to_vec())
            .strata(s.stratum.clone())
            .cluster(s.cluster.clone())
            .build()
    };
    let mut lines: Vec<Line> = Vec::new();

    let none = vec![false; n];
    let buf = builder(&none, &s.start, &s.weight, &s.stop).unwrap();
    let model = fit(&buf.as_data(), x.as_ref(), &opts).unwrap();
    lines.push(("no events".to_string(), hash_fit(&model).finish(), 0));

    let zeros = vec![0.0; n];
    let buf = builder(&s.is_event, &s.start, &zeros, &s.stop).unwrap();
    let data = buf.as_data();
    let model = fit(&data, x.as_ref(), &opts).unwrap();
    let residuals = score_residuals(&data, x.as_ref(), model.estimates(), &opts).unwrap();
    lines.push((
        "no weight".to_string(),
        hash_fit(&model).finish(),
        hash_residuals(&residuals).finish(),
    ));

    // Every row of cluster 1 has weight zero.
    let weight: Vec<f64> = (0..n)
        .map(|i| {
            if s.cluster[i] == 1 {
                0.0
            } else {
                s.weight[i].max(1.0)
            }
        })
        .collect();
    let buf = builder(&s.is_event, &s.start, &weight, &s.stop).unwrap();
    let data = buf.as_data();
    let model = fit(&data, x.as_ref(), &opts).unwrap();
    let residuals = score_residuals(&data, x.as_ref(), model.estimates(), &opts).unwrap();
    lines.push((
        "empty cluster".to_string(),
        hash_fit(&model).finish(),
        hash_residuals(&residuals).finish(),
    ));

    let mut errors: Vec<(&str, String)> = Vec::new();
    let mut message = |name: &'static str, r: Result<(), Error>| {
        errors.push((name, r.unwrap_err().to_string()));
    };
    // A NaN entry time is refused even on a row of weight zero.
    let mut start = s.start.clone();
    start[0] = f64::NAN;
    let mut weight = s.weight.clone();
    weight[0] = 0.0;
    message(
        "bad entry, no weight",
        builder(&s.is_event, &start, &weight, &s.stop).map(|_| ()),
    );
    let short = vec![1.0; n - 1];
    message(
        "short weight",
        builder(&s.is_event, &s.start, &short, &s.stop).map(|_| ()),
    );
    let mut negative = s.weight.clone();
    negative[3] = -1.0;
    message(
        "negative weight",
        builder(&s.is_event, &s.start, &negative, &s.stop).map(|_| ()),
    );
    let mut infinite = s.stop.clone();
    infinite[4] = f64::INFINITY;
    message(
        "infinite stop",
        builder(&s.is_event, &s.start, &s.weight, &infinite).map(|_| ()),
    );
    let mut late = s.start.clone();
    late[5] = s.stop[5];
    let mut positive = s.weight.clone();
    positive[5] = 1.0;
    message(
        "late entry",
        builder(&s.is_event, &late, &positive, &s.stop).map(|_| ()),
    );
    let buf = builder(&s.is_event, &s.start, &s.weight, &s.stop).unwrap();
    let data = buf.as_data();
    let nan = Mat::from_fn(n, 1, |i, _| if i == 2 { f64::NAN } else { 1.0 });
    message("nan x", fit(&data, nan.as_ref(), &opts).map(|_| ()));
    for (name, text) in &errors {
        lines.push((name.to_string(), hash_text(text).finish(), 0));
    }
    // A design without columns is the null model.
    let empty = Mat::<f64>::zeros(n, 0);
    let null = fit(&data, empty.as_ref(), &opts).unwrap();
    lines.push(("no columns".to_string(), hash_fit(&null).finish(), 0));
    let wrong = score_residuals(&data, x.as_ref(), &[Some(0.0), Some(0.0)], &opts).unwrap_err();
    lines.push((
        "wrong coefficients".to_string(),
        hash_text(&wrong.to_string()).finish(),
        0,
    ));
    let nonfinite = score_residuals(&data, x.as_ref(), &[Some(f64::NAN)], &opts).unwrap_err();
    lines.push((
        "nonfinite coefficient".to_string(),
        hash_text(&nonfinite.to_string()).finish(),
        0,
    ));
    let overflow = score_residuals(&data, x.as_ref(), &[Some(1e6)], &opts).unwrap_err();
    lines.push((
        "overflow".to_string(),
        hash_text(&overflow.to_string()).finish(),
        0,
    ));
    check(&lines, EXPECTED_EDGE);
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

const EXPECTED: &[(&str, u64, u64)] = &[
    (
        "plain breslow",
        0x505b_3a91_f154_98d2,
        0x7967_9693_f798_fdc2,
    ),
    ("plain efron", 0xe5c1_0b36_4d55_faca, 0x5334_191f_c0fb_febf),
    (
        "entry breslow",
        0x0d97_3d2d_4c7f_7afe,
        0x4f0c_192c_9082_2ef7,
    ),
    ("entry efron", 0x9149_0043_b792_887c, 0x25a1_bef1_b429_475d),
    (
        "strata weights breslow",
        0x6f6d_8e46_b7a6_f75a,
        0xa36d_fadf_f92c_7885,
    ),
    (
        "strata weights efron",
        0x1ba0_7b87_8833_52b0,
        0x2fde_3349_b37b_5875,
    ),
    (
        "everything breslow",
        0xcf4f_35eb_3b49_9570,
        0x6f4d_5a6d_92b1_5bc5,
    ),
    (
        "everything efron",
        0x0d3c_0909_5c47_cf62,
        0xfb57_df44_14e8_7a73,
    ),
    (
        "clusters and weights breslow",
        0xc2a9_0ace_0f05_1514,
        0x9f5c_c539_899d_5529,
    ),
    (
        "clusters and weights efron",
        0x916c_9840_e1bd_92d4,
        0xaa05_53b2_9037_1408,
    ),
    (
        "one cluster breslow",
        0xce45_0271_4555_5c2d,
        0x6f4d_5a6d_92b1_5bc5,
    ),
    (
        "one cluster efron",
        0x0ecb_d1ba_521f_2fd4,
        0xfb57_df44_14e8_7a73,
    ),
    (
        "aliased breslow",
        0xe640_5f24_64eb_95ba,
        0x3611_5c52_f29f_a849,
    ),
    (
        "aliased efron",
        0x20ae_1f27_81b7_8eb2,
        0x0189_c568_348e_473f,
    ),
];
const EXPECTED_DIVERGING: &[(&str, u64, u64)] = &[
    (
        "diverging breslow",
        0x8ded_fec1_debf_4a77,
        0xbf1b_2731_237a_a6c2,
    ),
    (
        "diverging efron",
        0xbdc7_e7de_f98a_3d01,
        0x848c_7bc7_c93b_7a67,
    ),
];
const EXPECTED_EDGE: &[(&str, u64, u64)] = &[
    ("no events", 0x10d0_e035_6912_f630, 0),
    ("no weight", 0xb9ad_8b70_5eeb_141f, 0x3922_09f1_4dea_4c24),
    (
        "empty cluster",
        0xf249_ad7b_ea86_00a6,
        0x3589_9ef2_c2ec_b7d1,
    ),
    ("bad entry, no weight", 0x6adb_fbf7_5635_d875, 0),
    ("short weight", 0x63a0_b97f_0a1b_319b, 0),
    ("negative weight", 0x78ca_702a_5353_ddf9, 0),
    ("infinite stop", 0x053b_2689_9576_58e9, 0),
    ("late entry", 0xef25_10df_23b1_6720, 0),
    ("nan x", 0xa49c_1d63_7973_a226, 0),
    ("no columns", 0x8317_bdc3_58f8_e3b5, 0),
    ("wrong coefficients", 0xcbae_9c82_4a20_4b9c, 0),
    ("nonfinite coefficient", 0x1637_3757_1948_17c5, 0),
    ("overflow", 0x7b41_5d57_a467_fe58, 0),
];
