//! The bits of `frailty::fit` on varied inputs, pinned by a hash of every
//! output field, so that a change to any last bit is a failure here. The bits
//! depend on the platform's `ln` and `exp`, so the test asserts the recorded
//! values only on the target it was recorded on, aarch64 macOS. Thread-count
//! independence is checked by `threads_frailty`. Elsewhere it computes the
//! hashes and, when `EPISTAT_HASH_OUT` is set, appends them to that file.

use crate::common::frailty_fit as fit;
use epistat_core::Fitted;
use epistat_kernels::math;
use epistat_linalg::Mat;
use epistat_rng::Stream;
use epistat_survival::CoxTies;
use epistat_survival::Frailty;
use epistat_survival::Seed;
use epistat_survival::engine::SurvBuf;
use epistat_survival::frailty::{FrailtyFit, FrailtyMethod, Theta};
use epistat_testkit::Fingerprint;

fn hash(f: &FrailtyFit) -> u64 {
    let mut h = Fingerprint::new();
    for v in f
        .estimates()
        .iter()
        .chain(f.se())
        .chain(f.covariance().as_slice())
        .chain(f.covariance_sandwich().as_slice())
        .chain(f.diagonal_se())
        .chain(f.diagonal_covariance().as_slice())
        .chain(f.diagonal_covariance_sandwich().as_slice())
        .chain(f.frailties())
        .chain(f.frailty_variances())
    {
        h = h.option_f64(*v);
    }
    h = h
        .f64(f.theta())
        .u64(f.theta_status() as u64)
        .f64(f.kendall_tau())
        .f64(f.log_partial_likelihood())
        .f64(f.penalised_log_likelihood())
        .option_f64(f.marginal_log_likelihood())
        .option_f64(f.cox_log_likelihood());
    if let Some(t) = f.likelihood_ratio() {
        h = h.f64(t.statistic()).f64(t.p_value());
    }
    if let Some(i) = f.theta_interval() {
        h = h.option_f64(i.lower).option_f64(i.upper);
    }
    if let Some(se) = f.ln_theta_se() {
        h = h.f64(se);
    }
    for s in f.history() {
        h = h
            .f64(s.theta())
            .f64(s.log_partial_likelihood())
            .f64(s.marginal_log_likelihood().unwrap_or(f64::NAN))
            .u64(u64::from(s.converged()));
    }
    h.u64(u64::try_from(f.diagnostics().convergence().unwrap().iterations).unwrap())
        .u64(u64::from(f.diagnostics().converged().unwrap()))
        .f64(f.n_events())
        .u64(f.n_rows() as u64)
        .u64(f.n_used() as u64)
        .u64(f.n_clusters() as u64)
        .finish()
}

fn run(entry: bool, weights: bool, strata: bool, opts: &Frailty) -> u64 {
    let n = 600;
    let mut rng = Stream::seeded(Seed(91));
    let (mut time, mut start, mut status, mut cluster, mut weight, mut stratum) = (
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    );
    let mut x = Mat::<f64>::zeros(n, 2);
    let mut z = 1.0;
    for i in 0..n {
        if i % 3 == 0 {
            z = rng.exp1() * 0.6 + 0.4;
        }
        let a = rng.normal();
        let b = f64::from(u8::from(rng.below(5) < 2));
        let t = rng.exp1() / (0.2 * z * math::exp(0.5 * a - 0.4 * b));
        let c = rng.exp1() * 10.0;
        let stop = (t.min(c) * 10.0).ceil() / 10.0;
        time.push(stop);
        start.push(if rng.below(3) == 0 {
            (0.3 * stop * 10.0).floor() / 10.0
        } else {
            0.0
        });
        status.push(i32::from(t <= c));
        cluster.push(u32::try_from(i / 3).unwrap());
        weight.push([0.5, 1.0, 2.0][rng.below(3)]);
        stratum.push(u32::try_from(rng.below(2)).unwrap());
        x[(i, 0)] = a;
        x[(i, 1)] = b;
    }
    let mut b = SurvBuf::builder(time, status).cluster(cluster);
    if entry {
        b = b.entry(start);
    }
    if weights {
        b = b.weights(weight);
    }
    if strata {
        b = b.strata(stratum);
    }
    let buf = b.build().unwrap();
    hash(&fit(&buf.as_data(), x.as_ref(), opts).unwrap())
}

#[test]
fn bits_are_pinned() {
    let fixed = |ties| crate::common::frailty().ties(ties).theta(Theta::Fixed(0.5));
    let cases: Vec<(&str, u64)> = vec![
        (
            "fixed efron",
            run(false, false, false, &fixed(CoxTies::Efron)),
        ),
        (
            "fixed breslow entry weights strata",
            run(true, true, true, &fixed(CoxTies::Breslow)),
        ),
        (
            "fixed efron entry weights strata",
            run(true, true, true, &fixed(CoxTies::Efron)),
        ),
        (
            "profile efron entry strata",
            run(true, false, true, &crate::common::frailty()),
        ),
        (
            "profile breslow",
            run(
                false,
                false,
                false,
                &crate::common::frailty().ties(CoxTies::Breslow),
            ),
        ),
        (
            "em breslow",
            run(
                false,
                false,
                false,
                &fixed(CoxTies::Breslow).method(FrailtyMethod::Em {
                    max_iterations: 2000,
                    tolerance: 1e-12,
                }),
            ),
        ),
    ];
    let recorded: Vec<String> = cases
        .iter()
        .map(|(name, h)| format!("(\"{name}\", {h:#018x}),"))
        .collect();
    for (name, hash) in &cases {
        epistat_testkit::hash_out(name, *hash);
    }
    if !epistat_testkit::RECORDED_PLATFORM {
        return;
    }
    let want: Vec<(&str, u64)> = EXPECTED.to_vec();
    assert_eq!(cases, want, "recorded:\n{}", recorded.join("\n"));
}

const EXPECTED: &[(&str, u64)] = &[
    ("fixed efron", 0x8b15_f0a3_bd0f_f386),
    ("fixed breslow entry weights strata", 0xc531_c083_fb02_ac57),
    ("fixed efron entry weights strata", 0x2e12_b3d9_ceba_5c47),
    ("profile efron entry strata", 0xf30e_375e_0c29_1496),
    ("profile breslow", 0x2b8d_3763_41a7_cf6f),
    ("em breslow", 0xc4ad_d14a_d864_75b2),
];
