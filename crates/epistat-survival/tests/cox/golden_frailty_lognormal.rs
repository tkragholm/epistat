//! The bits of `frailty::lognormal::fit` on varied inputs, pinned by a hash of
//! every output field, so that a change to any last bit is a failure here. The
//! bits depend on the platform's `ln` and `exp`, so the test asserts the
//! recorded values only on the target it was recorded on, aarch64 macOS.
//! Elsewhere it computes the hashes and, when `EPISTAT_HASH_OUT` is set,
//! appends them to that file.

use crate::common::lognormal_fit as fit;
use epistat_core::Fitted;
use epistat_kernels::math;
use epistat_linalg::Mat;
use epistat_rng::Stream;
use epistat_survival::CoxTies;
use epistat_survival::LogNormalFrailty;
use epistat_survival::Seed;
use epistat_survival::engine::SurvBuf;
use epistat_survival::frailty::lognormal::{Criterion, LogDeterminant, LogNormalFit, Variance};
use epistat_testkit::Fingerprint;

fn hash(f: &LogNormalFit) -> u64 {
    let mut h = Fingerprint::new();
    for v in f
        .estimates()
        .iter()
        .chain(f.se())
        .chain(f.covariance().as_slice())
        .chain(f.diagonal_se())
        .chain(f.diagonal_covariance().as_slice())
        .chain(f.frailties())
        .chain(f.frailty_variances())
    {
        h = h.option_f64(*v);
    }
    h = h
        .f64(f.variance())
        .u64(f.variance_status() as u64)
        .f64(f.log_partial_likelihood())
        .f64(f.penalised_log_likelihood())
        .f64(f.integrated_log_likelihood())
        .f64(f.cox_log_likelihood());
    if let Some(t) = f.likelihood_ratio() {
        h = h.f64(t.statistic()).f64(t.p_value());
    }
    if let Some(i) = f.variance_interval() {
        h = h.option_f64(i.lower).option_f64(i.upper);
    }
    for s in f.history() {
        h = h
            .f64(s.variance())
            .f64(s.log_partial_likelihood())
            .f64(s.integrated_log_likelihood().unwrap_or(f64::NAN))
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

/// 600 rows in clusters of 3 with normal log frailties, times on a grid of
/// 0.1 so that some are tied, and optionally entry times, case weights and
/// two strata.
fn run(entry: bool, weights: bool, strata: bool, opts: &LogNormalFrailty) -> u64 {
    let n = 600;
    let mut rng = Stream::seeded(Seed(92));
    let (mut time, mut start, mut status, mut cluster, mut weight, mut stratum) = (
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    );
    let mut x = Mat::<f64>::zeros(n, 2);
    let mut b = 0.0;
    for i in 0..n {
        if i % 3 == 0 {
            b = 0.7 * rng.normal();
        }
        let a = rng.normal();
        let c2 = f64::from(u8::from(rng.below(5) < 2));
        let t = rng.exp1() / (0.2 * math::exp(b + 0.5 * a - 0.4 * c2));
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
        x[(i, 1)] = c2;
    }
    let mut builder = SurvBuf::builder(time, status).cluster(cluster);
    if entry {
        builder = builder.entry(start);
    }
    if weights {
        builder = builder.weights(weight);
    }
    if strata {
        builder = builder.strata(stratum);
    }
    let buf = builder.build().unwrap();
    hash(&fit(&buf.as_data(), x.as_ref(), opts).unwrap())
}

#[test]
fn bits_are_pinned() {
    let fixed = |ties| {
        crate::common::lognormal()
            .ties(ties)
            .variance(Variance::Fixed(0.5))
    };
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
            "ml efron entry strata",
            run(true, false, true, &crate::common::lognormal()),
        ),
        (
            "ml breslow diagonal",
            run(
                false,
                false,
                false,
                &crate::common::lognormal()
                    .ties(CoxTies::Breslow)
                    .log_determinant(LogDeterminant::Diagonal),
            ),
        ),
        (
            "reml efron weights",
            run(
                false,
                true,
                false,
                &crate::common::lognormal().criterion(Criterion::Restricted),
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
    if !epistat_testkit::RECORDED_PLATFORM || EXPECTED.is_empty() {
        return;
    }
    let want: Vec<(&str, u64)> = EXPECTED.to_vec();
    assert_eq!(cases, want, "recorded:\n{}", recorded.join("\n"));
}

/// `(name, hash)` of each case, recorded on aarch64 macOS.
const EXPECTED: &[(&str, u64)] = &[
    ("fixed efron", 0x9f3e_ebac_d16a_ec7c),
    ("fixed breslow entry weights strata", 0x7b95_9340_3459_8105),
    ("ml efron entry strata", 0x9270_9781_9986_b00e),
    ("ml breslow diagonal", 0x049d_a6df_649e_ccde),
    ("reml efron weights", 0x11e9_e503_97f5_c7a6),
];
