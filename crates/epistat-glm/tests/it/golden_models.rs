//! The bits of the count, risk-ratio and quantile models on seeded data, as an
//! FNV-1a digest of the `to_bits` of each output with its length, computed in
//! rayon pools of 1, 3 and 8 threads, which must agree. To record again, run
//! on aarch64 macOS with `GOLDEN_RECORD=1 -- --nocapture` and paste the lines.
//!
//! The bits depend on the platform's `ln` and `exp`, so the test asserts the
//! recorded values only on the target they were recorded on, aarch64 macOS.
//! Elsewhere it computes the hashes and, when `EPISTAT_HASH_OUT` is set,
//! appends them to that file.

use epistat_glm::engine::ConditionalPoissonData;
use epistat_glm::engine::GlmData;
use epistat_glm::{
    Bandwidth, Clusters, ConditionalPoisson, CountDist, Hurdle, LogBinomial, QrVariance, QuantReg,
    ZeroCountFit, ZeroInfl,
};
use epistat_kernels::math;
use epistat_linalg::Mat;
use epistat_testkit::{Fingerprint, SplitMix64, on_threads};

/// `(name, length, digest)` of each recorded output.
const EXPECTED: &[(&str, usize, u64)] = &[
    ("hurdle/Poisson/estimates", 44, 0x1fb6_5c2a_471a_82f1),
    ("hurdle/Poisson/fitted", 4000, 0x44f2_3d83_4e7a_060d),
    ("zeroinfl/Poisson/estimates", 44, 0xc6d4_8499_8702_8380),
    ("zeroinfl/Poisson/fitted", 4000, 0x7373_2c5a_4b0a_6a0e),
    ("hurdle/NegBin/estimates", 44, 0xa9fc_81eb_9bdd_a136),
    ("hurdle/NegBin/fitted", 4000, 0xdd39_20af_d1a0_e87a),
    ("zeroinfl/NegBin/estimates", 44, 0x2596_af90_978f_a8e4),
    ("zeroinfl/NegBin/fitted", 4000, 0xa6b7_f84c_4529_2772),
    ("logbinomial/any", 15, 0xcb47_34b7_0c8e_def4),
    ("logbinomial/three", 15, 0x905c_80cc_503c_0c80),
    ("conditional_poisson", 22, 0x8752_b1ab_abdf_de1d),
    ("quantreg/Nid(HallSheather)/0.1", 14, 0x96b7_dfec_02fe_4153),
    ("quantreg/Nid(HallSheather)/0.5", 14, 0x65ec_980f_e3df_f496),
    ("quantreg/Nid(HallSheather)/0.9", 14, 0xe18d_f3a3_e4aa_0d66),
    ("quantreg/Iid(Bofinger)/0.1", 14, 0xf188_8d29_f4f7_2195),
    ("quantreg/Iid(Bofinger)/0.5", 14, 0xc3d3_5cc2_ea63_8a2c),
    ("quantreg/Iid(Bofinger)/0.9", 14, 0x4204_93ac_b3c4_aebd),
    (
        "quantreg/Kernel(HallSheather)/0.1",
        14,
        0x2478_7875_8da6_8b3b,
    ),
    (
        "quantreg/Kernel(HallSheather)/0.5",
        14,
        0x8578_c24f_ea69_87d5,
    ),
    (
        "quantreg/Kernel(HallSheather)/0.9",
        14,
        0xfa18_7aed_68b2_3f52,
    ),
];

fn normal(rng: &mut SplitMix64) -> f64 {
    let (u, v) = (1.0 - rng.unit(), rng.unit());
    (-2.0 * math::ln(u)).sqrt() * (std::f64::consts::TAU * v).cos()
}

/// A Poisson draw by inversion, for small means.
fn poisson(rng: &mut SplitMix64, mean: f64) -> f64 {
    let (mut k, mut p, u) = (0.0, math::exp(-mean), rng.unit());
    let mut total = p;
    while u > total && k < 1000.0 {
        k += 1.0;
        p *= mean / k;
        total += p;
    }
    k
}

/// Seeded rows: a design of an intercept, a normal and a binary column, an
/// offset, and counts with structural zeros and log-normal heterogeneity.
struct Rows {
    x: Mat<f64>,
    offset: Vec<f64>,
    counts: Vec<f64>,
    continuous: Vec<f64>,
}

fn rows(n: usize) -> Rows {
    let mut rng = SplitMix64::new(20_261_204);
    let x = Mat::from_fn(n, 3, |_, j| match j {
        0 => 1.0,
        1 => normal(&mut rng),
        _ => f64::from(u8::from(rng.unit() < 0.4)),
    });
    let offset: Vec<f64> = (0..n).map(|_| 0.5 * rng.unit()).collect();
    let counts = (0..n)
        .map(|i| {
            let pi = math::expit(0.6 * x[(i, 1)] - 0.8);
            if rng.unit() < pi {
                return 0.0;
            }
            let eta = 0.4 + 0.3 * x[(i, 1)] - 0.5 * x[(i, 2)] + offset[i] + 0.5 * normal(&mut rng);
            poisson(&mut rng, math::exp(eta))
        })
        .collect();
    let continuous = (0..n)
        .map(|i| {
            1.0 + 0.5 * x[(i, 1)] - 0.3 * x[(i, 2)] + (1.0 + 0.4 * x[(i, 2)]) * normal(&mut rng)
        })
        .collect();
    Rows {
        x,
        offset,
        counts,
        continuous,
    }
}

fn zero_count(label: &str, fit: &ZeroCountFit, out: &mut Vec<(String, Vec<f64>)>) {
    let mut values = fit.count().to_vec();
    values.extend(fit.zero());
    values.push(fit.theta().unwrap_or(f64::NAN));
    values.push(fit.log_likelihood());
    values.extend(
        fit.covariance()
            .as_slice()
            .iter()
            .map(|v| v.unwrap_or(f64::NAN)),
    );
    out.push((format!("{label}/estimates"), values));
    out.push((format!("{label}/fitted"), fit.fitted().to_vec()));
}

/// Every output, named, in a fixed order.
fn outputs() -> Vec<(String, Vec<f64>)> {
    let r = rows(4_000);
    let mut out = Vec::new();
    let count = GlmData::builder(r.x.as_ref(), &r.counts)
        .offset(&r.offset)
        .build()
        .unwrap();
    let zero = GlmData::builder(r.x.as_ref(), &r.counts).build().unwrap();
    for dist in [CountDist::Poisson, CountDist::NegBin] {
        let fit = Hurdle::new(dist).fit_data(&count, &zero).unwrap();
        zero_count(&format!("hurdle/{dist:?}"), &fit, &mut out);
        let fit = ZeroInfl::new(dist).fit_data(&count, &zero).unwrap();
        zero_count(&format!("zeroinfl/{dist:?}"), &fit, &mut out);
    }
    for (label, threshold) in [("any", 1.0), ("three", 3.0)] {
        let y: Vec<f64> = r
            .counts
            .iter()
            .map(|&c| f64::from(u8::from(c >= threshold)))
            .collect();
        let data = GlmData::builder(r.x.as_ref(), &y).build().unwrap();
        let fit = LogBinomial::new().fit_data(&data).unwrap();
        let mut values = fit.estimates().to_vec();
        values.push(fit.log_likelihood());
        values.push(f64::from(u8::from(fit.on_boundary())));
        values.push(fit.n_active_constraints() as f64);
        values.extend(
            fit.covariance()
                .as_slice()
                .iter()
                .map(|v| v.unwrap_or(f64::NAN)),
        );
        out.push((format!("logbinomial/{label}"), values));
    }
    let families: Vec<u32> = (0..r.counts.len())
        .map(|i| u32::try_from(i / 3).unwrap())
        .collect();
    let fit = ConditionalPoisson::new()
        .fit_data(&ConditionalPoissonData::new(count, &Clusters::from_codes(&families)).unwrap())
        .unwrap();
    let mut values: Vec<f64> = fit
        .estimates()
        .iter()
        .map(|c| c.unwrap_or(f64::NAN))
        .collect();
    values.push(fit.log_likelihood());
    for cov in [&fit.covariance(), &fit.robust_covariance()] {
        values.extend(cov.as_slice().iter().map(|v| v.unwrap_or(f64::NAN)));
    }
    out.push(("conditional_poisson".to_owned(), values));
    let data = GlmData::builder(r.x.as_ref(), &r.continuous)
        .build()
        .unwrap();
    for variance in [
        QrVariance::Nid(Bandwidth::HallSheather),
        QrVariance::Iid(Bandwidth::Bofinger),
        QrVariance::Kernel(Bandwidth::HallSheather),
    ] {
        let fits = QuantReg::new()
            .variance(variance)
            .fit_quantiles_data(&data, &crate::common::taus(&[0.1, 0.5, 0.9]))
            .into_iter()
            .map(Result::unwrap)
            .collect::<Vec<_>>();
        for fit in fits {
            let mut values = fit.estimates().to_vec();
            values.push(fit.objective());
            values.push(f64::from(u8::from(fit.unique())));
            values.extend(
                fit.covariance()
                    .as_slice()
                    .iter()
                    .map(|v| v.unwrap_or(f64::NAN)),
            );
            out.push((format!("quantreg/{variance:?}/{}", fit.tau()), values));
        }
    }
    out
}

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
        .unwrap_or_else(|| panic!("{name} has no recorded value; record with GOLDEN_RECORD=1"));
    assert_eq!(
        got,
        (want.1, want.2),
        "{name}: the bits of the output changed"
    );
}

#[test]
fn model_outputs_keep_their_bits_on_every_pool() {
    let results = on_threads(&[1, 3, 8], outputs);
    for (threads, result) in [3, 8].into_iter().zip(&results[1..]) {
        for ((name, want), (_, got)) in results[0].iter().zip(result) {
            let same = want.len() == got.len()
                && want
                    .iter()
                    .zip(got)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(same, "{name} differs on {threads} threads");
        }
    }
    for (name, values) in &results[0] {
        check(name, values);
    }
}
