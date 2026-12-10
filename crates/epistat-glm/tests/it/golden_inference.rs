//! The bits of the diagnostics, predictions, tests and contrasts of a fit on
//! seeded data, as an FNV-1a digest of the `to_bits` of each output with its
//! length, computed in rayon pools of 1, 3 and 8 threads, which must agree.
//! To record again, run on x86_64 with `GOLDEN_RECORD=1 --
//! --nocapture` and paste the lines.
//!
//! The bits depend on the platform's `ln` and `exp`, so the test asserts the
//! recorded values only on the target they were recorded on, x86_64.
//! Elsewhere it computes the hashes and, when `EPISTAT_HASH_OUT` is set,
//! appends them to that file.

use epistat_core::{CaseWeights, Level};
use epistat_glm::diagnostics::{GoodnessOfFit, Residual};
use epistat_glm::engine::GlmData;
use epistat_glm::engine::compare;
use epistat_glm::engine::dispersion_test;
use epistat_glm::hypotheses::{WaldReference, WaldVcov};
use epistat_glm::nested::NestedTest;
use epistat_glm::overdispersion::{Alternative, Trafo};
use epistat_glm::{Family, Glm, Link, SandwichType};
use epistat_kernels::math;
use epistat_linalg::Mat;
use epistat_testkit::{Fingerprint, SplitMix64, on_threads};

/// `(name, length, digest)` of each recorded output.
const EXPECTED: &[(&str, usize, u64)] = &[
    ("poisson/residuals/Response", 20000, 0x6718_610d_2017_e8dd),
    ("poisson/residuals/Working", 20000, 0xe375_3259_f278_ff5d),
    ("poisson/residuals/Pearson", 20000, 0x5c02_782a_eb53_c825),
    ("poisson/residuals/Deviance", 20000, 0xf539_e8f8_ab22_fdd7),
    ("poisson/residuals/Anscombe", 20000, 0x7f23_b44e_2c5e_b411),
    ("poisson/leverage", 20000, 0xfc01_b234_2cea_5c99),
    ("poisson/standardised", 20000, 0xc75b_556e_71b0_9191),
    ("poisson/studentised", 20000, 0x5c9c_6307_f4c8_1154),
    ("poisson/cooks", 20000, 0xd03b_226d_5ffb_6f48),
    ("poisson/pearson", 2, 0xff68_305e_4cdf_de2c),
    ("poisson/predictions", 300, 0x58eb_76ff_dc9b_d9c7),
    ("poisson/dispersion/None", 3, 0x30e4_1fce_a947_e655),
    ("poisson/dispersion/Linear", 3, 0x9e99_0658_e8e2_aafb),
    ("poisson/dispersion/Quadratic", 3, 0x7633_1caf_6557_7579),
    ("poisson/hypotheses/model", 14, 0x8722_6291_6a96_cd71),
    ("poisson/hypotheses/hc3", 14, 0x07eb_ef80_d668_3827),
    ("poisson/compare/ChiSquare", 3, 0xb0f5_e5d3_4c29_07ed),
    ("poisson/drop1/ChiSquare", 12, 0xf22b_ee24_6c07_b07f),
    (
        "quasipoisson/residuals/Response",
        20000,
        0x6718_610d_2017_e8dd,
    ),
    (
        "quasipoisson/residuals/Working",
        20000,
        0xe375_3259_f278_ff5d,
    ),
    (
        "quasipoisson/residuals/Pearson",
        20000,
        0x5c02_782a_eb53_c825,
    ),
    (
        "quasipoisson/residuals/Deviance",
        20000,
        0xf539_e8f8_ab22_fdd7,
    ),
    (
        "quasipoisson/residuals/Anscombe",
        20000,
        0x7f23_b44e_2c5e_b411,
    ),
    ("quasipoisson/leverage", 20000, 0xcf94_d825_a14d_da75),
    ("quasipoisson/standardised", 20000, 0xc017_d538_bb9b_79fc),
    ("quasipoisson/studentised", 20000, 0xdcaf_333d_669c_e03b),
    ("quasipoisson/cooks", 20000, 0x3bc0_adb0_b524_7929),
    ("quasipoisson/pearson", 2, 0xb8ee_9451_42b5_72e2),
    ("quasipoisson/predictions", 300, 0xc3be_fb38_4920_aa0d),
    ("quasipoisson/hypotheses/model", 14, 0xd208_88fe_53e2_aa8f),
    ("quasipoisson/hypotheses/hc3", 14, 0x07eb_ef80_d668_3827),
    ("quasipoisson/compare/ChiSquare", 3, 0x3291_824b_08b3_2ca4),
    ("quasipoisson/drop1/ChiSquare", 12, 0xe66a_2d5f_b4ca_27c5),
    ("quasipoisson/compare/F", 3, 0xd187_b2f3_a7b9_9a54),
    ("quasipoisson/drop1/F", 12, 0xaf83_51c3_89f4_9897),
];

fn normal(rng: &mut SplitMix64) -> f64 {
    let (u, v) = (1.0 - rng.unit(), rng.unit());
    (-2.0 * math::ln(u)).sqrt() * math::sin_cos_turns(v).1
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

fn options(values: &[Option<f64>]) -> Vec<f64> {
    values.iter().map(|v| v.unwrap_or(f64::NAN)).collect()
}

/// Every output, named, in a fixed order.
fn outputs() -> Vec<(String, Vec<f64>)> {
    let n = 20_000;
    let mut rng = SplitMix64::new(20_261_204);
    let x = Mat::from_fn(n, 4, |_, j| match j {
        0 => 1.0,
        3 => f64::from(u8::from(rng.unit() < 0.4)),
        _ => normal(&mut rng),
    });
    let offset: Vec<f64> = (0..n).map(|_| 0.5 * rng.unit()).collect();
    let weights: Vec<f64> = (0..n).map(|i| [0.0, 1.0, 2.0, 1.0][i % 4]).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let eta = 0.2 + 0.3 * x[(i, 1)] - 0.2 * x[(i, 2)] + 0.4 * x[(i, 3)] + offset[i];
            poisson(&mut rng, math::exp(eta))
        })
        .collect();
    let data = GlmData::builder(x.as_ref(), &y)
        .weights(CaseWeights::new(&weights).unwrap())
        .offset(&offset)
        .build()
        .unwrap();
    let mut out = Vec::new();
    for (label, family) in [
        ("poisson", Family::Poisson),
        ("quasipoisson", Family::QuasiPoisson),
    ] {
        let fit = Glm::new(family, Link::Log).fit_data(&data).unwrap();
        for kind in [
            Residual::Response,
            Residual::Working,
            Residual::Pearson,
            Residual::Deviance,
            Residual::Anscombe,
        ] {
            out.push((
                format!("{label}/residuals/{kind:?}"),
                fit.residuals_data(&data, kind).unwrap(),
            ));
        }
        let influence = fit.influence_data(&data).unwrap();
        out.push((format!("{label}/leverage"), options(&influence.leverage)));
        out.push((
            format!("{label}/standardised"),
            options(&influence.standardised_deviance),
        ));
        out.push((
            format!("{label}/studentised"),
            options(&influence.studentised),
        ));
        out.push((format!("{label}/cooks"), options(&influence.cooks_distance)));
        let x2 = fit.pearson_chi_square_data(&data).unwrap();
        let p = if family == Family::Poisson {
            fit.goodness_of_fit_data(&data, GoodnessOfFit::Pearson)
                .unwrap()
                .p_value()
        } else {
            None
        };
        out.push((format!("{label}/pearson"), options(&[Some(x2), p])));
        let new = Mat::from_fn(50, 4, |i, j| x[(i, j)]);
        let predictions = fit
            .predictions(new.as_ref(), Some(&offset[..50]), Level::P95)
            .unwrap();
        let mut values = predictions.link.clone();
        values.extend(options(&predictions.link_se));
        values.extend(predictions.mean.iter());
        values.extend(options(&predictions.mean_se));
        for interval in &predictions.interval {
            let interval = interval.unwrap();
            values.extend(options(&[interval.lower, interval.upper]));
        }
        out.push((format!("{label}/predictions"), values));
        if family == Family::Poisson {
            for trafo in [Trafo::None, Trafo::Linear, Trafo::Quadratic] {
                let d = dispersion_test(
                    &epistat_glm::Overdispersion::new()
                        .trafo(trafo)
                        .alternative(Alternative::TwoSided),
                    &fit,
                    &data,
                )
                .unwrap();
                out.push((
                    format!("{label}/dispersion/{trafo:?}"),
                    options(&[Some(d.estimate()), d.test().statistic(), d.test().p_value()]),
                ));
            }
        }

        let named = GlmData::builder(x.as_ref(), &y)
            .weights(CaseWeights::new(&weights).unwrap())
            .offset(&offset)
            .names(&["(Intercept)", "x1", "x2", "x3"])
            .build()
            .unwrap();
        for (key, variance) in [
            ("model", WaldVcov::ModelBased),
            ("hc3", WaldVcov::Robust(SandwichType::Hc3)),
        ] {
            let combos: [&[(&str, f64)]; 2] = [&[("x1", 1.0), ("x3", 1.0)], &[("x2", 2.0)]];
            let mut values = Vec::new();
            for e in fit
                .linear_combinations_data(&named, &combos, variance, Level::P95)
                .unwrap()
            {
                let interval = e.interval.unwrap();
                values.extend(options(&[
                    Some(e.estimate),
                    e.se,
                    e.p_value,
                    interval.lower,
                    interval.upper,
                ]));
            }
            for reference in [WaldReference::ChiSquare, WaldReference::F] {
                let test = fit
                    .wald_test_data(&named, &["x1", "x2"], variance, reference)
                    .unwrap();
                values.extend(options(&[test.statistic(), test.p_value()]));
            }
            out.push((format!("{label}/hypotheses/{key}"), values));
        }

        let terms = ["(Intercept)", "a", "a", "b"];
        let labelled = GlmData::builder(x.as_ref(), &y)
            .weights(CaseWeights::new(&weights).unwrap())
            .offset(&offset)
            .terms(&terms)
            .build()
            .unwrap();
        let small = Mat::from_fn(n, 2, |i, j| x[(i, 3 * j)]);
        let small_data = GlmData::builder(small.as_ref(), &y)
            .weights(CaseWeights::new(&weights).unwrap())
            .offset(&offset)
            .build()
            .unwrap();
        let small_fit = Glm::new(family, Link::Log).fit_data(&small_data).unwrap();
        let tests: &[NestedTest] = if family == Family::Poisson {
            &[NestedTest::ChiSquare]
        } else {
            &[NestedTest::ChiSquare, NestedTest::F]
        };
        for &test in tests {
            let c = compare(
                &epistat_glm::Anova::new().test(test),
                &small_fit,
                &small_data,
                &fit,
                &data,
            )
            .unwrap();
            out.push((
                format!("{label}/compare/{test:?}"),
                options(&[
                    Some(c.deviance_change()),
                    c.test().statistic(),
                    c.test().p_value(),
                ]),
            ));
            let table = fit.drop1_data(&labelled, test).unwrap();
            let mut values = options(&[Some(table.deviance), table.aic]);
            for row in &table.terms {
                values.extend(options(&[
                    Some(row.df),
                    Some(row.deviance),
                    row.aic,
                    row.test.statistic(),
                    row.test.p_value(),
                ]));
            }
            out.push((format!("{label}/drop1/{test:?}"), values));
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
fn inference_outputs_keep_their_bits_on_every_pool() {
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
