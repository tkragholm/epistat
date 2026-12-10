//! The bits of the scores and bread of a fit, the calibration of a binary
//! prediction and the stepwise selections on seeded data, as an FNV-1a digest
//! of the `to_bits` of each output with its length, computed in rayon pools
//! of 1, 3 and 8 threads, which must agree. To record again, run on aarch64
//! macOS with `GOLDEN_RECORD=1 -- --nocapture` and paste the lines.
//!
//! The bits depend on the platform's `ln` and `exp`, so the test asserts the
//! recorded values only on the target they were recorded on, aarch64 macOS,
//! and only once they are recorded; until then `EXPECTED` is empty and
//! nothing is asserted. Elsewhere it computes the hashes and, when
//! `EPISTAT_HASH_OUT` is set, appends them to that file.

use epistat_core::{Bootstrap, CaseWeights, Level, Seed};
use epistat_glm::calibration::{Grouping, calibration_line, hosmer_lemeshow};
use epistat_glm::engine::GlmData;
use epistat_glm::engine::{eliminate, step};
use epistat_glm::nested::NestedTest;
use epistat_glm::selection_bootstrap::{Draw, bootstrap_selection};
use epistat_glm::stepwise::{Criterion, Direction, Elimination, Selection, Step};
use epistat_glm::{Family, Glm, Link};
use epistat_kernels::math;
use epistat_linalg::Mat;
use epistat_linalg::design::{Design, Factor, Intercept, Terms};
use epistat_testkit::{Fingerprint, SplitMix64, on_threads};

/// `(name, length, digest)` of each recorded output.
const EXPECTED: &[(&str, usize, u64)] = &[
    ("binomial/bread", 36, 0x094f_5d6e_1559_23aa),
    ("binomial/scores", 30000, 0x93e7_69b8_e01c_3c8d),
    (
        "calibration/hosmer_lemeshow/EqualSize(10)",
        52,
        0xc6b7_18b0_563d_9401,
    ),
    (
        "calibration/hosmer_lemeshow/Quantiles(10)",
        52,
        0x330c_7ef3_7467_05f6,
    ),
    ("calibration/line", 7, 0x6f41_42ba_f56d_f3b9),
    ("design/interaction", 30000, 0xe1b1_2666_1367_4117),
    ("quasibinomial/bread", 36, 0x0066_ba6f_e8e6_2f7b),
    ("quasibinomial/scores", 30000, 0x5f0c_09c2_91e0_d45a),
    ("selection_bootstrap/eliminate", 26, 0x82bc_8191_c338_e950),
    ("stepwise/add1", 9, 0xcb91_cf07_2083_231e),
    ("stepwise/both_aic", 18, 0x83bb_9c14_5e4f_aa8b),
    ("stepwise/eliminate", 19, 0x6988_6e81_ba8f_a79f),
    ("stepwise/forward_bic", 22, 0x371b_8557_6e0b_33b7),
];

fn normal(rng: &mut SplitMix64) -> f64 {
    let (u, v) = (1.0 - rng.unit(), rng.unit());
    (-2.0 * math::ln(u)).sqrt() * (std::f64::consts::TAU * v).cos()
}

/// A seeded design of `n` rows: an intercept, two normal columns, a binary
/// column and the two indicators of a three-level factor, with a binary
/// outcome from a logistic model in the first three and prior weights.
fn sample(n: usize) -> (Mat<f64>, Vec<f64>, Vec<f64>) {
    let mut rng = SplitMix64::new(20_261_206);
    let mut level = vec![0_u8; n];
    let x = Mat::from_fn(n, 6, |i, j| match j {
        0 => 1.0,
        1 | 2 => normal(&mut rng),
        3 => f64::from(u8::from(rng.unit() < 0.4)),
        4 => {
            level[i] = u8::try_from(rng.below(3)).unwrap();
            f64::from(u8::from(level[i] == 1))
        }
        _ => f64::from(u8::from(level[i] == 2)),
    });
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let eta = -0.4 + 0.6 * x[(i, 1)] + 0.5 * x[(i, 3)] + 0.3 * x[(i, 4)];
            f64::from(u8::from(rng.unit() < math::expit(eta)))
        })
        .collect();
    let weights: Vec<f64> = (0..n).map(|i| [1.0, 2.0, 0.0, 1.0][i % 4]).collect();
    (x, y, weights)
}

/// Every output, named, in a fixed order.
fn outputs() -> Vec<(String, Vec<f64>)> {
    let (x, y, weights) = sample(5_000);
    let data = GlmData::builder(x.as_ref(), &y)
        .weights(CaseWeights::new(&weights).unwrap())
        .build()
        .unwrap();
    let mut out = Vec::new();
    for (label, family) in [
        ("binomial", Family::Binomial),
        ("quasibinomial", Family::QuasiBinomial),
    ] {
        let fit = Glm::new(family, Link::Logit).fit_data(&data).unwrap();
        out.push((
            format!("{label}/scores"),
            fit.scores_data(&data).unwrap().into_vec(),
        ));
        out.push((
            format!("{label}/bread"),
            fit.bread_data(&data).unwrap().into_vec(),
        ));
    }

    let used: Vec<usize> = (0..y.len()).filter(|&i| weights[i] > 0.0).collect();
    let unweighted = Mat::from_fn(used.len(), 6, |i, j| x[(used[i], j)]);
    let y_used: Vec<f64> = used.iter().map(|&i| y[i]).collect();
    let data = GlmData::builder(unweighted.as_ref(), &y_used)
        .build()
        .unwrap();
    let fit = Glm::new(Family::Binomial, Link::Logit)
        .fit_data(&data)
        .unwrap();
    // A miscalibrated risk: the fitted log odds stretched and shifted.
    let risk: Vec<f64> = fit
        .linear_predictor()
        .iter()
        .map(|eta| math::expit(0.2 + 1.3 * eta))
        .collect();
    for grouping in [Grouping::Quantiles(10), Grouping::EqualSize(10)] {
        let hl = hosmer_lemeshow(&y_used, &risk, grouping).unwrap();
        let mut values = vec![
            hl.test.statistic().unwrap_or(f64::NAN),
            hl.test.p_value().unwrap_or(f64::NAN),
        ];
        for g in &hl.groups {
            values.extend([g.lower, g.upper, g.n as f64, g.observed, g.expected]);
        }
        out.push((format!("calibration/hosmer_lemeshow/{grouping:?}"), values));
    }
    let line = calibration_line(&y_used, &risk, Level::P95).unwrap();
    let mut values = Vec::new();
    for e in [line.intercept, line.slope, line.in_the_large] {
        values.extend([e.estimate, e.se.unwrap_or(f64::NAN)]);
    }
    values.push(line.unreliability.statistic().unwrap_or(f64::NAN));
    out.push(("calibration/line".to_owned(), values));

    // Stepwise selection among an interaction and five other terms, with
    // the prior weights.
    let xi = Mat::from_fn(x.nrows(), 7, |i, j| {
        if j < 6 {
            x[(i, j)]
        } else {
            x[(i, 1)] * x[(i, 2)]
        }
    });
    let terms = ["(Intercept)", "x1", "x2", "x3", "f", "f", "x1:x2"];
    let names = ["(Intercept)", "x1", "x2", "x3", "fb", "fc", "x1:x2"];
    let data = GlmData::builder(xi.as_ref(), &y)
        .weights(CaseWeights::new(&weights).unwrap())
        .names(&names)
        .terms(&terms)
        .build()
        .unwrap();
    let glm = Glm::new(Family::Binomial, Link::Logit);
    let path = |s: &Selection| {
        let mut values: Vec<f64> = s.columns().iter().map(|&c| c as f64).collect();
        for r in s.path() {
            values.extend([
                r.residual_deviance,
                r.criterion.unwrap_or(f64::NAN),
                r.p_value.unwrap_or(f64::NAN),
            ]);
        }
        values.extend(s.fit().estimates().iter().map(|c| c.unwrap_or(f64::NAN)));
        values
    };
    for (label, options) in [
        ("both_aic", Step::new(glm.clone())),
        (
            "forward_bic",
            Step::new(glm.clone())
                .direction(Direction::Forward)
                .criterion(Criterion::Bic),
        ),
    ] {
        out.push((
            format!("stepwise/{label}"),
            path(&step(&options, &data).unwrap()),
        ));
    }
    let options = Elimination::new(glm.clone(), 0.05).test(NestedTest::ChiSquare);
    out.push((
        "stepwise/eliminate".to_owned(),
        path(&eliminate(&options, &data).unwrap()),
    ));
    let small = Mat::from_fn(x.nrows(), 2, |i, j| x[(i, j)]);
    let small_data = GlmData::builder(small.as_ref(), &y)
        .weights(CaseWeights::new(&weights).unwrap())
        .terms(&terms[..2])
        .build()
        .unwrap();
    let fit = glm.fit_data(&small_data).unwrap();
    let table = fit.add1(&small_data, &data, NestedTest::ChiSquare).unwrap();
    let mut values = Vec::new();
    for row in &table.terms {
        values.extend([
            row.deviance,
            row.aic.unwrap_or(f64::NAN),
            row.test.statistic().unwrap_or(f64::NAN),
        ]);
    }
    out.push(("stepwise/add1".to_owned(), values));

    // The bootstrap of the backward elimination on the first 600 rows.
    let rows = 600;
    let head = Mat::from_fn(rows, 7, |i, j| xi[(i, j)]);
    let head_data = GlmData::builder(head.as_ref(), &y[..rows])
        .names(&names)
        .terms(&terms)
        .build()
        .unwrap();
    let result = bootstrap_selection(&head_data, Bootstrap::new(20, Seed(7)), "x2", |d| {
        Ok(eliminate(&Elimination::new(glm.clone(), 0.1), d)?.into())
    })
    .unwrap();
    let mut values: Vec<f64> = result.inclusion.iter().map(|i| i.count as f64).collect();
    values.extend(result.draws.iter().map(|d| match d {
        Draw::Estimate(b) => *b,
        Draw::NotSelected => f64::INFINITY,
        _ => f64::NAN,
    }));
    out.push(("selection_bootstrap/eliminate".to_owned(), values));

    // A design of a numeric column, a factor with a chosen reference level
    // and their interaction.
    let level: Vec<u32> = (0..x.nrows())
        .map(|i| u32::from(x[(i, 4)] > 0.5) + 2 * u32::from(x[(i, 5)] > 0.5))
        .collect();
    let column: Vec<f64> = (0..x.nrows()).map(|i| x[(i, 1)]).collect();
    let table = epistat_core::Table::builder()
        .col("x1", &column)
        .col("f", &level)
        .build()
        .unwrap();
    let terms = Terms::new()
        .numeric("x1")
        .factor(Factor::new("f").reference("2"))
        .interaction(["x1", "f"]);
    let design = Design::build(&terms, &table, Intercept::Included).unwrap();
    let d = design.x();
    let values: Vec<f64> = (0..d.ncols())
        .flat_map(|j| (0..d.nrows()).map(move |i| d[(i, j)]))
        .collect();
    out.push(("design/interaction".to_owned(), values));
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
    if !epistat_testkit::RECORDED_PLATFORM || EXPECTED.is_empty() {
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
fn selection_outputs_keep_their_bits_on_every_pool() {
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
